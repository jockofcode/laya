# Laya over HTTP: loads the model once and answers laya-coreml's JSON
# requests (the playground's /v1/decide format) until stopped.
#
#   laya_server [MODEL_DIR] [--host HOST] [--port PORT]
#
#   curl -s localhost:8080/v1/decide -d @examples/fajitas.json
#   curl -s localhost:8080/health
#
# Routes:
#   POST /v1/decide   request body as for `laya` (state + questions); the
#                     reply is laya-coreml's response JSON, byte for byte.
#                     ?logits=1 adds the raw logits to each answer.
#   GET  /health      {"status": "ok", "backend": "...", "upgrading": false}
#
# MODEL_DIR defaults as in Laya.find_model ($LAYA_MODEL, then ./models or a
# laya checkout beside the current directory). Listens on 127.0.0.1:8080
# unless --host / --port (or $LAYA_HOST / $LAYA_PORT) say otherwise.
#
# Backend: as Laya::Worker picks it. With the Core ML package compiled
# (coreml/model.mlmodelc) the server starts on the Neural Engine in about a
# second. Before the first compile it serves from the CPU right away,
# compiles on a background thread (~23 s) and switches between requests.
# $LAYA_BACKEND forces a backend.
#
# One request at a time (the model is not shared between threads), one
# request per connection (Connection: close).
require "laya"
require "laya/worker"
require "socket"

MAX_BODY = 1_000_000

USAGE = "usage: laya_server [MODEL_DIR] [--host HOST] [--port PORT]"

def json_error(message)
  "{\"error\": #{Laya::JsonText.str(message)}}"
end

def respond(sock, code, reason, body, extra = "")
  sock.write("HTTP/1.1 #{code} #{reason}\r\n" \
             "Content-Type: application/json\r\n" \
             "Content-Length: #{body.bytesize}\r\n" \
             "#{extra}" \
             "Connection: close\r\n\r\n#{body}")
end

# Log lines go to stderr, flushed at once (it is buffered when redirected).
def log(message)
  $stderr.puts("laya_server: #{message}")
  $stderr.flush
end

def now_s
  Process.clock_gettime(Process::CLOCK_MONOTONIC)
end

dir = ""
host = ENV["LAYA_HOST"]
host = "127.0.0.1" if host.nil? || host.empty?
port_s = ENV["LAYA_PORT"]
port = port_s.nil? || port_s.empty? ? 8080 : port_s.to_i
i = 0
while i < ARGV.size
  arg = ARGV[i]
  if arg == "--host" && i + 1 < ARGV.size
    host = ARGV[i + 1]
    i += 1
  elsif arg == "--port" && i + 1 < ARGV.size
    port = ARGV[i + 1].to_i
    i += 1
  elsif arg == "-h" || arg == "--help"
    puts USAGE
    exit 0
  elsif arg.start_with?("-") || !dir.empty?
    warn USAGE
    exit 2
  else
    dir = arg
  end
  i += 1
end
if dir.empty?
  dir = Laya.find_model
  dir = File.expand_path("models/laya-multilingual") if dir.empty? && File.exist?("models/laya-multilingual/model.safetensors")
end
if dir.empty? || !File.exist?(File.join(dir, "model.safetensors"))
  log "no weights found#{dir.empty? ? "" : " in #{dir}"} (run bin/fetch_model.sh, or pass MODEL_DIR)"
  exit 1
end

t0 = now_s
backend = Laya.quick_backend(dir)
upgrade = backend != "coreml" && Laya.upgrade_to_coreml?(dir)
agent = nil
begin
  agent = Laya.load(dir, 0, backend)
rescue StandardError => e
  env = ENV["LAYA_BACKEND"]
  raise e unless backend == "coreml" && (env.nil? || env.empty?)
  log "Core ML did not open (#{e.message}); using #{Laya.cpu_backend(dir)}"
  agent = Laya.load(dir, 0, Laya.cpu_backend(dir))
end
log "#{agent.backend} ready in #{(now_s - t0).round(2)} s"

# First run on a Mac: compile Core ML in the background, switch when done.
runners = Queue.new
upgrading = false
if upgrade
  upgrading = true
  log "compiling Core ML in the background (first run, ~23 s); serving from #{agent.backend} meanwhile"
  Thread.new do
    begin
      runners << agent.open_coreml
    rescue StandardError => e
      log "Core ML did not open (#{e.message}); staying on #{agent.backend}"
      runners << nil
    end
  end
end

# Memory: the live heap is ~500 MB (mostly the tokenizer's vocabulary), and
# the collector only runs once the heap has about doubled, so left alone the
# server swings between ~0.5 and ~1.1 GB. One full collection here frees what
# loading left behind (~1 s, once); a minor one every GC_EVERY requests, run
# after the reply is sent, then keeps it near 170 MB for about 0.5 ms each.
GC_EVERY = 10
t = now_s
GC.start
log "collected load garbage in #{((now_s - t) * 1000.0).round} ms"

server = TCPServer.new(host, port)
log "listening on http://#{host}:#{port}  (POST /v1/decide, GET /health)"

served = 0
loop do
  sock = server.accept
  served += 1
  begin
    until runners.empty?
      r = runners.pop
      upgrading = false
      unless r.nil?
        agent.use_coreml(r)
        log "switched to #{agent.backend}"
      end
    end

    line = sock.gets
    next if line.nil?
    parts = line.strip.split(" ")
    meth = parts.size > 0 ? parts[0] : ""
    target = parts.size > 1 ? parts[1] : "/"
    path = target
    query = ""
    q = target.index("?")
    unless q.nil?
      path = target[0, q]
      query = target[q + 1, target.size - q - 1]
    end
    length = 0
    while (h = sock.gets)
      break if h == "\r\n" || h == "\n"
      colon = h.index(":")
      next if colon.nil?
      length = h[colon + 1, h.size - colon - 1].strip.to_i if h[0, colon].strip.downcase == "content-length"
    end

    if path == "/health" || path == "/v1/health"
      body = "{\"status\": \"ok\", \"backend\": #{Laya::JsonText.str(agent.backend)}, " \
             "\"upgrading\": #{upgrading}, \"model\": \"laya-rl-agent\"}"
      respond(sock, 200, "OK", body)
    elsif path == "/v1/decide" || path == "/"
      if meth != "POST"
        respond(sock, 405, "Method Not Allowed", json_error("use POST"), "Allow: POST\r\n")
      elsif length <= 0
        respond(sock, 400, "Bad Request", json_error("empty body: send the request JSON"))
      elsif length > MAX_BODY
        respond(sock, 413, "Payload Too Large", json_error("request larger than #{MAX_BODY} bytes"))
      else
        req = sock.read(length)
        logits = query.split("&").include?("logits=1")
        t = now_s
        begin
          body = agent.predict_json(req.to_s, logits)
          ms = (now_s - t) * 1000.0
          respond(sock, 200, "OK", body, "X-Laya-Backend: #{agent.backend}\r\nX-Laya-Ms: #{ms.round(1)}\r\n")
          log "POST #{path} #{ms.round(1)} ms"
        rescue JSON::ParserError, ArgumentError => e
          respond(sock, 400, "Bad Request", json_error(e.message))
        rescue StandardError => e
          respond(sock, 500, "Internal Server Error", json_error(e.message))
          log "#{e.class}: #{e.message}"
        end
      end
    else
      respond(sock, 404, "Not Found", json_error("no route #{path}; use POST /v1/decide or GET /health"))
    end
  rescue StandardError => e
    log "connection error: #{e.message}"
  ensure
    sock.close
  end
  GC.start(full_mark: false) if served % GC_EVERY == 0
end
