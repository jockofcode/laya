# Laya from the command line, laya-coreml's request/response JSON:
#
#   laya MODEL_DIR '{"state": "...", "questions": {"id": {"type": "noul", "instructions": "..."}}}'
#   echo '{...}' | laya MODEL_DIR
#   laya MODEL_DIR --state TEXT --questions QUESTIONS.json   (laya-coreml predict;
#                                                            indented output)
#
# LAYA_BACKEND picks a backend (auto, coreml, accelerate, native, spinel),
# LAYA_THREADS the thread count, LAYA_TIMING=1 prints timings on stderr.
require "laya"

def now = Process.clock_gettime(Process::CLOCK_MONOTONIC)

USAGE = "usage: laya MODEL_DIR [REQUEST_JSON]   (request on stdin when omitted)\n" \
        "       laya MODEL_DIR --state TEXT --questions QUESTIONS.json"
if ARGV.empty?
  warn USAGE
  exit 2
end
dir = ARGV[0]
state = nil
questions = nil
i = 1
while i < ARGV.size
  if ARGV[i] == "--state" && i + 1 < ARGV.size
    state = ARGV[i + 1]
    i += 1
  elsif ARGV[i] == "--questions" && i + 1 < ARGV.size
    questions = File.read(ARGV[i + 1])
    i += 1
  elsif i > 1 || ARGV[i].start_with?("--")
    warn USAGE
    exit 2
  end
  i += 1
end
pretty = !questions.nil?
request = if pretty
            raise ArgumentError, "--questions needs --state" if state.nil?
            "{\"state\": #{Laya::JsonText.str(state)}, \"questions\": #{questions}}"
          elsif !state.nil?
            warn USAGE
            exit 2
          elsif ARGV.size > 1
            ARGV[1]
          else
            $stdin.read
          end
timing = ENV["LAYA_TIMING"] == "1"
t0 = now
agent = Laya.load(dir)
t1 = now
out = agent.predict_json(request)
t2 = now
puts(pretty ? JSON.pretty_generate(JSON.parse(out)) : out)
if timing
  warn "backend #{agent.backend} (long prompts: #{agent.fallback})  load #{(t1 - t0).round(2)}s  predict #{(t2 - t1).round(2)}s  threads #{agent.threads}"
  agent.notes.each { |n| warn "  skipped #{n}" }
end
