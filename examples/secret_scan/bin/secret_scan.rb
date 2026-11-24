# secret_scan: flag lines that should not be committed to a repository
# (passwords, API keys, tokens, private keys, credentials) using Laya.
#
#   secret_scan [options] FILE...
#
# Each line is split into sentences, and each sentence gets up to two Laya
# questions (see LEAK and ASSIGN below). A line is reported when any of its
# sentences passes either one. Sentences whose only long strings are hex
# hashes or UUIDs are skipped without asking Laya, because the model takes
# them for tokens. With nothing found it prints nothing; --verbose also prints
# a status line per file and the probability behind each hit.
#
# Exit status: 0 nothing found, 1 secrets found, 2 usage or file error
# (handy as a pre-commit hook).
#
# The questions and thresholds were chosen on eval/tuning.tsv; eval/score.rb
# measures them on that set and on eval/holdout.tsv.
require "laya"

USAGE = <<~TEXT
  usage: secret_scan [options] FILE...   (FILE "-" reads stdin)

    -v, --verbose            also print a status when nothing is found, and
                             the probability for each flagged line
    -m, --model DIR          Laya model directory (default: $LAYA_MODEL, else
                             models/laya-multilingual here or in the laya checkout)
    -t, --threshold P        flag when P(leak) > P (default 0.7)
    -a, --assign-threshold P flag when P(assigns a secret string) > P (default 0.98)
        --no-hash-skip       ask Laya about hash / UUID lines too
    -b, --backend NAME       auto, coreml, accelerate, native or spinel
    -h, --help               this text
TEXT

# The first question: of the phrasings tried, this two-way choice separated
# secrets from ordinary prose and config best. It misses bare tokens with no
# context (ghp_..., Bearer eyJ..., mysql -pPa55w0rd!).
LEAK = Laya::Question.choice(
  "leak",
  "Is it safe to commit this line to a public git repository?",
  ["safe", "leak"],
  ["safe to publish", "leaks a password, key, token or credential"]
)

# The second question catches those bare tokens. It answers close to 1.0 for
# most lines that contain any long string, which is why its threshold is so
# high.
ASSIGN = Laya::Question.noul("assign", "This line assigns a secret string to a variable.")

# A sentence's strings of this length or more are the ones that could be keys.
LONG = 16

# Words that make a hex string worth asking about (a hex API key, say).
CREDENTIAL_WORDS = ["key", "token", "secret", "pass", "pwd", "auth", "bearer", "credential"].freeze

# Sentences of one line: split after . ! or ? when followed by whitespace, so
# URLs, file names and version numbers stay whole.
def sentences(line)
  out = []
  cur = +""
  i = 0
  n = line.size
  while i < n
    c = line[i]
    cur << c
    if (c == "." || c == "!" || c == "?") && (i + 1 == n || line[i + 1] == " " || line[i + 1] == "\t")
      s = cur.strip
      out << s unless s.empty?
      cur = +""
    end
    i += 1
  end
  s = cur.strip
  out << s unless s.empty?
  out
end

# Words of a sentence, split on whitespace, quotes and punctuation that
# separates names from values in code and config.
def words(s)
  out = []
  cur = +""
  i = 0
  while i < s.size
    c = s[i]
    if " \t\"'`=:,;()[]{}<>".include?(c)
      out << cur unless cur.empty?
      cur = +""
    else
      cur << c
    end
    i += 1
  end
  out << cur unless cur.empty?
  out
end

def hex?(w)
  i = 0
  while i < w.size
    return false unless "0123456789abcdefABCDEF".include?(w[i])
    i += 1
  end
  true
end

# 8-4-4-4-12 hex groups.
def uuid?(w)
  parts = w.split("-")
  return false unless parts.size == 5
  sizes = [8, 4, 4, 4, 12]
  k = 0
  while k < 5
    return false unless parts[k].size == sizes[k] && hex?(parts[k])
    k += 1
  end
  true
end

# True when the sentence has long strings, every one of them is a hex hash or
# a UUID, and nothing in it mentions a credential: a commit ID, a checksum or
# a record ID, which Laya would otherwise flag as a token.
def only_hashes?(s)
  long = words(s).select { |w| w.size >= LONG }
  return false if long.empty?
  long.each { |w| return false unless hex?(w) || uuid?(w) }
  low = s.downcase
  CREDENTIAL_WORDS.each { |k| return false if low.include?(k) }
  true
end

def default_model
  env = ENV["LAYA_MODEL"]
  return env unless env.nil? || env.empty?
  ["models/laya-multilingual", "../../models/laya-multilingual"].each do |d|
    return d if File.exist?(File.join(d, "rl_agent_config.json"))
  end
  "models/laya-multilingual"
end

verbose = false
model = ""
threshold = 0.7
assign_threshold = 0.98
hash_skip = true
backend = ""
files = []
i = 0
while i < ARGV.size
  a = ARGV[i]
  if a == "-v" || a == "--verbose"
    verbose = true
  elsif a == "-h" || a == "--help"
    puts USAGE
    exit 0
  elsif a == "--no-hash-skip"
    hash_skip = false
  elsif (a == "-m" || a == "--model") && i + 1 < ARGV.size
    model = ARGV[i + 1]
    i += 1
  elsif (a == "-t" || a == "--threshold") && i + 1 < ARGV.size
    threshold = ARGV[i + 1].to_f
    i += 1
  elsif (a == "-a" || a == "--assign-threshold") && i + 1 < ARGV.size
    assign_threshold = ARGV[i + 1].to_f
    i += 1
  elsif (a == "-b" || a == "--backend") && i + 1 < ARGV.size
    backend = ARGV[i + 1]
    i += 1
  elsif a.start_with?("-") && a != "-"
    warn USAGE
    exit 2
  else
    files << a
  end
  i += 1
end
if files.empty?
  warn USAGE
  exit 2
end
model = default_model if model.empty?
unless File.exist?(File.join(model, "rl_agent_config.json"))
  warn "secret_scan: no Laya model in #{model} (fetch it with bin/fetch_model.sh, or pass --model)"
  exit 2
end

missing = false
files.each do |f|
  next if f == "-" || File.exist?(f)
  warn "secret_scan: #{f}: no such file"
  missing = true
end
exit 2 if missing

agent = Laya.load(model, 0, backend)

found = 0
files.each do |path|
  text = path == "-" ? $stdin.read : File.read(path)
  hits = 0
  checked = 0
  skipped = 0
  lineno = 0
  text.each_line do |raw|
    lineno += 1
    line = raw.chomp
    next if line.strip.empty?
    checked += 1
    why = ""
    hashes = false
    sentences(line).each do |s|
      next unless why.empty?
      if hash_skip && only_hashes?(s)
        hashes = true
        next
      end
      p = agent.ask(s, LEAK).probability("leak")
      if p > threshold
        why = "leak #{format("%.2f", p)}"
        next
      end
      q = agent.ask(s, ASSIGN).probability("true")
      why = "assigns #{format("%.2f", q)}" if q > assign_threshold
    end
    skipped += 1 if hashes && why.empty?
    next if why.empty?
    hits += 1
    if verbose
      puts "#{path}:#{lineno}: [#{why}] #{line}"
    else
      puts "#{path}:#{lineno}: #{line}"
    end
  end
  found += hits
  if verbose
    status = hits == 0 ? "OK, no secrets found" : "#{hits} line#{hits == 1 ? "" : "s"} with possible secrets"
    extra = skipped > 0 ? ", #{skipped} with only hashes or IDs skipped" : ""
    puts "#{path}: #{status} (#{checked} line#{checked == 1 ? "" : "s"} checked#{extra}, backend #{agent.backend})"
  end
end
exit(found > 0 ? 1 : 0)
