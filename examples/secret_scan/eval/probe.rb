# Try question wordings on labeled lines (CRuby, development only).
#
#   ruby eval/probe.rb QUESTIONS.json [LABELED.tsv]
#
# QUESTIONS.json is laya-coreml's question dictionary, as the laya CLI takes
# it: {"id": {"type": "choice", "instructions": "...", "criteria": {...}}}.
# Each line is asked every question through the laya CLI (build/bin/laya in the
# laya checkout; LAYA_BIN and LAYA_MODEL override it and the model). It
# prints the probability of each question's last option (noul: "true") per
# line, then each question's AUC: the chance a random secret line scores
# higher than a random clean one (0.5 is a coin flip, 1.0 is perfect).
# Order the options so the last one means "secret".
require "json"

root = File.expand_path("../../..", __dir__)
bin = ENV.fetch("LAYA_BIN", File.join(root, "build", "bin", "laya"))
model = ENV.fetch("LAYA_MODEL", File.join(root, "models", "laya-multilingual"))
qfile = ARGV[0] or abort "usage: ruby eval/probe.rb QUESTIONS.json [LABELED.tsv]"
set = ARGV[1] || File.join(__dir__, "tuning.tsv")
qs = JSON.parse(File.read(qfile))

rows = File.readlines(set, chomp: true).reject(&:empty?).map do |l|
  label, line = l.split("\t", 2)
  ans = JSON.parse(IO.popen([bin, model, { "state" => line, "questions" => qs }.to_json], &:read))["answers"]
  p = ans.transform_values { |v| v["type"] == "noul" ? v["noul"] : v["probabilities"].values.last }
  puts format("%s %-44.44s %s", label, line, p.map { |k, v| format("%s=%.2f", k, v) }.join(" "))
  [label == "1", p]
end

puts
qs.each_key do |k|
  pos = rows.select(&:first).map { |_, p| p[k] }
  neg = rows.reject(&:first).map { |_, p| p[k] }
  auc = pos.sum { |x| neg.sum { |y| x > y ? 1.0 : (x == y ? 0.5 : 0.0) } } / (pos.size * neg.size)
  puts format("AUC %.2f  %s", auc, k)
end
