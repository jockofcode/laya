require "laya"
require_relative "support/laya_test"

# Every backend this machine can run must agree with the float64 reference
# (agent_test.rb.expected): same choice, and probabilities / noul / score
# within the backend's precision (float32 C kernels, float16 Core ML). The
# output names no backend, so the snapshot holds on any machine.
TOLERANCE = { "coreml" => 0.02, "accelerate" => 0.005, "native" => 0.005, "spinel" => 1e-6 }

def compare(backend, qid, got, want, tol, failures)
  if want.key?("choice") && got["choice"].to_s != want["choice"].to_s
    failures << "#{backend} #{qid}: choice #{got["choice"]} != #{want["choice"]}"
  end
  ["noul", "score"].each do |key|
    next unless want.key?(key)
    diff = (got[key].to_f - want[key].to_f).abs
    failures << "#{backend} #{qid}: #{key} off by #{diff.round(5)}" if diff > tol
  end
  if want.key?("probabilities")
    want["probabilities"].each do |label, p|
      diff = (got["probabilities"][label].to_f - p.to_f).abs
      failures << "#{backend} #{qid}: p(#{label}) off by #{diff.round(5)}" if diff > tol
    end
  end
end

dir = LayaTest.model_dir
cases = JSON.parse(File.read(File.expand_path("fixtures/cases.json", __dir__)))
reference = File.read(File.expand_path("agent_test.rb.expected", __dir__)).split("\n")
failures = []
Laya::Agent.available(dir).each do |backend|
  next if backend == "spinel" # agent_test checks it exactly
  agent = Laya.load(dir, 0, backend)
  cases.each_with_index do |c, i|
    got = JSON.parse(agent.predict_json(JSON.generate(c)))["answers"]
    want = JSON.parse(reference[i])["answers"]
    want.each { |qid, w| compare(backend, qid.to_s, got[qid], w, TOLERANCE[backend], failures) }
  end
end
if failures.empty?
  puts "all backends agree with the reference"
else
  failures.each { |f| puts f }
end
