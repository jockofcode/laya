require "laya"
require_relative "support/laya_test"

# Full forward pass on every fixture case. The snapshot is tools/reference.py's
# float64 numpy port of the upstream model (answers rounded to 4 places,
# option logits to 5).
agent = Laya.load(LayaTest.model_dir, 0, "spinel")
File.read(File.expand_path("fixtures/cases.json", __dir__)).then { |s| JSON.parse(s) }.each do |c|
  puts agent.predict_json(JSON.generate(c), true)
end
