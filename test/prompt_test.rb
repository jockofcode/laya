require "laya"
require_relative "support/laya_test"

# Prompt layout (ids + option marker positions) for each fixture question; the
# snapshot comes from laya-coreml's PromptMixin.prepare.
dir = LayaTest.model_dir
tok = Laya::Tokenizer.new(File.join(dir, "tokenizer"))
cfg = Laya::AgentConfig.new(dir)
JSON.parse(File.read(File.expand_path("fixtures/cases.json", __dir__))).each do |c|
  st = c["state"]
  state = st.is_a?(String) ? st.to_s : Laya::JsonText.dump(st)
  c["questions"].each do |id, q|
    question = Laya::Question.from_hash(id.to_s, q)
    seq = Laya::Prompt.build(tok, state, question, cfg.max_len, cfg.head_max_len)
    puts "#{id} qtype=#{seq.qtype} markers=#{seq.markers.join(" ")}"
    puts seq.ids.join(" ")
  end
end
