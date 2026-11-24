require "laya"
require_relative "support/laya_test"

# Token ids for each fixture string; the snapshot comes from Hugging Face
# `tokenizers` (tools/make_fixtures.py).
tok = Laya::Tokenizer.new(File.join(LayaTest.model_dir, "tokenizer"))
JSON.parse(File.read(File.expand_path("fixtures/tokenizer_strings.json", __dir__))).each do |s|
  puts tok.encode(s.to_s).join(" ")
end
