require "laya"

# Small kernel checks that need no checkpoint (CRuby is the oracle).
puts Laya::Half.table[0x3c00]
puts Laya::Half.table[0xc000]
puts Laya::Half.table[0x0001]
puts Laya::Half.table[0x7bff]

w = IO::Buffer.new(9 * 5 * 4)
i = 0
while i < 45
  w.set_value(:f32, i * 4, ((i * 7) % 13 - 6) * 0.25)
  i += 1
end
m = Laya::Matrix.new(9, 5, w)
x = Array.new(3 * 5) { |j| (j % 4) - 1.5 }
one = Laya::Kernels.linear(x, 3, m, [], 1)
puts one.map { |v| v.round(6) }.inspect
puts Laya::Kernels.linear(x, 3, m, Array.new(9) { |j| j * 0.5 }, 1).map { |v| v.round(6) }.inspect
puts Laya::Kernels.layer_norm([1.0, 2.0, 4.0, 8.0], 1, 4, [1.0, 1.0, 2.0, 2.0], [], 1e-5).map { |v| v.round(6) }.inspect
puts Laya::Kernels.gelu(0.7).round(9)
puts Laya::Kernels.softmax([1.0, 2.0, 3.0]).map { |v| v.round(9) }.inspect
puts Laya.entropy_confidence([0.25, 0.25, 0.5]).round(9)
puts Laya::JsonText.dump({ "a" => [1, 2.5, nil, true], "b" => "é\n\"", "c" => 1e16, "d" => { "e" => -0.5 } })
puts Laya::JsonText.dump("é😀\u0001", true)
q = Laya::Question.noul("x", "Is it?")
puts q.options.inspect
q = Laya::Question.score("s", "How?", ["low", "high"])
puts q.options.inspect
q = Laya::Question.choice("c", "Which?", ["a", "b"], ["first", ""])
puts q.options.inspect
