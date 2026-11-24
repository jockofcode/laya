# The Snake rules, planner and side panel against laya-coreml's own game.py and
# ui.py (tools/snake_oracle.py wrote the snapshot). No model needed: moves come
# from the cycle planner, and one frame is drawn with fixed probabilities.
require "laya"
require "laya/snake"

S = Laya::Snake

p S.hamiltonian_cycle(5, 4).map { |c| "#{c[0]},#{c[1]}" }.join(" ")
[[24, 16, 7, 6], [8, 6, 3, 4], [6, 5, 11, 3]].each do |w, h, seed, len|
  g = S::SnakeGame.new(w, h, seed, len)
  steps = 0
  while g.alive && !g.won && steps < 2000
    moves = g.moves
    if steps % 37 == 0
      reach = g.food_reachability
      puts "#{steps} #{reach[0]} #{reach[1]} " + moves.map { |m| "#{m.direction}:#{m.legal}:#{m.safe}:#{m.advance}:#{m.eats}:#{m.reason}" }.join(" ")
    end
    best = nil
    moves.each { |m| best = m if m.safe && (best.nil? || m.advance > best.advance) }
    g.step(best.direction)
    raise "cycle order broken" unless g.cycle_order_valid
    steps += 1
  end
  puts g.snapshot.to_json
end
g = S::SnakeGame.new(6, 4, 1, 2)
g.step("RIGHT")
puts g.snapshot.to_json
g.step("LEFT")
puts g.snapshot.to_json

g = S::SnakeGame.new(24, 16, 7, 6)
5.times { g.step(g.moves.select { |m| m.safe }.max_by { |m| m.advance }.direction) }
d = S::Decision.new([0.125, 0.5, 0.25, 0.125], "DOWN", "LEFT", ["LEFT"], true, 0.375, 0.875, 9.25, 10.5, 61, 0, 1, "LEFT")
stats = S::Stats.new("M4", "CPU+ANE · FP16", true)
stats.interventions = 3
stats.best = 12
stats.round = 2
stats.elapsed = 75.5
stats.steps_per_second = 11.75
print S.compose(g.snapshot, d, stats).plain, "\n"
