# Times every Laya backend this machine can run, to choose the "auto" order
# (Laya::BACKENDS in laya/agent.rb), and reports how far each one's
# probabilities are from the pure-Spinel float64 reference.
#
#   laya_bench MODEL_DIR [ROUNDS]       (LAYA_THREADS sets the thread count)
require "laya"

def now = Process.clock_gettime(Process::CLOCK_MONOTONIC)

dir = ARGV[0] || "models/laya-multilingual"
rounds = ARGV.size > 1 ? ARGV[1].to_i : 5
rounds = 1 if rounds < 1

short_state = "The family has a bunch of food likes and dislikes. Most like chicken, peppers, onions. One dislikes peppers."
long_state = "The mossback wakes at the edge of the hollow. The air is cold and the light is fading. " \
             "Earlier it ate two berries and drank from the stream, but that was a long time ago. " \
             "A larger creature has been seen near the rocks to the north, and it growled twice. " \
             "To the south there is a patch of soft moss where the mossback usually sleeps. " \
             "Its friend, a smaller mossback, is calling from the east near a fallen log covered in mushrooms."
short_q = Laya::Question.choice("arrangement", "How should I present dinner?",
                                ["premix the ingredients", "have them separate", "have each person cook their own"])
long_q = Laya::Question.choice("direction", "Which way should the mossback go?", ["north", "south", "east", "west"],
                               ["toward the rocks", "to the moss bed", "to the friend", "to the stream"])

def max_diff(a, b)
  m = 0.0
  a.each_with_index { |v, i| d = (v - b[i]).abs; m = d if d > m }
  m
end

ref_short = []
ref_long = []
rows = []
backends = Laya::Agent.available(dir).reverse # spinel first: it is the reference
backends.each do |b|
  t0 = now
  agent = Laya.load(dir, 0, b)
  load_s = now - t0
  n_short = agent.prepare(short_state, short_q).ids.size
  n_long = agent.prepare(long_state, long_q).ids.size
  timings = []
  diffs = []
  [[short_state, short_q], [long_state, long_q]].each_with_index do |pair, i|
    a = agent.ask(pair[0], pair[1]) # warm-up
    t = now
    rounds.times { agent.ask(pair[0], pair[1]) }
    timings << (now - t) * 1000.0 / rounds
    if b == "spinel"
      (i == 0 ? ref_short : ref_long).concat(a.probabilities)
      diffs << 0.0
    else
      diffs << max_diff(a.probabilities, i == 0 ? ref_short : ref_long)
    end
  end
  ran = agent.backend_for(long_state, long_q)
  rows << [b, load_s, timings[0], timings[1], [diffs[0], diffs[1]].max, ran]
  $stderr.puts "#{b}: done"
end

puts "threads #{Laya.cores}, #{rounds} rounds"
puts format("%-11s %8s %12s %12s %10s  %s", "backend", "load s", "short ms", "long ms", "max |dp|", "long prompt ran on")
rows.sort_by { |r| r[2] }.each do |r|
  puts format("%-11s %8.2f %12.1f %12.1f %10.5f  %s", r[0], r[1], r[2], r[3], r[4], r[5])
end
