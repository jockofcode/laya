require "laya"
require "laya/worker"
require_relative "support/laya_test"

# Laya::Worker on its own thread: it loads the backend Laya.quick_backend
# picks (Core ML when its package is compiled, else the fastest CPU one),
# answers through the queues, and agrees with the reference. The output
# names no backend, so the snapshot holds on any machine.
dir = LayaTest.model_dir
want = Laya::Agent.available(dir).include?("coreml") && Laya::CoreMLRunner.compiled?(dir) ? "coreml" : Laya.cpu_backend(dir)
env = ENV["LAYA_BACKEND"]
want = env unless env.nil? || env.empty?
puts "quick backend as expected: #{Laya.quick_backend(dir) == want}"

worker = Laya::Worker.new(dir)
worker.start
waited = 0
until worker.ready? || worker.status == :failed || waited > 6000
  worker.poll
  sleep 0.01
  waited += 1
end
puts "status: #{worker.status}"
puts "loaded the quick backend: #{worker.backend == want}"

q = Laya::Question.choice("action", "What should the pet do?", ["eat", "sleep", "walk", "push"],
                          ["Eat the food.", "Go to sleep.", "Go for a walk.", "Push the box."])
puts "asked: #{worker.ask(7, "The pet is very hungry and there is food in the bowl.", q)}"
puts "second ask while busy refused: #{!worker.ask(8, "x", q)}"
reply = nil
waited = 0
while reply.nil? && waited < 6000
  worker.poll
  reply = worker.reply
  sleep 0.01
  waited += 1
end
best = 0
reply.probabilities.each_with_index { |p, i| best = i if p > reply.probabilities[best] }
puts "reply id: #{reply.id}, choice: #{["eat", "sleep", "walk", "push"][best]}"
worker.stop
