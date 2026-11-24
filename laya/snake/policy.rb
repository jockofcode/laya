# Port of laya_coreml/snake/policy.py: real Laya predictions, with an explicit
# optional deterministic safety shield.
module Laya
  module Snake
    def self.now
      Process.clock_gettime(Process::CLOCK_MONOTONIC)
    end

    # One move: what Laya proposed, what ran, and the evidence.
    class Decision
      attr_reader :probabilities, :proposed, :executed, :safe_directions, :intervened, :dead_end_risk,
                  :food_reachable, :inference_ms, :decision_ms, :input_tokens, :output_tokens,
                  :safe_count, :planner_best, :present

      # probabilities: one per DIRECTIONS entry, in that order.
      def initialize(probabilities, proposed, executed, safe_directions, intervened, dead_end_risk,
                     food_reachable, inference_ms, decision_ms, input_tokens, output_tokens,
                     safe_count, planner_best, present = true)
        @probabilities = probabilities
        @proposed = proposed
        @executed = executed
        @safe_directions = safe_directions
        @intervened = intervened
        @dead_end_risk = dead_end_risk
        @food_reachable = food_reachable
        @inference_ms = inference_ms
        @decision_ms = decision_ms
        @input_tokens = input_tokens
        @output_tokens = output_tokens
        @safe_count = safe_count
        @planner_best = planner_best
        @present = present
      end

      # The "{}" the Python UI draws before the first decision of a round.
      def self.none
        new([0.0, 0.0, 0.0, 0.0], "", "", [], false, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, "", false)
      end

      def probability(direction)
        i = DIRECTIONS.index(direction)
        i.nil? ? 0.0 : @probabilities[i]
      end

      def to_json
        return "{}" unless @present
        probs = DIRECTIONS.each_with_index.map { |d, i| "#{JsonText.str(d)}: #{JsonText.float(@probabilities[i])}" }.join(", ")
        safe = @safe_directions.map { |d| JsonText.str(d) }.join(", ")
        "{\"probabilities\": {#{probs}}, \"proposed\": #{JsonText.str(@proposed)}, " \
          "\"executed\": #{JsonText.str(@executed)}, \"safe_directions\": [#{safe}], " \
          "\"intervened\": #{@intervened}, \"dead_end_risk\": #{JsonText.float(@dead_end_risk)}, " \
          "\"food_reachable\": #{JsonText.float(@food_reachable)}, \"inference_ms\": #{JsonText.float(@inference_ms)}, " \
          "\"decision_ms\": #{JsonText.float(@decision_ms)}, \"input_tokens\": #{@input_tokens}, " \
          "\"output_tokens\": #{@output_tokens}, \"safe_count\": #{@safe_count}, " \
          "\"planner_best\": #{JsonText.str(@planner_best)}}"
      end

      def self.from_h(h)
        return none if !h.is_a?(Hash) || h.empty? || !h.key?("probabilities")
        probs = DIRECTIONS.map { |d| h["probabilities"][d].to_f }
        safe = []
        h["safe_directions"].each { |d| safe << d.to_s }
        new(probs, h["proposed"].to_s, h["executed"].to_s, safe, h["intervened"] == true,
            h["dead_end_risk"].to_f, h["food_reachable"].to_f, h["inference_ms"].to_f,
            h["decision_ms"].to_f, h["input_tokens"].to_i, h["output_tokens"].to_i,
            h["safe_count"].to_i, h["planner_best"].to_s)
      end
    end

    # What the side panel shows besides the board and the decision.
    class Stats
      attr_accessor :hardware, :engine, :guarded, :interventions, :best, :round, :paused, :elapsed,
                    :steps_per_second, :replay

      def initialize(hardware, engine, guarded)
        @hardware = hardware
        @engine = engine
        @guarded = guarded
        @interventions = 0
        @best = 0
        @round = 1
        @paused = false
        @elapsed = 0.0
        @steps_per_second = 0.0
        @replay = false
      end

      def to_json
        "{\"hardware\": #{JsonText.str(@hardware)}, \"engine\": #{JsonText.str(@engine)}, " \
          "\"guarded\": #{@guarded}, \"interventions\": #{@interventions}, \"best\": #{@best}, " \
          "\"round\": #{@round}, \"paused\": #{@paused}, \"elapsed\": #{JsonText.float(@elapsed)}, " \
          "\"steps_per_second\": #{JsonText.float(@steps_per_second)}}"
      end

      def self.from_h(h)
        s = new(h.key?("hardware") ? h["hardware"].to_s : "Apple silicon",
                h.key?("engine") ? h["engine"].to_s : "Laya", h["guarded"] != false)
        s.interventions = h["interventions"].to_i
        s.best = h["best"].to_i
        s.round = h.key?("round") ? h["round"].to_i : 1
        s.paused = h["paused"] == true
        s.elapsed = h["elapsed"].to_f
        s.steps_per_second = h["steps_per_second"].to_f
        s
      end
    end

    def self.hardware_name
      if `uname -s`.strip == "Darwin"
        name = `sysctl -n machdep.cpu.brand_string 2>/dev/null`.strip
        return name.start_with?("Apple ") ? name[6, name.length - 6] : name unless name.empty?
      end
      `uname -m`.strip
    end

    # The engine line of the side panel, e.g. "CPU+ANE · FP16".
    def self.engine_name(agent)
      case agent.backend
      when "coreml"
        units = ENV["LAYA_COREML_UNITS"]
        units = "cpu_ne" if units.nil? || units.empty?
        device = { "cpu_ne" => "CPU+ANE", "cpu_gpu" => "CPU+GPU", "cpu" => "CPU", "all" => "ALL" }[units] || units
        "#{device} · FP16"
      when "accelerate" then "Accelerate · FP32"
      when "native" then "C · FP32"
      else "Spinel · FP64"
      end
    end

    class LayaPolicy
      attr_reader :agent, :prompt, :hardware, :engine, :model_dir
      attr_accessor :guarded

      # `prompt`: "compact" (default) or "detailed", as laya-coreml-snake.
      def initialize(agent, model_dir, guarded = true, prompt = "compact")
        raise ArgumentError, "prompt must be compact or detailed" unless prompt == "compact" || prompt == "detailed"
        @agent = agent
        @model_dir = model_dir
        @guarded = guarded
        @prompt = prompt
        @hardware = Snake.hardware_name
        @engine = Snake.engine_name(agent)
      end

      def metadata_json
        "{\"name\": #{JsonText.str(File.basename(@model_dir))}, \"backend\": #{JsonText.str(@agent.backend)}, " \
          "\"long_prompt_backend\": #{JsonText.str(@agent.fallback)}, \"engine\": #{JsonText.str(@engine)}, " \
          "\"hardware\": #{JsonText.str(@hardware)}, \"laya_spinel\": #{JsonText.str(Laya::VERSION)}, " \
          "\"threads\": #{@agent.threads}, \"network\": \"offline\", \"prompt\": #{JsonText.str(@prompt)}, " \
          "\"policy\": \"Laya probabilities over planner features; optional cycle safety shield\"}"
      end

      def decide(game)
        started = Snake.now
        moves = game.moves
        safe = moves.select { |m| m.safe }
        raise RuntimeError, "Cycle safety invariant violated: no safe action" if safe.empty? && @guarded
        preferred = "NONE"
        unless safe.empty?
          best = safe[0]
          safe.each { |m| best = m if m.advance > best.advance }
          preferred = best.direction
        end
        reach = game.food_reachability
        reachable = reach[0]
        space = reach[1]
        descriptions = []
        if @prompt == "compact"
          moves.each do |m|
            descriptions << if !m.legal then "Blocked. Collision."
                            elsif !m.safe then "Unsafe. Traps the snake."
                            elsif m.eats then "Safe. Eat food now. Best."
                            elsif m.direction == preferred then "Safe. Best route to food."
                            else "Safe. Slower route."
                            end
          end
          state = "Safe route: #{safe.empty? ? "no" : "yes"}. Food reachable through empty cells: #{reachable ? "yes" : "no"}."
          move_q = Question.choice("move", "Choose the best safe move toward food.", DIRECTIONS.dup, descriptions)
          risk_q = Question.noul("risk", "Is a safe route available?")
          food_q = Question.noul("food", "Is food reachable through empty cells?")
        else
          moves.each do |m|
            descriptions << if !m.legal then "Collision: #{m.reason}. Unsafe."
                            elsif !m.safe then "Unsafe route. Risk of trapping the snake."
                            elsif m.eats then "Safe. Eat the food immediately. Best move."
                            elsif m.direction == preferred then "Safe. Best progress toward food."
                            else "Safe but less progress toward food."
                            end
          end
          state = "Snake game. #{safe.size} safe directions available. " \
                  "Food reachable through empty cells: #{reachable ? "yes" : "no"}. " \
                  "Open cells: #{space}. Snake length: #{game.body.size}. " \
                  "#{safe.empty? ? "The snake is trapped." : "There is a safe route forward."}"
          move_q = Question.choice("move", "Select the safest move with best progress toward food. Avoid collisions.",
                                   DIRECTIONS.dup, descriptions)
          risk_q = Question.noul("risk", "Is there a safe route forward for the snake?")
          food_q = Question.noul("food", "Is food reachable through the currently empty cells?")
        end
        questions = [move_q, risk_q, food_q]
        tokens = 0
        questions.each { |q| tokens += @agent.prepare(state, q).ids.size }
        inference_start = Snake.now
        answers = @agent.ask_all(state, questions)
        inference_ms = (Snake.now - inference_start) * 1000.0
        probs = answers[0].probabilities
        scores = probs + [answers[1].noul, answers[2].noul]
        scores.each do |v|
          raise RuntimeError, "Model returned an invalid probability; no move executed" unless v.finite? && v >= 0.0 && v <= 1.0
        end
        proposed = DIRECTIONS[answers[0].best_index]
        allowed = safe.map { |m| m.direction }
        executed = proposed
        if @guarded && !allowed.include?(proposed)
          executed = allowed[0]
          allowed.each { |d| executed = d if probs[DIRECTIONS.index(d)] > probs[DIRECTIONS.index(executed)] }
        end
        Decision.new(probs, proposed, executed, allowed, proposed != executed, 1.0 - answers[1].noul,
                     answers[2].noul, inference_ms, (Snake.now - started) * 1000.0, tokens, 0,
                     safe.size, preferred)
      end
    end
  end
end
