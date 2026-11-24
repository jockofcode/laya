# JSONL recordings (laya-coreml-snake-v1, the same events laya-coreml writes:
# metadata, frame, round_end, end) and their loader for replay.
module Laya
  module Snake
    class Recorder
      def initialize(path, model_json, settings_json)
        raise ArgumentError, "Recording already exists: #{path}" if File.exist?(path)
        dir = File.dirname(path)
        system("mkdir", "-p", dir) unless File.directory?(dir)
        @file = File.open(path, "w")
        line("{\"type\": \"metadata\", \"format\": \"laya-coreml-snake-v1\", " \
             "\"created_utc\": #{JsonText.str(Time.now.utc.strftime("%Y-%m-%dT%H:%M:%S.%6N+00:00"))}, " \
             "\"model\": #{model_json}, \"settings\": #{settings_json}, " \
             "\"note\": \"Real synchronized inference; board is shown before the announced action. Risk is 1 - P(safe route).\"}")
      end

      def frame(at, game, decision, stats)
        line("{\"type\": \"frame\", \"at\": #{JsonText.float(at)}, \"game\": #{game.to_json}, " \
             "\"decision\": #{decision.to_json}, \"stats\": #{stats.to_json}}")
      end

      def round_end(at, game)
        line("{\"type\": \"round_end\", \"at\": #{JsonText.float(at)}, \"game\": #{game.to_json}}")
      end

      def finish(summary_json, game)
        line("{\"type\": \"end\", \"summary\": #{summary_json}, \"game\": #{game.to_json}}")
        @file.close
      end

      private

      def line(text)
        @file.write(text)
        @file.write("\n")
        @file.flush
      end
    end

    class Frame
      attr_reader :at, :game, :decision, :stats

      def initialize(at, game, decision, stats)
        @at = at
        @game = game
        @decision = decision
        @stats = stats
      end
    end

    # The frames of a recording (Python's or this port's), in time order.
    def self.load_record(path)
      metadata = false
      frames = []
      File.read(path).each_line do |text|
        next if text.strip.empty?
        event = JSON.parse(text)
        kind = event["type"].to_s
        if kind == "metadata"
          metadata = true
        elsif kind == "frame"
          stats = Stats.from_h(event["stats"])
          stats.replay = true
          frames << Frame.new(event["at"].to_f, GameSnapshot.from_h(event["game"]),
                              Decision.from_h(event["decision"]), stats)
        end
      end
      raise ArgumentError, "Recording must contain metadata and real decision frames" if !metadata || frames.empty?
      i = 1
      while i < frames.size
        raise ArgumentError, "Recording timestamps must strictly increase" unless frames[i].at > frames[i - 1].at
        i += 1
      end
      frames
    end

    # numpy-style (linear) percentiles of millisecond timings.
    def self.percentile(sorted, q)
      return 0.0 if sorted.empty?
      pos = (sorted.size - 1) * q / 100.0
      lo = pos.floor
      hi = pos.ceil
      sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)
    end

    def self.percentiles_json(values)
      s = values.sort
      mean = 0.0
      s.each { |v| mean += v }
      mean /= s.size unless s.empty?
      "{\"mean_ms\": #{JsonText.float(mean)}, \"p50_ms\": #{JsonText.float(percentile(s, 50))}, " \
        "\"p95_ms\": #{JsonText.float(percentile(s, 95))}, \"p99_ms\": #{JsonText.float(percentile(s, 99))}, " \
        "\"max_ms\": #{JsonText.float(s.empty? ? 0.0 : s[-1])}}"
    end
  end
end
