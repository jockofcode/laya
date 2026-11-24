module Laya
  # rl_agent_config.json: prompt budget and calibration.
  class AgentConfig
    attr_reader :head_layers, :max_len, :head_max_len, :temperature, :temperature_by_options

    def initialize(dir)
      cfg = JSON.parse(File.read(File.join(dir, "rl_agent_config.json")))
      @head_layers = cfg["head_layers"].to_i
      @max_len = cfg.key?("max_len") ? cfg["max_len"].to_i : 512
      @head_max_len = cfg.key?("head_max_len") ? cfg["head_max_len"].to_i : 192
      @temperature = []
      if cfg["temperature"].is_a?(Array)
        cfg["temperature"].each { |t| @temperature << t.to_f }
      else
        @temperature = [1.0, 1.0, 1.0]
      end
      @temperature_by_options = {}
      tbo = cfg["temperature_by_options"]
      tbo.each { |k, v| @temperature_by_options[k.to_s] = v.to_f } if tbo.is_a?(Hash)
      bad = @temperature.size != 3
      @temperature.each { |t| bad = true unless t.finite? && t > 0 }
      @temperature_by_options.each_value { |t| bad = true unless t.finite? && t > 0 }
      raise ArgumentError, "Calibration temperatures must be finite and positive" if bad
    end

    def scale(qtype, k)
      size = if k <= 2 then "2"
             elsif k <= 5 then "3-5"
             elsif k <= 10 then "6-10"
             else "11+"
             end
      bucket = "#{QTYPES.key(qtype)}:#{size}"
      t = @temperature_by_options[bucket]
      t.nil? ? @temperature[qtype] : t
    end
  end

  # Where the encoder + decision head run. Fastest first: "auto" takes the
  # first one that works on this machine. Reorder after timing them with
  # bin/laya_bench.rb.
  #
  #   coreml      laya-coreml's package on the Neural Engine (macOS; needs
  #               coreml/ from bin/fetch_model.sh; prompts up to 96 tokens,
  #               longer ones go to the next backend)
  #   accelerate  C kernels on Apple Accelerate (macOS)
  #   native      portable C kernels (any OS with a C compiler)
  #   spinel      pure Spinel (float64, the reference)
  BACKENDS = ["coreml", "accelerate", "native", "spinel"].freeze

  # Typed decisions with no generated tokens: give it a state (text) and
  # questions, get calibrated probabilities back.
  #
  #   agent = Laya::Agent.new("models/laya-multilingual")
  #   a = agent.ask("I am hungry and there is an apple here.",
  #                 Laya::Question.choice("act", "What should I do?", ["eat", "sleep", "walk"]))
  #   a.choice            # => "eat"
  #   a.probabilities     # => [0.97, 0.01, 0.02]
  class Agent
    attr_reader :tokenizer, :config, :backend, :fallback, :notes
    attr_accessor :threads

    # `threads`: worker threads for the matrix products; 0 picks a default.
    # `backend`: one of BACKENDS, or "auto" (the default; $LAYA_BACKEND
    # overrides it). $LAYA_COREML_UNITS picks Core ML's compute units
    # (cpu_ne, all, cpu, cpu_gpu).
    def initialize(dir, threads = 0, backend = "")
      @dir = dir
      @config = AgentConfig.new(dir)
      @tokenizer = Tokenizer.new(File.join(dir, "tokenizer"))
      @st = SafeTensors.new(File.join(dir, "model.safetensors"))
      @act_head = ActionHead.new(@st)
      @threads = threads > 0 ? threads : Laya.cores
      @notes = []
      @coreml = nil
      @model = nil
      want = backend
      if want.empty?
        env = ENV["LAYA_BACKEND"]
        want = env.nil? || env.empty? ? "auto" : env
      end
      @backend = ""
      if want == "auto"
        BACKENDS.each do |b|
          next unless @backend.empty?
          @backend = b if try_backend(b, false)
        end
      else
        raise ArgumentError, "unknown Laya backend #{want.inspect}; expected auto or #{BACKENDS.join(", ")}" unless BACKENDS.include?(want)
        try_backend(want, true)
        @backend = want
      end
      # Core ML's package has a fixed length; longer prompts need a full model.
      @fallback = @backend
      if @backend == "coreml"
        @fallback = LibLaya.laya_has_accelerate == 1 ? "accelerate" : "native"
      end
    end

    # Backends this build and machine can run (Core ML also needs its package).
    def self.available(dir)
      list = []
      if LibLaya.laya_cml_available == 1 && CoreMLRunner.present?(dir)
        list << "coreml"
      end
      list << "accelerate" if LibLaya.laya_has_accelerate == 1
      list << "native"
      list << "spinel"
      list
    end

    # The backend that runs `question` about `state` ("coreml" unless the
    # prompt is longer than the Core ML package takes).
    def backend_for(state, question)
      seq = prepare(state, question)
      runner = @coreml
      !runner.nil? && runner.fits?(seq) ? "coreml" : @fallback
    end

    # Upgrading a running CPU agent to Core ML without a second agent:
    # open_coreml builds the runner (slow the first time, while it compiles
    # the package: ~23 s; about half a second after that) and leaves the
    # agent alone, so another thread can call it while this one answers;
    # use_coreml then installs it between questions. The CPU backend
    # becomes the fallback for prompts too long for the package, as if the
    # agent had been loaded with "coreml". Raises if Core ML can't open.
    def open_coreml
      raise RuntimeError, "Core ML is only available on macOS" unless LibLaya.laya_cml_available == 1
      raise RuntimeError, "no Core ML package in #{File.join(@dir, "coreml")}" unless CoreMLRunner.present?(@dir)
      units = ENV["LAYA_COREML_UNITS"]
      units = "cpu_ne" if units.nil? || units.empty?
      CoreMLRunner.new(@dir, @st, encoder_window, units)
    end

    def use_coreml(runner)
      @fallback = @backend unless @backend == "coreml"
      @coreml = runner
      @backend = "coreml"
    end

    # The full model for the C / Spinel backends, loaded on first use: with
    # Core ML it is only needed for an over-long prompt.
    def model
      m = @model
      if m.nil?
        kernel = case @fallback
                 when "accelerate" then Model::KERNEL_ACCELERATE
                 when "native" then Model::KERNEL_NATIVE
                 else Model::KERNEL_SPINEL
                 end
        m = Model.new(@dir, @config, @st, @act_head, kernel)
        @model = m
      end
      m
    end

    def prepare(state, question)
      Prompt.build(@tokenizer, state, question, @config.max_len, @config.head_max_len)
    end

    def ask(state, question)
      seq = prepare(state, question)
      runner = @coreml
      out = if !runner.nil? && runner.fits?(seq)
              res = runner.forward(seq, @tokenizer.pad_token_id)
              ModelOutput.new(res[0], @act_head.action(res[1], res[0]))
            else
              model.forward(seq, @threads)
            end
      act = Kernels.softmax(out.action)
      k = seq.markers.size
      scale = @config.scale(seq.qtype, k)
      scale = 1e-3 if scale < 1e-3
      z = Array.new(k, 0.0)
      i = 0
      while i < k
        z[i] = out.logits[i] / scale
        i += 1
      end
      p = Kernels.softmax(z)
      conf = if question.kind == "noul"
               p[1] > 1.0 - p[1] ? p[1] : 1.0 - p[1]
             else
               Laya.entropy_confidence(p)
             end
      Answer.new(question, p, out.logits, act[0], conf)
    end

    def ask_all(state, questions)
      questions.map { |q| ask(state, q) }
    end

    # laya-coreml's predict, JSON in and JSON out:
    #   {"state": "..." or {...}, "questions": {"id": {"type": ..., ...}}}
    # -> {"model": "laya-rl-agent", "answers": {...}, "usage": {...}}
    def predict_json(json, with_logits = false)
      req = JSON.parse(json)
      raise ArgumentError, "request must be a JSON object" unless req.is_a?(Hash)
      st = req["state"]
      state = st.is_a?(String) ? st.to_s : JsonText.dump(st)
      qs = req["questions"]
      raise ArgumentError, "questions must be a dictionary keyed by question id" unless qs.is_a?(Hash)
      questions = []
      qs.each { |id, q| questions << Question.from_hash(id.to_s, q) }
      tokens = 0
      parts = []
      questions.each do |q|
        tokens += prepare(state, q).ids.size
        parts << "#{JsonText.str(q.id)}: #{ask(state, q).to_json(with_logits)}"
      end
      "{\"model\": \"laya-rl-agent\", \"answers\": {#{parts.join(", ")}}, " \
        "\"usage\": {\"input_tokens\": #{tokens}, \"output_tokens\": 0}}"
    end
  end

  class Agent
    private

    # Can `name` run here? Opens Core ML when asked about it. `strict` raises
    # with the reason; otherwise the reason is kept in #notes and false returned.
    def try_backend(name, strict)
      reason = ""
      case name
      when "coreml"
        if LibLaya.laya_cml_available != 1
          reason = "Core ML is only available on macOS"
        elsif !CoreMLRunner.present?(@dir)
          reason = "no Core ML package in #{File.join(@dir, "coreml")} (run bin/fetch_model.sh)"
        else
          units = ENV["LAYA_COREML_UNITS"]
          units = "cpu_ne" if units.nil? || units.empty?
          begin
            @coreml = CoreMLRunner.new(@dir, @st, encoder_window, units)
          rescue => e
            reason = "Core ML failed to load: #{e.message}"
          end
        end
      when "accelerate"
        reason = "Accelerate is only available on macOS" unless LibLaya.laya_has_accelerate == 1
      end
      return true if reason.empty?
      raise RuntimeError, "Laya backend #{name}: #{reason}" if strict
      @notes << "#{name}: #{reason}"
      false
    end

    def encoder_window
      cfg = JSON.parse(File.read(File.join(@dir, "encoder", "config.json")))
      local = cfg.key?("local_attention") ? cfg["local_attention"].to_i : 128
      local / 2
    end
  end

  def self.load(dir, threads = 0, backend = "")
    Agent.new(dir, threads, backend)
  end

  # Normalized Shannon-entropy confidence, 1 - H(p) / log(k), clipped to [0, 1].
  def self.entropy_confidence(p)
    k = p.size
    return 1.0 if k < 2
    ent = 0.0
    p.each do |v|
      c = v < 1e-12 ? 1e-12 : (v > 1.0 ? 1.0 : v)
      ent -= v * Math.log(c)
    end
    c = 1.0 - ent / Math.log(k.to_f)
    c = 0.0 if c < 0.0
    c = 1.0 if c > 1.0
    c
  end

  # Default thread count: $LAYA_THREADS, else $SPINEL_WORKERS (the size of
  # Spinel's worker pool), else 4. Spinel has no portable core count.
  def self.cores
    [ENV["LAYA_THREADS"], ENV["SPINEL_WORKERS"]].each do |v|
      next if v.nil? || v.empty?
      n = v.to_i
      return n if n > 0
    end
    4
  end
end
