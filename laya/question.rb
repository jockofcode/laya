module Laya
  QTYPES = { "choice" => 0, "score" => 1, "noul" => 2 }.freeze

  # One typed question. Build them with the class methods:
  #
  #   Laya::Question.noul("hungry", "Is the creature hungry?")
  #   Laya::Question.choice("act", "What next?", ["eat", "sleep", "walk"])
  #   Laya::Question.choice("act", "What next?", ["eat", "sleep"], ["eat the food", ""])
  #   Laya::Question.score("mood", "How content is it?", ["miserable", "fine", "delighted"])
  #
  # `labels` are what the answer reports (choice labels, score levels "0".."k-1",
  # noul "false"/"true"); `options` are the option texts the model reads.
  class Question
    attr_reader :id, :kind, :instructions, :labels, :options, :legend_json

    def self.choice(id, instructions, labels, descriptions = [])
      raise ArgumentError, "choice #{id} needs at least one label" if labels.empty?
      seen = {}
      labels.each do |l|
        raise ArgumentError, "choice labels must be unique (#{l})" if seen.key?(l)
        seen[l] = true
      end
      options = []
      i = 0
      while i < labels.size
        d = i < descriptions.size ? descriptions[i] : ""
        options << (d.empty? ? labels[i] : "#{labels[i]}: #{d}")
        i += 1
      end
      new(id, "choice", instructions, labels.dup, options, [])
    end

    # `levels` are the rendered criterion texts, lowest first. `legend_json`
    # (JSON text per level) is only for the hash adapter, so a structured
    # criterion is echoed back as the JSON value it was.
    def self.score(id, instructions, levels, legend_json = [])
      raise ArgumentError, "score #{id} needs at least one level" if levels.empty?
      labels = []
      options = []
      legend = []
      i = 0
      while i < levels.size
        labels << i.to_s
        options << "level #{i}: #{levels[i]}"
        legend << (i < legend_json.size ? legend_json[i] : JsonText.str(levels[i]))
        i += 1
      end
      new(id, "score", instructions, labels, options, legend)
    end

    def self.noul(id, instructions, false_text = "", true_text = "")
      f = false_text.empty? ? "no, the statement does not hold" : false_text
      t = true_text.empty? ? "yes, the statement holds" : true_text
      new(id, "noul", instructions, ["false", "true"], ["false: #{f}", "true: #{t}"], [])
    end

    def initialize(id, kind, instructions, labels, options, legend_json)
      @id = id
      @kind = kind
      @instructions = instructions
      @labels = labels
      @options = options
      @legend_json = legend_json
    end

    def qtype
      QTYPES[@kind]
    end

    # laya-coreml's question dictionary, as JSON.parse returns it:
    #   {"type" => "choice", "instructions" => "...", "criteria" => [...] or {...}}
    def self.from_hash(id, q)
      raise ArgumentError, "question #{id} must be a dictionary" unless q.is_a?(Hash)
      kind = q["type"].to_s
      raise ArgumentError, "Unknown question type #{kind.inspect}; expected choice, score, or noul" unless QTYPES.key?(kind)
      raise ArgumentError, "Question is missing instructions" unless q.key?("instructions")
      ins = q["instructions"]
      instructions = ins.is_a?(String) ? ins.to_s : JsonText.dump(ins, true)
      crit = q["criteria"]
      if kind == "choice"
        labels = []
        descs = []
        if crit.is_a?(Array)
          crit.each do |c|
            raise ArgumentError, "Choice labels must be strings" unless c.is_a?(String)
            labels << c.to_s
            descs << ""
          end
        elsif crit.is_a?(Hash)
          crit.each do |k, v|
            labels << k.to_s
            descs << (v.nil? ? "" : criterion(v))
          end
        else
          raise ArgumentError, "Choice criteria must be a nonempty dictionary or list"
        end
        raise ArgumentError, "Choice criteria must be a nonempty dictionary or list" if labels.empty?
        choice(id, instructions, labels, descs)
      elsif kind == "score"
        raise ArgumentError, "Score criteria must be a nonempty list" unless crit.is_a?(Array) && crit.size > 0
        levels = []
        legend = []
        crit.each do |c|
          levels << criterion(c)
          legend << JsonText.dump(c)
        end
        score(id, instructions, levels, legend)
      else
        f = ""
        t = ""
        unless crit.nil?
          raise ArgumentError, "Noul criteria must be a dictionary with false/true descriptions" unless crit.is_a?(Hash)
          f = criterion(crit["false"]) unless crit["false"].nil?
          t = criterion(crit["true"]) unless crit["true"].nil?
        end
        noul(id, instructions, f, t)
      end
    end

    # common.render_criterion: strings pass through, anything else is JSON.
    def self.criterion(v)
      v.is_a?(String) ? v.to_s : JsonText.dump(v)
    end
  end

  # The answer to one question. Probabilities are unrounded; to_json rounds to
  # four places as laya-coreml does.
  class Answer
    attr_reader :question, :probabilities, :logits, :act_probability, :confidence

    def initialize(question, probabilities, logits, act_probability, confidence)
      @question = question
      @probabilities = probabilities
      @logits = logits
      @act_probability = act_probability
      @confidence = confidence
    end

    def id
      @question.id
    end

    def kind
      @question.kind
    end

    def labels
      @question.labels
    end

    # Index of the most probable option (first one on a tie, like argmax).
    def best_index
      best = 0
      i = 1
      while i < @probabilities.size
        best = i if @probabilities[i] > @probabilities[best]
        i += 1
      end
      best
    end

    # choice: the winning label.
    def choice
      @question.labels[best_index]
    end

    # score: expected level, sum(i * p_i).
    def score
      s = 0.0
      i = 0
      while i < @probabilities.size
        s += i * @probabilities[i]
        i += 1
      end
      s
    end

    # noul: probability the statement holds.
    def noul
      @probabilities[1]
    end

    def yes?
      noul > 0.5
    end

    def probability(label)
      i = @question.labels.index(label)
      i.nil? ? 0.0 : @probabilities[i]
    end

    def to_json(with_logits = false)
      r = 4
      s = +"{\"type\": #{JsonText.str(kind)}, "
      if kind == "noul"
        s << "\"confidence\": #{JsonText.float(@confidence.round(r))}, "
        s << "\"action\": {\"act_probability\": #{JsonText.float(@act_probability.round(r))}}, "
        s << "\"noul\": #{JsonText.float(noul.round(r))}"
      else
        s << "\"confidence\": #{JsonText.float(@confidence.round(r))}, "
        s << "\"action\": {\"act_probability\": #{JsonText.float(@act_probability.round(r))}}, "
        if kind == "choice"
          s << "\"choice\": #{JsonText.str(choice)}, "
        else
          s << "\"score\": #{JsonText.float(score.round(r))}, \"legend\": {"
          @question.legend_json.each_with_index do |v, i|
            s << ", " if i > 0
            s << "\"#{i}\": #{v}"
          end
          s << "}, "
        end
        s << "\"probabilities\": {"
        @question.labels.each_with_index do |l, i|
          s << ", " if i > 0
          s << "#{JsonText.str(l)}: #{JsonText.float(@probabilities[i].round(r))}"
        end
        s << "}"
      end
      if with_logits
        s << ", \"logits\": ["
        @logits.each_with_index do |v, i|
          s << ", " if i > 0
          s << JsonText.float(v.round(5))
        end
        s << "]"
      end
      s << "}"
      s
    end
  end
end
