module Laya
  # One question laid out for the model:
  #   [CLS] <type> question: <instructions> [SEP] [MASK] opt0 [MASK] opt1 ... [SEP] state [SEP]
  # `markers` are the positions of the [MASK] tokens, one per option.
  class Sequence
    attr_reader :ids, :markers, :qtype

    def initialize(ids, markers, qtype)
      @ids = ids
      @markers = markers
      @qtype = qtype
    end
  end

  # Port of laya-coreml's common.build_prefix / build_sequence.
  module Prompt
    OPTION_TOKENS = 48

    def self.build(tok, state, question, max_len, head_max_len)
      mask = tok.mask_token
      head_ids = tok.encode("#{question.kind} question: #{question.instructions.gsub(mask, " ")}")
      opt_ids = []
      question.options.each do |opt|
        o = [tok.mask_token_id]
        enc = tok.encode(" " + opt.gsub(mask, " "))
        k = 0
        while k < enc.size && k < OPTION_TOKENS
          o << enc[k]
          k += 1
        end
        opt_ids << o
      end
      opt_budget = head_max_len - total(opt_ids)
      if opt_budget < 16
        per = (head_max_len - 16) / [1, opt_ids.size].max
        per = 4 if per < 4
        opt_ids = opt_ids.map { |o| o.size > per ? o[0, per] : o }
        opt_budget = head_max_len - total(opt_ids)
      end
      keep = [8, opt_budget].max
      head_ids = head_ids[0, keep] if head_ids.size > keep
      ids = [tok.cls_token_id]
      head_ids.each { |t| ids << t }
      ids << tok.sep_token_id
      markers = []
      opt_ids.each do |o|
        markers << ids.size
        o.each { |t| ids << t }
      end
      ids << tok.sep_token_id

      room = max_len - ids.size - 1
      room = 0 if room < 0
      st = tok.encode(state.gsub(mask, " "))
      k = 0
      while k < st.size && k < room
        ids << st[k]
        k += 1
      end
      ids << tok.sep_token_id
      ids = ids[0, max_len] if ids.size > max_len
      kept = []
      markers.each { |m| kept << m if m < max_len }
      if kept.size != question.options.size
        raise ArgumentError, "Question #{question.id.inspect} has too many options for the token budget"
      end
      Sequence.new(ids, kept, question.qtype)
    end

    def self.total(lists)
      n = 0
      lists.each { |l| n += l.size }
      n
    end
  end
end
