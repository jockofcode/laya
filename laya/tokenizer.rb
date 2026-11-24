module Laya
  # A token the vocabulary matches in raw text before anything else runs
  # (<mask>, "\n\n", <b>, ...), as Hugging Face's AddedVocabulary does.
  class AddedToken
    attr_reader :content, :chars, :id, :lstrip, :rstrip

    def initialize(content, id, lstrip, rstrip)
      @content = content
      @chars = content.chars
      @id = id
      @lstrip = lstrip
      @rstrip = rstrip
    end
  end

  # The checkpoint's tokenizer.json (Gemma-style byte-fallback BPE) without the
  # Rust `tokenizers` library. Only the pieces this tokenizer uses are
  # implemented, and the constructor refuses a tokenizer.json that needs others:
  #
  #   added tokens   leftmost-longest match on the raw text (lstrip / rstrip)
  #   normalizer     Replace " " -> "▁"
  #   pre-tokenizer  Metaspace "▁", prepend_scheme always, split
  #   model          BPE, byte_fallback, fuse_unk, no dropout
  class Tokenizer
    META = "▁"
    PAIR = 1 << 20

    attr_reader :cls_token_id, :sep_token_id, :pad_token_id, :mask_token_id, :unk_token_id
    attr_reader :mask_token, :vocab_size

    def initialize(dir)
      spec = JSON.parse(File.read(File.join(dir, "tokenizer.json")))
      config = JSON.parse(File.read(File.join(dir, "tokenizer_config.json")))
      model = spec["model"]
      check(model["type"].to_s == "BPE", "model type #{model["type"]}")
      check(model["dropout"].nil?, "BPE dropout")
      check(model["continuing_subword_prefix"].nil? && model["end_of_word_suffix"].nil?, "subword affixes")
      check(model["ignore_merges"] != true, "ignore_merges")
      check(model["byte_fallback"] == true, "BPE without byte_fallback")
      norm = spec["normalizer"]
      check(!norm.nil? && norm["type"].to_s == "Replace" && norm["pattern"]["String"].to_s == " " &&
            norm["content"].to_s == META, "normalizer")
      pre = spec["pre_tokenizer"]
      check(!pre.nil? && pre["type"].to_s == "Metaspace" && pre["replacement"].to_s == META &&
            pre["prepend_scheme"].to_s == "always" && pre["split"] == true, "pre_tokenizer")

      @vocab = {}
      model["vocab"].each { |k, v| @vocab[k.to_s] = v.to_i }
      @vocab_size = @vocab.size

      # (left id, right id) -> rank and merged id, packed into one Integer each.
      @merges = {}
      rank = 0
      model["merges"].each do |m|
        if m.is_a?(String)
          sp = m.to_s.index(" ")
          a = m.to_s[0, sp]
          b = m.to_s[sp + 1, m.to_s.length - sp - 1]
        else
          a = m[0].to_s
          b = m[1].to_s
        end
        ia = @vocab[a]
        ib = @vocab[b]
        ic = @vocab[a + b]
        if !ia.nil? && !ib.nil? && !ic.nil?
          key = ia * PAIR + ib
          @merges[key] = rank * PAIR + ic unless @merges.key?(key)
        end
        rank += 1
      end

      @unk_token_id = -1
      unk = model["unk_token"]
      @unk_token_id = @vocab[unk.to_s] || -1 unless unk.nil?
      @fuse_unk = model["fuse_unk"] == true

      @byte_ids = Array.new(256, -1)
      b = 0
      while b < 256
        @byte_ids[b] = @vocab[format("<0x%02X>", b)] || -1
        b += 1
      end

      @added = []
      @added_by_first = {}
      spec["added_tokens"].each do |t|
        check(t["normalized"] != true, "normalized added token #{t["content"]}")
        tok = AddedToken.new(t["content"].to_s, t["id"].to_i, t["lstrip"] == true, t["rstrip"] == true)
        next if tok.chars.empty?
        @added << tok
        first = tok.chars[0]
        list = @added_by_first[first]
        if list.nil?
          list = []
          @added_by_first[first] = list
        end
        list << tok
      end
      @added_by_first.each_value { |list| list.sort_by! { |t| -t.chars.size } }

      @cls_token_id = special(config, "cls_token")
      @sep_token_id = special(config, "sep_token")
      @pad_token_id = special(config, "pad_token")
      @mask_token_id = special(config, "mask_token")
      @mask_token = config["mask_token"].to_s
      @cache = {}
    end

    def token_to_id(token)
      @vocab[token]
    end

    # Token ids for `text`, with no special tokens added.
    def encode(text)
      ids = []
      chars = text.chars
      n = chars.size
      seg_start = 0
      i = 0
      while i < n
        tok = match_added(chars, i)
        if tok.nil?
          i += 1
          next
        end
        seg_end = i
        if tok.lstrip
          seg_end -= 1 while seg_end > seg_start && space?(chars[seg_end - 1])
        end
        encode_segment(chars, seg_start, seg_end, ids)
        ids << tok.id
        i += tok.chars.size
        if tok.rstrip
          i += 1 while i < n && space?(chars[i])
        end
        seg_start = i
      end
      encode_segment(chars, seg_start, n, ids)
      ids
    end

    private

    def check(ok, what)
      raise ArgumentError, "tokenizer.json uses an unsupported feature: #{what}" unless ok
    end

    def special(config, name)
      value = config[name]
      value = value["content"] if value.is_a?(Hash)
      id = value.nil? ? nil : @vocab[value.to_s]
      raise ArgumentError, "tokenizer is missing a valid #{name}" if id.nil?
      id
    end

    def space?(c)
      c == " " || c == "\t" || c == "\n" || c == "\r" || c == "\f" || c == "\v"
    end

    def match_added(chars, i)
      list = @added_by_first[chars[i]]
      return nil if list.nil?
      n = chars.size
      list.each do |tok|
        len = tok.chars.size
        next if i + len > n
        j = 1
        j += 1 while j < len && chars[i + j] == tok.chars[j]
        return tok if j == len
      end
      nil
    end

    # Normalizer + Metaspace pre-tokenizer + BPE over chars[from...to].
    def encode_segment(chars, from, to, ids)
      return if to <= from
      word = +""
      word << META unless chars[from] == " " || chars[from] == META
      k = from
      while k < to
        c = chars[k]
        if c == " " || c == META
          unless word.empty?
            bpe(word, ids)
            word = +""
          end
          word << META
        else
          word << c
        end
        k += 1
      end
      bpe(word, ids) unless word.empty?
    end

    def bpe(word, ids)
      cached = @cache[word]
      if cached.nil?
        cached = merge_word(word)
        @cache[word] = cached if @cache.size < 100_000
      end
      cached.each { |t| ids << t }
    end

    def merge_word(word)
      syms = []
      last_unk = false
      word.each_char do |c|
        id = @vocab[c]
        if !id.nil?
          syms << id
          last_unk = false
          next
        end
        bytes = c.bytes
        fallback = []
        bytes.each do |byte|
          bid = @byte_ids[byte]
          fallback << bid if bid >= 0
        end
        if fallback.size == bytes.size
          fallback.each { |t| syms << t }
          last_unk = false
        elsif @unk_token_id >= 0
          syms << @unk_token_id unless @fuse_unk && last_unk
          last_unk = true
        end
      end
      # Repeatedly merge the adjacent pair with the lowest rank, leftmost first:
      # the order Hugging Face's priority queue produces.
      loop do
        best = -1
        best_rank = -1
        best_id = 0
        j = 0
        while j + 1 < syms.size
          m = @merges[syms[j] * PAIR + syms[j + 1]]
          if !m.nil?
            r = m / PAIR
            if best < 0 || r < best_rank
              best = j
              best_rank = r
              best_id = m % PAIR
            end
          end
          j += 1
        end
        break if best < 0
        syms[best] = best_id
        syms.delete_at(best + 1)
      end
      syms
    end
  end
end
