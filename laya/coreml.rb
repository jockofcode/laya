module Laya
  # The "coreml" backend: the encoder and decision head run as laya-coreml's
  # Neural Engine package through Core ML (laya/native/laya_coreml.m). This
  # side does what laya_coreml/ane.py does around it: the embedding lookup, the
  # masks' inputs, and (through ActionHead) the act head.
  #
  # The package has a fixed shape (96 tokens, 32 options), so Agent sends a
  # longer prompt to its fallback backend instead.
  class CoreMLRunner
    UNITS = { "cpu_ne" => 0, "all" => 1, "cpu" => 2, "cpu_gpu" => 3 }.freeze

    attr_reader :length, :width, :slots

    def self.package(dir)
      File.join(dir, "coreml", "model.mlpackage")
    end

    def self.compiled_path(dir)
      File.join(dir, "coreml", "model.mlmodelc")
    end

    def self.present?(dir)
      File.exist?(package(dir)) || File.exist?(compiled_path(dir))
    end

    # Has the package been compiled (coreml/model.mlmodelc)? Then opening
    # takes about half a second; before that, the first open compiles it,
    # which took ~23 s on a 6-core Apple Silicon Mac.
    def self.compiled?(dir)
      File.exist?(compiled_path(dir))
    end

    # `units`: "cpu_ne" (CPU + Neural Engine, the validated default), "all",
    # "cpu" or "cpu_gpu". The first open compiles the package and caches it as
    # coreml/model.mlmodelc (~23 s); later opens take about half a second.
    def initialize(dir, st, window, units)
      code = UNITS[units]
      raise ArgumentError, "Core ML compute units must be one of #{UNITS.keys.join(", ")}" if code.nil?
      @handle = LibLaya.laya_cml_open(CoreMLRunner.package(dir), CoreMLRunner.compiled_path(dir), code)
      raise RuntimeError, LibLaya.laya_cml_error if @handle == nil
      @length = LibLaya.laya_cml_length(@handle)
      @width = LibLaya.laya_cml_width(@handle)
      @slots = LibLaya.laya_cml_slots(@handle)
      @st = st
      @window = window
      @embed = st.info("encoder.embeddings.tok_embeddings.weight")
      @type = st.info("type_emb.weight")
      unless @embed.dtype == "F16" && @type.dtype == "F16" && @embed.shape[1] == @width && @type.shape[1] == @width
        raise ArgumentError, "checkpoint embeddings do not match the Core ML package (need F16, width #{@width})"
      end
      @vocab = @embed.shape[0]
      @emb_buf = IO::Buffer.new(@width * @length * 2)
      @type_buf = IO::Buffer.new(@width * 2)
      @out_buf = IO::Buffer.new((@slots + @width) * 4)
    end

    def fits?(seq)
      seq.ids.size <= @length && seq.markers.size <= @slots
    end

    # [option logits (one per marker), pooled CLS state (width)]
    def forward(seq, pad_id)
      n = seq.ids.size
      len = @length
      w = @width
      l = 0
      while l < len
        id = l < n ? seq.ids[l] : pad_id
        raise ArgumentError, "token id #{id} outside the vocabulary" if id < 0 || id >= @vocab
        base = id * w
        c = 0
        while c < w
          @emb_buf.set_value(:u16, (c * len + l) * 2, @st.bits16(@embed, base + c))
          c += 1
        end
        l += 1
      end
      tb = seq.qtype * w
      c = 0
      while c < w
        @type_buf.set_value(:u16, c * 2, @st.bits16(@type, tb + c))
        c += 1
      end
      rc = LibLaya.laya_cml_predict(@handle, @emb_buf, n, @type_buf, seq.markers, seq.markers.size, @window, @out_buf)
      raise RuntimeError, LibLaya.laya_cml_error if rc != 0
      k = seq.markers.size
      logits = Array.new(k, 0.0)
      i = 0
      while i < k
        logits[i] = @out_buf.get_value(:f32, i * 4)
        i += 1
      end
      pooled = Array.new(w, 0.0)
      i = 0
      while i < w
        pooled[i] = @out_buf.get_value(:f32, (@slots + i) * 4)
        i += 1
      end
      [logits, pooled]
    end

    def close
      LibLaya.laya_cml_close(@handle) unless @handle == nil
      @handle = nil
    end
  end
end
