module Laya
  class EncoderLayer
    attr_reader :attn_norm, :wqkv, :wo, :mlp_norm, :wi, :mlp_out, :window, :cos, :sin

    def initialize(attn_norm, wqkv, wo, mlp_norm, wi, mlp_out, window, theta)
      @attn_norm = attn_norm
      @wqkv = wqkv
      @wo = wo
      @mlp_norm = mlp_norm
      @wi = wi
      @mlp_out = mlp_out
      @window = window
      @theta = theta
      @cos = []
      @sin = []
      @table_len = 0
    end

    # Rotary tables cover at least n positions (grown on demand, shared by
    # every call after).
    def rope(n, head_dim)
      if n > @table_len
        len = @table_len * 2
        len = 128 if len < 128
        len = n if len < n
        tables = Kernels.rope_tables(len, head_dim, @theta)
        @cos = tables[0]
        @sin = tables[1]
        @table_len = len
      end
    end
  end

  class HeadLayer
    attr_reader :norm1_w, :norm1_b, :in_w, :in_b, :out_w, :out_b, :norm2_w, :norm2_b, :l1_w, :l1_b, :l2_w, :l2_b

    def initialize(st, prefix)
      @norm1_w = st.vector(prefix + "norm1.weight")
      @norm1_b = st.vector(prefix + "norm1.bias")
      @in_w = st.matrix(prefix + "self_attn.in_proj_weight")
      @in_b = st.vector(prefix + "self_attn.in_proj_bias")
      @out_w = st.matrix(prefix + "self_attn.out_proj.weight")
      @out_b = st.vector(prefix + "self_attn.out_proj.bias")
      @norm2_w = st.vector(prefix + "norm2.weight")
      @norm2_b = st.vector(prefix + "norm2.bias")
      @l1_w = st.matrix(prefix + "linear1.weight")
      @l1_b = st.vector(prefix + "linear1.bias")
      @l2_w = st.matrix(prefix + "linear2.weight")
      @l2_b = st.vector(prefix + "linear2.bias")
    end
  end

  # Raw model outputs for one sequence: one scorer logit per option marker and
  # the two action logits.
  class ModelOutput
    attr_reader :logits, :action

    def initialize(logits, action)
      @logits = logits
      @action = action
    end
  end

  # The act / escalate head: reads the pooled CLS state plus four features of
  # the option distribution. Shared by the Spinel / C forward pass and the
  # Core ML backend (where the rest of the model runs in Core ML).
  class ActionHead
    def initialize(st)
      @w0 = st.matrix("act_head.0.weight")
      @b0 = st.vector("act_head.0.bias")
      @w2 = st.matrix("act_head.2.weight")
      @b2 = st.vector("act_head.2.bias")
    end

    def action(pooled, logits)
      d = pooled.size
      k = logits.size
      p = Kernels.softmax(logits)
      kk = k < 2 ? 2 : k
      ent = 0.0
      p.each { |v| ent -= v * Math.log(v < 1e-9 ? 1e-9 : v) }
      ent /= Math.log(kk.to_f)
      top0 = 0.0
      top1 = 0.0
      p.each do |v|
        if v > top0
          top1 = top0
          top0 = v
        elsif v > top1
          top1 = v
        end
      end
      feats = Array.new(d + 4, 0.0)
      j = 0
      while j < d
        feats[j] = pooled[j]
        j += 1
      end
      feats[d] = top0
      feats[d + 1] = top0 - top1
      feats[d + 2] = ent
      feats[d + 3] = kk / 255.0
      a = Kernels.gelu!(Kernels.linear(feats, 1, @w0, @b0, 1))
      Kernels.linear(a, 1, @w2, @b2, 1)
    end
  end

  # The Laya decision model: a ModernBERT encoder, a 2-layer transformer head,
  # a per-option scorer and an act / escalate head. Port of laya-coreml's
  # torch_model.DecisionModel.
  class Model
    KERNEL_SPINEL = 0
    KERNEL_NATIVE = 1
    KERNEL_ACCELERATE = 2

    attr_reader :hidden, :heads, :layers, :kernel

    # `kernel`: KERNEL_SPINEL (pure Spinel), KERNEL_NATIVE (portable C) or
    # KERNEL_ACCELERATE (Apple Accelerate) for the matrix products, attention
    # and GELU gate.
    def initialize(dir, agent_cfg, st, act_head, kernel)
      @kernel = kernel
      @act_head = act_head
      cfg = JSON.parse(File.read(File.join(dir, "encoder", "config.json")))
      raise ArgumentError, "only ModernBERT checkpoints are supported" unless cfg["model_type"].to_s == "modernbert"
      act = cfg["hidden_activation"]
      raise ArgumentError, "only GELU ModernBERT checkpoints are supported" unless act.nil? || act.to_s == "gelu"
      @hidden = cfg["hidden_size"].to_i
      @heads = cfg["num_attention_heads"].to_i
      @intermediate = cfg["intermediate_size"].to_i
      @eps = cfg.key?("norm_eps") ? cfg["norm_eps"].to_f : 1e-5
      @vocab_size = cfg["vocab_size"].to_i
      local = cfg.key?("local_attention") ? cfg["local_attention"].to_i : 128
      every = cfg.key?("global_attn_every_n_layers") ? cfg["global_attn_every_n_layers"].to_i : 3
      count = cfg["num_hidden_layers"].to_i
      kinds = []
      if cfg["layer_types"].is_a?(Array)
        cfg["layer_types"].each { |k| kinds << k.to_s }
      else
        i = 0
        while i < count
          kinds << (i % every == 0 ? "full_attention" : "sliding_attention")
          i += 1
        end
      end
      raise ArgumentError, "invalid layer_types" unless kinds.size == count

      @st = st
      @embed_name = "encoder.embeddings.tok_embeddings.weight"
      @embed_norm = st.vector("encoder.embeddings.norm.weight")
      @layers = []
      i = 0
      while i < count
        kind = kinds[i]
        raise ArgumentError, "invalid layer type #{kind}" unless kind == "full_attention" || kind == "sliding_attention"
        p = "encoder.layers.#{i}."
        theta = rope_theta(cfg, kind)
        window = kind == "full_attention" ? -1 : local / 2
        attn_norm = i == 0 && !st.include?(p + "attn_norm.weight") ? [] : st.vector(p + "attn_norm.weight")
        @layers << EncoderLayer.new(attn_norm, st.matrix(p + "attn.Wqkv.weight"), st.matrix(p + "attn.Wo.weight"),
                                    st.vector(p + "mlp_norm.weight"), st.matrix(p + "mlp.Wi.weight"),
                                    st.matrix(p + "mlp.Wo.weight"), window, theta)
        i += 1
      end
      @final_norm = st.vector("encoder.final_norm.weight")
      @type_emb = st.vector("type_emb.weight")
      @head = []
      i = 0
      while i < agent_cfg.head_layers
        @head << HeadLayer.new(st, "head.layers.#{i}.")
        i += 1
      end
      @scorer_norm_w = st.vector("scorer.0.weight")
      @scorer_norm_b = st.vector("scorer.0.bias")
      @scorer_1 = st.matrix("scorer.1.weight")
      @scorer_1_b = st.vector("scorer.1.bias")
      @scorer_3 = st.matrix("scorer.3.weight")
      @scorer_3_b = st.vector("scorer.3.bias")
    end

    def forward(seq, threads)
      d = @hidden
      ids = seq.ids
      n = ids.size
      hd = d / @heads

      x = Array.new(n * d, 0.0)
      r = 0
      while r < n
        id = ids[r]
        raise ArgumentError, "token id #{id} outside the vocabulary" if id < 0 || id >= @vocab_size
        row = @st.row(@embed_name, id)
        j = 0
        while j < d
          x[r * d + j] = row[j]
          j += 1
        end
        r += 1
      end
      x = Kernels.layer_norm(x, n, d, @embed_norm, [], @eps)

      @layers.each do |layer|
        layer.rope(n, hd)
        h = layer.attn_norm.empty? ? x : Kernels.layer_norm(x, n, d, layer.attn_norm, [], @eps)
        qkv = linear(h, n, layer.wqkv, [], threads)
        a = attention(qkv, n, d, @heads, layer.window, layer.cos, layer.sin, threads)
        Kernels.add!(x, linear(a, n, layer.wo, [], threads))
        h = Kernels.layer_norm(x, n, d, layer.mlp_norm, [], @eps)
        wi = linear(h, n, layer.wi, [], threads)
        g = @kernel == KERNEL_SPINEL ? Kernels.gelu_gate(wi, n, @intermediate) : Kernels.gelu_gate_c(wi, n, @intermediate)
        Kernels.add!(x, linear(g, n, layer.mlp_out, [], threads))
      end
      x = Kernels.layer_norm(x, n, d, @final_norm, [], @eps)

      tb = seq.qtype * d
      r = 0
      while r < n
        j = 0
        while j < d
          x[r * d + j] += @type_emb[tb + j]
          j += 1
        end
        r += 1
      end

      head_heads = d / 64
      head_heads = 1 if head_heads < 1
      # Rows the outputs read: CLS (pooled state) then one per option marker.
      keep = [0]
      seq.markers.each { |m| keep << m }
      rows = n
      @head.each_with_index do |layer, li|
        h = Kernels.layer_norm(x, rows, d, layer.norm1_w, layer.norm1_b, 1e-5)
        qkv = linear(h, rows, layer.in_w, layer.in_b, threads)
        a = attention(qkv, rows, d, head_heads, -1, [], [], threads)
        if li == @head.size - 1
          # Every row is still a key above; from here on only `keep` matters.
          x = select_rows(x, d, keep)
          a = select_rows(a, d, keep)
          rows = keep.size
        end
        Kernels.add!(x, linear(a, rows, layer.out_w, layer.out_b, threads))
        h = Kernels.layer_norm(x, rows, d, layer.norm2_w, layer.norm2_b, 1e-5)
        h = Kernels.relu!(linear(h, rows, layer.l1_w, layer.l1_b, threads))
        Kernels.add!(x, linear(h, rows, layer.l2_w, layer.l2_b, threads))
      end
      x = select_rows(x, d, keep) if @head.empty?

      k = seq.markers.size
      m = Array.new(k * d, 0.0)
      i = 0
      while i < k * d
        m[i] = x[d + i]
        i += 1
      end
      m = Kernels.layer_norm(m, k, d, @scorer_norm_w, @scorer_norm_b, 1e-5)
      m = Kernels.gelu!(linear(m, k, @scorer_1, @scorer_1_b, threads))
      logits = Kernels.linear(m, k, @scorer_3, @scorer_3_b, 1)
      pooled = x[0, d]
      action = @act_head.action(pooled, logits)
      ModelOutput.new(logits, action)
    end

    private

    def linear(x, n, w, bias, threads)
      if @kernel == KERNEL_SPINEL
        Kernels.linear(x, n, w, bias, threads)
      else
        Kernels.linear_c(x, n, w, bias, @kernel == KERNEL_ACCELERATE ? 1 : 0, threads)
      end
    end

    def attention(qkv, n, d, heads, window, cos, sin, threads)
      if @kernel == KERNEL_SPINEL
        Kernels.attention(qkv, n, d, heads, window, cos, sin, threads)
      else
        Kernels.attention_c(qkv, n, d, heads, window, cos, sin)
      end
    end

    def select_rows(x, d, rows)
      out = Array.new(rows.size * d, 0.0)
      rows.each_with_index do |r, i|
        j = 0
        while j < d
          out[i * d + j] = x[r * d + j]
          j += 1
        end
      end
      out
    end

    def rope_theta(cfg, kind)
      params = cfg["rope_parameters"]
      if params.is_a?(Hash) && params[kind].is_a?(Hash)
        rp = params[kind]
        type = rp["rope_type"]
        raise ArgumentError, "only default RoPE is supported" unless type.nil? || type.to_s == "default"
        return rp["rope_theta"].to_f if rp.key?("rope_theta")
      end
      if kind == "full_attention"
        cfg.key?("global_rope_theta") ? cfg["global_rope_theta"].to_f : 160000.0
      else
        cfg.key?("local_rope_theta") ? cfg["local_rope_theta"].to_f : 10000.0
      end
    end
  end
end
