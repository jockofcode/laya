module Laya
  # The numeric kernels. Activations are row-major Arrays of Floats (n rows of
  # d features); weights are float32 Matrix buffers. Every dot product is summed
  # in the same order however the work is split, so results do not depend on
  # the thread count.
  module Kernels
    SQRT1_2 = Math.sqrt(0.5)

    # y[n x out] = x[n x in] . W^T (+ bias). `bias` empty means none.
    def self.linear(x, n, w, bias, threads)
      od = w.rows
      if threads <= 1 || od < 256
        y = block(x, n, w, 0, od)
      else
        chunk = ((od / 4 + threads - 1) / threads) * 4
        workers = []
        o0 = 0
        while o0 < od
          o1 = o0 + chunk
          o1 = od if o1 > od
          workers << Thread.new(o0, o1) { |a, b| block(x, n, w, a, b) }
          o0 = o1
        end
        y = Array.new(n * od, 0.0)
        o0 = 0
        workers.each do |t|
          part = t.value
          cw = part.size / n
          r = 0
          while r < n
            src = r * cw
            dst = r * od + o0
            j = 0
            while j < cw
              y[dst + j] = part[src + j]
              j += 1
            end
            r += 1
          end
          o0 += cw
        end
      end
      add_bias!(y, n, od, bias)
    end

    # Outputs o_start...o_end of x . W^T, as an n x (o_end - o_start) block.
    # 4 outputs x 4 rows per pass keeps sixteen sums in registers and reads each
    # weight once per four rows. Each output is still one dot product summed in k
    # order, so the blocking never changes a result.
    def self.block(x, n, w, o_start, o_end)
      id = w.cols
      cw = o_end - o_start
      buf = w.data
      y = Array.new(n * cw, 0.0)
      stride = id * 4
      o = o_start
      while o + 3 < o_end
        w0 = o * stride
        w1 = w0 + stride
        w2 = w1 + stride
        w3 = w2 + stride
        yo = o - o_start
        r = 0
        while r + 3 < n
          xa = r * id
          xb = xa + id
          xc = xb + id
          xd = xc + id
          a0 = 0.0
          a1 = 0.0
          a2 = 0.0
          a3 = 0.0
          b0 = 0.0
          b1 = 0.0
          b2 = 0.0
          b3 = 0.0
          c0 = 0.0
          c1 = 0.0
          c2 = 0.0
          c3 = 0.0
          d0 = 0.0
          d1 = 0.0
          d2 = 0.0
          d3 = 0.0
          k = 0
          while k < id
            k4 = k * 4
            v0 = buf.get_value(:f32, w0 + k4)
            v1 = buf.get_value(:f32, w1 + k4)
            v2 = buf.get_value(:f32, w2 + k4)
            v3 = buf.get_value(:f32, w3 + k4)
            p = x[xa + k]
            a0 += p * v0
            a1 += p * v1
            a2 += p * v2
            a3 += p * v3
            p = x[xb + k]
            b0 += p * v0
            b1 += p * v1
            b2 += p * v2
            b3 += p * v3
            p = x[xc + k]
            c0 += p * v0
            c1 += p * v1
            c2 += p * v2
            c3 += p * v3
            p = x[xd + k]
            d0 += p * v0
            d1 += p * v1
            d2 += p * v2
            d3 += p * v3
            k += 1
          end
          ya = r * cw + yo
          y[ya] = a0
          y[ya + 1] = a1
          y[ya + 2] = a2
          y[ya + 3] = a3
          ya += cw
          y[ya] = b0
          y[ya + 1] = b1
          y[ya + 2] = b2
          y[ya + 3] = b3
          ya += cw
          y[ya] = c0
          y[ya + 1] = c1
          y[ya + 2] = c2
          y[ya + 3] = c3
          ya += cw
          y[ya] = d0
          y[ya + 1] = d1
          y[ya + 2] = d2
          y[ya + 3] = d3
          r += 4
        end
        while r < n
          xa = r * id
          a0 = 0.0
          a1 = 0.0
          a2 = 0.0
          a3 = 0.0
          k = 0
          while k < id
            xv = x[xa + k]
            k4 = k * 4
            a0 += xv * buf.get_value(:f32, w0 + k4)
            a1 += xv * buf.get_value(:f32, w1 + k4)
            a2 += xv * buf.get_value(:f32, w2 + k4)
            a3 += xv * buf.get_value(:f32, w3 + k4)
            k += 1
          end
          ya = r * cw + yo
          y[ya] = a0
          y[ya + 1] = a1
          y[ya + 2] = a2
          y[ya + 3] = a3
          r += 1
        end
        o += 4
      end
      while o < o_end
        w0 = o * stride
        r = 0
        while r < n
          xa = r * id
          s = 0.0
          k = 0
          while k < id
            s += x[xa + k] * buf.get_value(:f32, w0 + k * 4)
            k += 1
          end
          y[r * cw + o - o_start] = s
          r += 1
        end
        o += 1
      end
      y
    end
    
    # LayerNorm over the last dimension; `bias` empty means none.
    def self.layer_norm(x, n, d, weight, bias, eps)
      y = Array.new(n * d, 0.0)
      has_bias = !bias.empty?
      r = 0
      while r < n
        base = r * d
        mu = 0.0
        j = 0
        while j < d
          mu += x[base + j]
          j += 1
        end
        mu /= d
        var = 0.0
        j = 0
        while j < d
          t = x[base + j] - mu
          var += t * t
          j += 1
        end
        var /= d
        den = Math.sqrt(var + eps)
        j = 0
        while j < d
          v = (x[base + j] - mu) / den * weight[j]
          v += bias[j] if has_bias
          y[base + j] = v
          j += 1
        end
        r += 1
      end
      y
    end

    # Exact (erf) GELU.
    def self.gelu(v)
      0.5 * v * (1.0 + Math.erf(v * SQRT1_2))
    end

    def self.gelu!(x)
      i = 0
      n = x.size
      while i < n
        x[i] = gelu(x[i])
        i += 1
      end
      x
    end

    def self.relu!(x)
      i = 0
      n = x.size
      while i < n
        x[i] = 0.0 if x[i] < 0.0
        i += 1
      end
      x
    end

    def self.add!(x, y)
      i = 0
      n = x.size
      while i < n
        x[i] += y[i]
        i += 1
      end
      x
    end

    def self.softmax(v)
      m = v[0]
      v.each { |e| m = e if e > m }
      out = Array.new(v.size, 0.0)
      s = 0.0
      i = 0
      while i < v.size
        out[i] = Math.exp(v[i] - m)
        s += out[i]
        i += 1
      end
      i = 0
      while i < v.size
        out[i] /= s
        i += 1
      end
      out
    end

    # cos / sin tables for rotary embeddings: n positions x half pairs.
    def self.rope_tables(n, head_dim, theta)
      half = head_dim / 2
      cos = Array.new(n * half, 0.0)
      sin = Array.new(n * half, 0.0)
      inv = Array.new(half, 0.0)
      j = 0
      while j < half
        inv[j] = 1.0 / (theta**((2 * j).to_f / head_dim))
        j += 1
      end
      p = 0
      while p < n
        j = 0
        while j < half
          a = p.to_f * inv[j]
          cos[p * half + j] = Math.cos(a)
          sin[p * half + j] = Math.sin(a)
          j += 1
        end
        p += 1
      end
      [cos, sin]
    end

    # Rotate one head's q or k for position p in place, at qkv[base...base+head_dim].
    def self.rotate!(qkv, base, p, head_dim, cos, sin)
      half = head_dim / 2
      t = p * half
      j = 0
      while j < half
        a = qkv[base + j]
        b = qkv[base + half + j]
        c = cos[t + j]
        s = sin[t + j]
        qkv[base + j] = a * c - b * s
        qkv[base + half + j] = b * c + a * s
        j += 1
      end
    end

    # Multi-head self-attention over a packed n x 3d [q | k | v] projection.
    # `window` < 0 attends everywhere; otherwise only to |i - j| <= window.
    # `cos` empty means no rotary embedding. Heads are split across `threads`.
    # Returns n x d.
    def self.attention(qkv, n, d, heads, window, cos, sin, threads)
      hd = d / heads
      row = 3 * d
      if !cos.empty?
        p = 0
        while p < n
          h = 0
          while h < heads
            rotate!(qkv, p * row + h * hd, p, hd, cos, sin)
            rotate!(qkv, p * row + d + h * hd, p, hd, cos, sin)
            h += 1
          end
          p += 1
        end
      end
      return attend_heads(qkv, n, d, heads, window, 0, heads) if threads <= 1
      per = (heads + threads - 1) / threads
      workers = []
      ranges = []
      h0 = 0
      while h0 < heads
        h1 = h0 + per
        h1 = heads if h1 > heads
        workers << Thread.new(h0, h1) { |a, b| attend_heads(qkv, n, d, heads, window, a, b) }
        ranges << h0
        ranges << h1
        h0 = h1
      end
      out = Array.new(n * d, 0.0)
      workers.each_with_index do |t, i|
        part = t.value
        c0 = ranges[2 * i] * hd
        c1 = ranges[2 * i + 1] * hd
        r = 0
        while r < n
          c = c0
          while c < c1
            out[r * d + c] = part[r * d + c]
            c += 1
          end
          r += 1
        end
      end
      out
    end

    # Heads h_start...h_end of attention over an already rotated qkv; the
    # other heads (columns of the n x d result) stay zero.
    def self.attend_heads(qkv, n, d, heads, window, h_start, h_end)
      hd = d / heads
      row = 3 * d
      scale = 1.0 / Math.sqrt(hd.to_f)
      out = Array.new(n * d, 0.0)
      scores = Array.new(n, 0.0)
      h = h_start
      while h < h_end
        i = 0
        while i < n
          qb = i * row + h * hd
          lo = 0
          hi = n - 1
          if window >= 0
            lo = i - window
            lo = 0 if lo < 0
            hi = i + window
            hi = n - 1 if hi > n - 1
          end
          m = -Float::INFINITY
          j = lo
          while j <= hi
            kb = j * row + d + h * hd
            s = 0.0
            t = 0
            while t < hd
              s += qkv[qb + t] * qkv[kb + t]
              t += 1
            end
            s *= scale
            scores[j] = s
            m = s if s > m
            j += 1
          end
          sum = 0.0
          j = lo
          while j <= hi
            e = Math.exp(scores[j] - m)
            scores[j] = e
            sum += e
            j += 1
          end
          ob = i * d + h * hd
          j = lo
          while j <= hi
            pj = scores[j] / sum
            vb = j * row + 2 * d + h * hd
            t = 0
            while t < hd
              out[ob + t] += pj * qkv[vb + t]
              t += 1
            end
            j += 1
          end
          i += 1
        end
        h += 1
      end
      out
    end

    # The GeGLU gate of a ModernBERT MLP: gelu(first half) * second half of each row.
    def self.gelu_gate(wi, n, inter)
      g = Array.new(n * inter, 0.0)
      r = 0
      while r < n
        src = r * 2 * inter
        dst = r * inter
        j = 0
        while j < inter
          g[dst + j] = gelu(wi[src + j]) * wi[src + inter + j]
          j += 1
        end
        r += 1
      end
      g
    end

    # --- C kernels (laya/native/laya_kernels.c) ------------------------------
    # impl 0: portable C, 1: Apple Accelerate.

    def self.linear_c(x, n, w, bias, impl, threads)
      od = w.rows
      y = Array.new(n * od, 0.0)
      rc = LibLaya.laya_linear(impl, x, w.data, y, n, w.cols, od, threads)
      raise RuntimeError, "laya_linear failed (#{rc})" if rc != 0
      add_bias!(y, n, od, bias)
    end

    def self.attention_c(qkv, n, d, heads, window, cos, sin)
      out = Array.new(n * d, 0.0)
      LibLaya.laya_attention(qkv, n, d, heads, window, cos, sin, cos.empty? ? 0 : 1, out)
      out
    end

    def self.gelu_gate_c(wi, n, inter)
      g = Array.new(n * inter, 0.0)
      LibLaya.laya_gelu_gate(wi, n, inter, g)
      g
    end

    def self.add_bias!(y, n, od, bias)
      return y if bias.empty?
      r = 0
      while r < n
        base = r * od
        j = 0
        while j < od
          y[base + j] += bias[j]
          j += 1
        end
        r += 1
      end
      y
    end
  end
end
