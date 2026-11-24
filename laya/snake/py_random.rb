module Laya
  module Snake
    # Python's random.Random(int seed) and its randbelow (what choice uses),
    # so a seed lays out the same food as laya-coreml-snake does.
    class PyRandom
      N = 624
      M = 397
      MASK = 0xffffffff

      def initialize(seed)
        key = []
        s = seed.abs
        loop do
          key << (s & MASK)
          s >>= 32
          break if s == 0
        end
        init_by_array(key)
      end

      def genrand_uint32
        if @index >= N
          kk = 0
          while kk < N
            y = (@mt[kk] & 0x80000000) | (@mt[(kk + 1) % N] & 0x7fffffff)
            v = @mt[(kk + M) % N] ^ (y >> 1)
            v ^= 0x9908b0df if y.odd?
            @mt[kk] = v
            kk += 1
          end
          @index = 0
        end
        y = @mt[@index]
        @index += 1
        y ^= (y >> 11)
        y ^= (y << 7) & 0x9d2c5680
        y ^= (y << 15) & 0xefc60000
        y ^ (y >> 18)
      end

      # 0 <= r < n (n < 2**32), exactly as Python's _randbelow_with_getrandbits.
      def below(n)
        k = n.bit_length
        r = genrand_uint32 >> (32 - k)
        r = genrand_uint32 >> (32 - k) while r >= n
        r
      end

      private

      def init_genrand(s)
        @mt = Array.new(N, 0)
        @mt[0] = s & MASK
        i = 1
        while i < N
          @mt[i] = (1812433253 * (@mt[i - 1] ^ (@mt[i - 1] >> 30)) + i) & MASK
          i += 1
        end
        @index = N
      end

      def init_by_array(key)
        init_genrand(19650218)
        i = 1
        j = 0
        k = N > key.size ? N : key.size
        while k > 0
          @mt[i] = ((@mt[i] ^ ((@mt[i - 1] ^ (@mt[i - 1] >> 30)) * 1664525)) + key[j] + j) & MASK
          i += 1
          j += 1
          if i >= N
            @mt[0] = @mt[N - 1]
            i = 1
          end
          j = 0 if j >= key.size
          k -= 1
        end
        k = N - 1
        while k > 0
          @mt[i] = ((@mt[i] ^ ((@mt[i - 1] ^ (@mt[i - 1] >> 30)) * 1566083941)) - i) & MASK
          i += 1
          if i >= N
            @mt[0] = @mt[N - 1]
            i = 1
          end
          k -= 1
        end
        @mt[0] = 0x80000000
      end
    end
  end
end
