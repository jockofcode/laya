module Laya
  # IEEE 754 half precision -> Float, as a 65536-entry table so a decode is
  # one array index.
  module Half
    def self.table
      t = Array.new(65536, 0.0)
      h = 0
      while h < 65536
        exp = (h >> 10) & 0x1f
        mant = h & 0x3ff
        v = if exp == 0
              Math.ldexp(mant.to_f, -24)
            elsif exp == 31
              mant == 0 ? Float::INFINITY : Float::NAN
            else
              Math.ldexp((mant + 1024).to_f, exp - 25)
            end
        t[h] = (h & 0x8000) != 0 ? -v : v
        h += 1
      end
      t
    end
  end

  class TensorInfo
    attr_reader :name, :dtype, :shape, :offset, :bytes

    def initialize(name, dtype, shape, offset, bytes)
      @name = name
      @dtype = dtype
      @shape = shape
      @offset = offset
      @bytes = bytes
    end

    def count
      n = 1
      @shape.each { |d| n *= d }
      n
    end
  end

  # A dense float32 matrix of `rows` x `cols`, row-major, in an IO::Buffer.
  # The layout of a torch Linear weight: one row per output feature.
  class Matrix
    attr_reader :rows, :cols, :data

    def initialize(rows, cols, data)
      @rows = rows
      @cols = cols
      @data = data
    end
  end

  # Read-only view of a .safetensors file. The file is memory-mapped, so a
  # tensor that is never decoded (the 256000 x 768 embedding table, of which a
  # prompt touches a few dozen rows) costs no memory beyond the page cache.
  class SafeTensors
    attr_reader :path

    def initialize(path)
      @path = path
      @file = File.open(path, "rb")
      size = File.size(path)
      @map = IO::Buffer.map(@file, size, 0, IO::Buffer::READONLY)
      header_len = @map.get_value(:u64, 0)
      header = JSON.parse(@map.get_string(8, header_len))
      base = 8 + header_len
      @tensors = {}
      header.each do |name, meta|
        next if name == "__metadata__"
        shape = []
        meta["shape"].each { |d| shape << d.to_i }
        offs = meta["data_offsets"]
        start = offs[0].to_i
        stop = offs[1].to_i
        @tensors[name] = TensorInfo.new(name, meta["dtype"].to_s, shape, base + start, stop - start)
      end
      @half = Half.table
    end

    def names
      @tensors.keys
    end

    def include?(name)
      @tensors.key?(name)
    end

    def info(name)
      t = @tensors[name]
      raise ArgumentError, "tensor #{name} not in #{@path}" if t.nil?
      t
    end

    # One element as a Float, whatever the stored dtype.
    def element(t, i)
      case t.dtype
      when "F16" then @half[@map.get_value(:u16, t.offset + i * 2)]
      when "F32" then @map.get_value(:f32, t.offset + i * 4)
      when "BF16" then bf16(@map.get_value(:u16, t.offset + i * 2))
      else raise ArgumentError, "unsupported dtype #{t.dtype} for #{t.name}"
      end
    end

    # The raw float16 bits of element i of an F16 tensor (what Core ML takes).
    def bits16(t, i)
      @map.get_value(:u16, t.offset + i * 2)
    end

    # A whole tensor as an Array of Floats (norm weights, biases).
    def vector(name)
      t = info(name)
      n = t.count
      out = Array.new(n, 0.0)
      i = 0
      while i < n
        out[i] = element(t, i)
        i += 1
      end
      out
    end

    # A 2-D tensor decoded once into float32, the layout the kernels read.
    def matrix(name)
      t = info(name)
      raise ArgumentError, "#{name} is not 2-D" unless t.shape.size == 2
      n = t.count
      buf = IO::Buffer.new(n * 4)
      if t.dtype == "F16"
        half = @half
        map = @map
        off = t.offset
        i = 0
        while i < n
          buf.set_value(:f32, i * 4, half[map.get_value(:u16, off + i * 2)])
          i += 1
        end
      else
        i = 0
        while i < n
          buf.set_value(:f32, i * 4, element(t, i))
          i += 1
        end
      end
      Matrix.new(t.shape[0], t.shape[1], buf)
    end

    # Row `row` of a 2-D tensor (an embedding lookup), straight from the map.
    def row(name, row)
      t = info(name)
      cols = t.shape[1]
      raise ArgumentError, "row #{row} outside #{name}" if row < 0 || row >= t.shape[0]
      out = Array.new(cols, 0.0)
      base = row * cols
      j = 0
      while j < cols
        out[j] = element(t, base + j)
        j += 1
      end
      out
    end

    private

    def bf16(bits)
      buf = IO::Buffer.new(4)
      buf.set_value(:u32, 0, bits << 16)
      buf.get_value(:f32, 0)
    end
  end
end
