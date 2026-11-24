module Laya
  # JSON text exactly as Python's json.dumps writes it with its default
  # separators (", " and ": "). Laya feeds structured state and criteria to the
  # model as that text, so the bytes have to match for the tokens to match.
  module JsonText
    HEX = "0123456789abcdef"

    def self.dump(value, ascii = false)
      out = +""
      write(out, value, ascii)
      out
    end

    def self.write(out, value, ascii)
      case value
      when nil then out << "null"
      when true then out << "true"
      when false then out << "false"
      when String then out << str(value.to_s, ascii)
      when Integer then out << value.to_s
      when Float then out << float(value)
      when Array
        out << "["
        first = true
        value.each do |v|
          out << ", " unless first
          first = false
          write(out, v, ascii)
        end
        out << "]"
      when Hash
        out << "{"
        first = true
        value.each do |k, v|
          out << ", " unless first
          first = false
          out << str(k.to_s, ascii)
          out << ": "
          write(out, v, ascii)
        end
        out << "}"
      else
        out << str(value.to_s, ascii)
      end
    end

    # Python's float repr: shortest round-trip digits, like Ruby's, but
    # "1e+16" where Ruby writes "1.0e+16".
    def self.float(f)
      return "NaN" if f.nan?
      return(f > 0 ? "Infinity" : "-Infinity") if f.infinite?
      s = f.to_s
      s = s.sub(".0e", "e") if s.include?("e")
      s
    end

    def self.str(s, ascii = false)
      out = +"\""
      s.to_s.each_char do |c|
        o = c.ord
        if c == "\""
          out << "\\\""
        elsif c == "\\"
          out << "\\\\"
        elsif c == "\n"
          out << "\\n"
        elsif c == "\r"
          out << "\\r"
        elsif c == "\t"
          out << "\\t"
        elsif o == 8
          out << "\\b"
        elsif o == 12
          out << "\\f"
        elsif o < 0x20 || (ascii && o > 0x7e)
          if o > 0xffff
            v = o - 0x10000
            out << u4(0xd800 + (v >> 10))
            out << u4(0xdc00 + (v & 0x3ff))
          else
            out << u4(o)
          end
        else
          out << c
        end
      end
      out << "\""
      out
    end

    def self.u4(o)
      "\\u" + HEX[(o >> 12) & 15] + HEX[(o >> 8) & 15] + HEX[(o >> 4) & 15] + HEX[o & 15]
    end
  end
end
