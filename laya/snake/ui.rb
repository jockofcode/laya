# Port of laya_coreml/snake/ui.py: a fixed-cell terminal composition shared by
# the live display and recorded replays. Rich is replaced by plain 24-bit ANSI.
module Laya
  module Snake
    BG = "#090f13"
    FG = "#e3f3ef"
    MUTED = "#68868c"
    DIM = "#20353c"
    GREEN = "#62f5b5"
    AMBER = "#ffce73"
    RED = "#ff7c8c"
    CYAN = "#8ad8e9"

    DIGITS = [
      ["█▀█", "█ █", "▀▀▀"],
      ["▄█ ", " █ ", "▀▀▀"],
      ["▀▀█", "█▀▀", "▀▀▀"],
      ["▀▀█", "▀▀█", "▀▀▀"],
      ["█ █", "▀▀█", "  ▀"],
      ["█▀▀", "▀▀█", "▀▀▀"],
      ["█▀▀", "█▀█", "▀▀▀"],
      ["▀▀█", "  █", "  ▀"],
      ["█▀█", "█▀█", "▀▀▀"],
      ["█▀█", "▀▀█", "▀▀▀"]
    ].freeze

    class Canvas
      attr_reader :width, :height, :chars, :styles

      def initialize(width, height)
        @width = width
        @height = height
        @chars = Array.new(height) { Array.new(width, " ") }
        @styles = Array.new(height) { Array.new(width, FG) }
      end

      def put(row, column, text, color = FG)
        return unless row >= 0 && row < @height
        offset = 0
        text.to_s.each_char do |character|
          x = column + offset
          if x >= 0 && x < @width
            @chars[row][x] = character
            @styles[row][x] = color
          end
          offset += 1
        end
      end

      def bar(row, column, value, length = 20, color = GREEN)
        v = value < 0.0 ? 0.0 : (value > 1.0 ? 1.0 : value)
        count = Snake.round_even(v * length)
        put(row, column, "━" * length, DIM)
        put(row, column, "━" * count, color)
      end

      def number(row, column, value, color = GREEN)
        digits = format("%03d", value)
        index = 0
        digits.each_char do |digit|
          glyphs = DIGITS[digit.ord - 48]
          line = 0
          while line < 3
            put(row + line, column + index * 4, glyphs[line], color)
            line += 1
          end
          index += 1
        end
      end

      # 24-bit ANSI, one escape per run of equal colour, rows joined by CRLF.
      def ansi
        bg = Snake.rgb(BG)
        out = +""
        row = 0
        while row < @height
          out << "\e[48;2;#{bg}m"
          chars = @chars[row]
          styles = @styles[row]
          begin_at = 0
          finish = 1
          while finish <= @width
            if finish == @width || styles[finish] != styles[begin_at]
              out << "\e[38;2;#{Snake.rgb(styles[begin_at])}m"
              out << chars[begin_at, finish - begin_at].join
              begin_at = finish
            end
            finish += 1
          end
          out << "\e[0m"
          out << "\r\n" if row + 1 != @height
          row += 1
        end
        out
      end

      def plain
        @chars.map { |r| r.join.rstrip }.join("\n")
      end
    end

    # Python's round(): halves go to the even neighbour.
    def self.round_even(x)
      f = x.floor
      d = x - f
      return f + 1 if d > 0.5
      return f if d < 0.5
      f.even? ? f : f + 1
    end

    # "#rrggbb" -> "r;g;b"
    def self.rgb(hex)
      "#{hex[1, 2].to_i(16)};#{hex[3, 2].to_i(16)};#{hex[5, 2].to_i(16)}"
    end

    def self.layout_size(width, height)
      [[104, width * 2 + 50].max, [35, height + 19].max]
    end

    # Probabilities describe the displayed board, before its announced next step.
    def self.compose(game, decision, stats)
      size = layout_size(game.width, game.height)
      width = size[0]
      height = size[1]
      c = Canvas.new(width, height)
      left = 3
      right = [58, game.width * 2 + 10].max
      top = 6
      side = width - right - 4
      bottom = top + game.height + 1
      state = if stats.paused then "PAUSED"
              elsif game.won then "BOARD CLEAR"
              elsif !game.alive then "GAME OVER"
              else "LIVE"
              end
      state = "RECORDED RUN · 1×" if stats.replay && state == "LIVE"
      c.put(1, left, "LAYA  /  LOCAL INTELLIGENCE", MUTED)
      c.put(1, width - state.length - 3, state, game.alive ? GREEN : RED)
      c.put(2, left, "─" * (width - 6), DIM)
      c.put(4, left, "S N A K E", FG)
      c.put(4, left + 31, format("ROUND %02d", stats.round), MUTED)
      c.put(top, left, "┌" + "─" * (game.width * 2) + "┐", DIM)
      c.put(bottom, left, "└" + "─" * (game.width * 2) + "┘", DIM)
      y = 0
      while y < game.height
        c.put(top + 1 + y, left, "│", DIM)
        c.put(top + 1 + y, left + game.width * 2 + 1, "│", DIM)
        c.put(top + 1 + y, left + 1, "· " * game.width, "#13272e")
        y += 1
      end
      body = game.body
      denom = body.size > 1 ? body.size : 1
      index = body.size - 1
      while index >= 0
        cell = body[index]
        fraction = 1.0 - index.to_f / denom
        color = if index == 0
                  "#dcfff0"
                else
                  format("#%02x%02x%02x", (18 + 64 * fraction).to_i, (73 + 150 * fraction).to_i,
                         (57 + 102 * fraction).to_i)
                end
        c.put(top + cell / game.width + 1, left + 1 + 2 * (cell % game.width), "██", color)
        index -= 1
      end
      if game.food >= 0
        c.put(top + game.food / game.width + 1, left + 1 + 2 * (game.food % game.width), "● ", AMBER)
      end
      c.put(bottom + 2, left, "SCORE", MUTED)
      c.number(bottom + 3, left, game.score, GREEN)
      c.put(bottom + 2, left + 18, "LENGTH", MUTED)
      c.number(bottom + 3, left + 18, game.length, FG)
      c.put(bottom + 2, left + 36, "BEST", MUTED)
      c.number(bottom + 3, left + 36, stats.best, MUTED)
      filled = game.length.to_f / (game.width * game.height)
      c.bar(bottom + 7, left, filled, 41)
      c.put(bottom + 7, left + 43, format("%4.1f%%", 100.0 * filled), MUTED)

      c.put(4, right, "Laya Spinel", GREEN)
      c.put(5, right, "#{stats.hardware} · Local", MUTED)
      c.put(7, right, "NEXT MOVE", FG)
      c.put(7, right + 15, "MODEL PROBABILITIES", MUTED)
      DIRECTIONS.each_with_index do |direction, i|
        row = 9 + i
        probability = decision.probability(direction)
        selected = direction == decision.proposed
        color = selected ? GREEN : MUTED
        c.put(row, right, format("%s %-5s", selected ? "›" : " ", direction), color)
        count = Snake.round_even(probability * 18)
        c.put(row, right + 9, "░" * 18, DIM)
        c.put(row, right + 9, "█" * count, color)
        c.put(row, right + 29, format("%.2f", probability), color)
      end
      c.put(14, right, "EXECUTING", MUTED)
      c.put(14, right + 12, decision.present ? decision.executed : "—", GREEN)
      c.put(14, right + 20, "SHIELD", AMBER) if decision.intervened
      c.put(16, right, "DEAD-END RISK", MUTED)
      risk = decision.dead_end_risk
      c.bar(17, right, risk, [24, side - 9].min, risk < 0.5 ? AMBER : RED)
      c.put(17, right + 29, format("%.2f", risk), risk < 0.5 ? AMBER : RED)
      c.put(19, right, "FOOD REACHABLE", MUTED)
      c.bar(20, right, decision.food_reachable, [24, side - 9].min, CYAN)
      c.put(20, right + 29, format("%.2f", decision.food_reachable), CYAN)
      c.put(22, right, "INFERENCE", MUTED)
      c.put(22, right + 18, format("%5.1f ms", decision.inference_ms), FG)
      c.put(23, right, "DECISIONS", MUTED)
      c.put(23, right + 18, format("%5.1f /s", stats.steps_per_second), FG)
      c.put(24, right, "OUTPUT TOKENS", MUTED)
      c.put(24, right + 18, decision.output_tokens.to_s, FG)
      c.put(25, right, "NETWORK", MUTED)
      c.put(25, right + 18, "OFFLINE", GREEN)
      c.put(26, right, "ENGINE", MUTED)
      c.put(26, right + 18, stats.engine, MUTED)
      c.put(28, right, stats.guarded ? "Laya + cycle safety" : "Laya · shield OFF", MUTED)
      c.put(29, right, format("Shield interventions  %04d", stats.interventions), AMBER)
      c.put(height - 3, left, "─" * (width - 6), DIM)
      c.put(height - 2, left, "SPACE pause   ↑/↓ speed   R reset   Q quit", MUTED)
      elapsed = stats.elapsed.to_i
      clock = format("%02d:%02d", elapsed / 60, elapsed % 60)
      c.put(height - 2, right, "ESTIMATES BY LAYA            #{clock}", MUTED)
      c
    end

    # Raw terminal: alternate screen, hidden cursor, unbuffered keys.
    class Terminal
      def initialize(alt_screen = true)
        @alt = alt_screen
        @saved = ""
        @active = false
      end

      def self.tty?
        $stdout.tty? && $stdin.tty?
      end

      # [columns, rows]
      def self.size
        s = `stty size < /dev/tty 2>/dev/null`.strip.split(" ")
        s.size == 2 ? [s[1].to_i, s[0].to_i] : [80, 24]
      end

      def open
        @saved = `stty -g < /dev/tty 2>/dev/null`.strip
        system("stty -icanon -echo min 0 time 0 < /dev/tty 2>/dev/null")
        $stdout.write(@alt ? "\e[?1049h\e[?25l" : "\e[?25l")
        $stdout.flush
        @active = true
      end

      def draw(text)
        $stdout.write("\e[H#{text}\e[0J")
        $stdout.flush
      end

      # Whatever was typed since the last call ("" if nothing).
      def read
        return "" if IO.select([$stdin], nil, nil, 0).nil?
        $stdin.readpartial(128).to_s
      rescue EOFError
        ""
      end

      def close
        return unless @active
        @active = false
        $stdout.write(@alt ? "\e[0m\e[?25h\e[?1049l" : "\e[0m\e[?25h\r\n")
        $stdout.flush
        system("stty #{@saved} < /dev/tty 2>/dev/null") unless @saved.empty?
      end
    end
  end
end
