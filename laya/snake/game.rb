# Port of laya_coreml/snake/game.py (adapted from laya-mlx, Apache-2.0):
# deterministic Snake rules and a separately identified cycle safety planner.
#
# Pure Ruby (no Laya, no FFI), so it also runs under CRuby.
module Laya
  module Snake
    DIRECTIONS = ["UP", "DOWN", "LEFT", "RIGHT"].freeze
    DX = [0, 0, -1, 1].freeze
    DY = [-1, 1, 0, 0].freeze

    # Visit each square once with adjacent steps, including the closing edge.
    # Returns [x, y] pairs.
    def self.hamiltonian_cycle(width, height)
      if [width, height].min < 4 || (width.odd? && height.odd?)
        raise ArgumentError, "Board dimensions must be >= 4, with at least one even dimension"
      end
      return hamiltonian_cycle(height, width).map { |c| [c[1], c[0]] } if height.odd?
      path = [[0, 0]]
      y = 0
      while y < height
        if y.even?
          x = 1
          while x < width
            path << [x, y]
            x += 1
          end
        else
          x = width - 1
          while x > 0
            path << [x, y]
            x -= 1
          end
        end
        y += 1
      end
      y = height - 1
      while y > 0
        path << [0, y]
        y -= 1
      end
      path
    end

    def self.direction_index(direction)
      i = DIRECTIONS.index(direction)
      raise ArgumentError, "Unknown direction: #{direction}" if i.nil?
      i
    end

    class MoveInfo
      attr_reader :direction, :legal, :safe, :advance, :reason, :eats

      def initialize(direction, legal, safe, advance, reason, eats)
        @direction = direction
        @legal = legal
        @safe = safe
        @advance = advance
        @reason = reason
        @eats = eats
      end
    end

    # A board state as the UI, recordings and benchmark see it. Cells are
    # packed as y * width + x; food is -1 when there is none.
    class GameSnapshot
      attr_reader :width, :height, :seed, :body, :food, :score, :ticks, :alive, :won, :death_reason

      def initialize(width, height, seed, body, food, score, ticks, alive, won, death_reason)
        @width = width
        @height = height
        @seed = seed
        @body = body
        @food = food
        @score = score
        @ticks = ticks
        @alive = alive
        @won = won
        @death_reason = death_reason
      end

      def length
        @body.size
      end

      def to_json
        cells = @body.map { |c| "[#{c % @width}, #{c / @width}]" }.join(", ")
        food = @food < 0 ? "null" : "[#{@food % @width}, #{@food / @width}]"
        reason = @death_reason.empty? ? "null" : JsonText.str(@death_reason)
        "{\"width\": #{@width}, \"height\": #{@height}, \"seed\": #{@seed}, \"body\": [#{cells}], " \
          "\"food\": #{food}, \"score\": #{@score}, \"length\": #{length}, \"ticks\": #{@ticks}, " \
          "\"alive\": #{@alive}, \"won\": #{@won}, \"death_reason\": #{reason}}"
      end

      # From a parsed recording (JSON.parse of to_json, or laya-coreml's own).
      def self.from_h(h)
        w = h["width"].to_i
        body = []
        h["body"].each { |c| body << c[1].to_i * w + c[0].to_i }
        f = h["food"]
        food = f.nil? ? -1 : f[1].to_i * w + f[0].to_i
        r = h["death_reason"]
        new(w, h["height"].to_i, h["seed"].to_i, body, food, h["score"].to_i, h["ticks"].to_i,
            h["alive"] == true, h["won"] == true, r.nil? ? "" : r.to_s)
      end
    end

    class SnakeGame
      attr_reader :width, :height, :seed, :capacity, :body, :food, :score, :ticks, :alive, :won, :death_reason

      def initialize(width = 24, height = 16, seed = 7, initial_length = 6)
        @width = width
        @height = height
        @seed = seed
        @cycle = Snake.hamiltonian_cycle(width, height).map { |c| c[1] * width + c[0] }
        @capacity = width * height
        @indices = Array.new(@capacity, 0)
        @cycle.each_with_index { |cell, i| @indices[cell] = i }
        unless initial_length >= 2 && initial_length < @capacity
          raise ArgumentError, "Initial length must be >= 2 and smaller than the board"
        end
        @initial_length = initial_length
        @rng = PyRandom.new(seed)
        start = @indices[(height / 2) * width + width / 2]
        @body = []
        i = 0
        while i < initial_length
          @body << @cycle[(start - i) % @capacity]
          i += 1
        end
        @score = 0
        @ticks = 0
        @alive = true
        @won = false
        @death_reason = ""
        @food = spawn_food
      end

      def head
        @body[0]
      end

      # The cell `direction` leads to as [x, y], possibly off the board.
      def target(direction)
        d = Snake.direction_index(direction)
        [head % @width + DX[d], head / @width + DY[d]]
      end

      def legal_reason(direction)
        t = target(direction)
        x = t[0]
        y = t[1]
        return "wall" unless x >= 0 && x < @width && y >= 0 && y < @height
        cell = y * @width + x
        return "reverse" if cell == @body[1]
        occupied = @body.include?(cell)
        # The tail moves on a non-growing step.
        occupied = false if occupied && cell == @body[-1] && cell != @food
        occupied ? "body" : "legal"
      end

      def moves
        return [] if !@alive || @won
        head_index = @indices[head]
        tail_distance = (@indices[@body[-1]] - head_index) % @capacity
        food_distance = (@indices[@food] - head_index) % @capacity
        out = []
        DIRECTIONS.each do |direction|
          reason = legal_reason(direction)
          legal = reason == "legal"
          t = target(direction)
          on_board = t[0] >= 0 && t[0] < @width && t[1] >= 0 && t[1] < @height
          cell = on_board ? t[1] * @width + t[0] : -1
          advance = ((on_board ? @indices[cell] : head_index) - head_index) % @capacity
          eats = cell == @food
          safe = legal
          if safe && (advance > tail_distance || (advance == tail_distance && eats))
            safe = false
            reason = "would cross the tail"
          end
          if safe && (advance == 0 || advance > food_distance)
            safe = false
            reason = "would skip the food on the safe route"
          end
          out << MoveInfo.new(direction, legal, safe, advance, reason, eats)
        end
        out
      end

      # Current empty-cell connectivity; the occupied tail is not treated as
      # empty. Returns [food reachable, cells visited].
      def food_reachability
        blocked = Array.new(@capacity, false)
        @body.each { |c| blocked[c] = true }
        blocked[head] = false
        visited = Array.new(@capacity, false)
        visited[head] = true
        count = 1
        queue = [head]
        qi = 0
        while qi < queue.size
          c = queue[qi]
          qi += 1
          x = c % @width
          y = c / @width
          d = 0
          while d < 4
            nx = x + DX[d]
            ny = y + DY[d]
            if nx >= 0 && nx < @width && ny >= 0 && ny < @height
              n = ny * @width + nx
              if !blocked[n] && !visited[n]
                visited[n] = true
                count += 1
                queue << n
              end
            end
            d += 1
          end
        end
        [@food >= 0 && visited[@food], count]
      end

      # Moves one step; true when the snake ate.
      def step(direction)
        raise RuntimeError, "Cannot step a finished game" if !@alive || @won
        Snake.direction_index(direction)
        @ticks += 1
        reason = legal_reason(direction)
        if reason != "legal"
          @alive = false
          @death_reason = reason
          return false
        end
        t = target(direction)
        cell = t[1] * @width + t[0]
        @body.unshift(cell)
        if cell == @food
          @score += 1
          if @body.size == @capacity
            @won = true
            @food = -1
          else
            @food = spawn_food
          end
          return true
        end
        @body.pop
        false
      end

      def cycle_order_valid
        idx = @body.reverse.map { |c| @indices[c] }
        total = 0
        i = 0
        while i + 1 < idx.size
          d = (idx[i + 1] - idx[i]) % @capacity
          return false if d <= 0
          total += d
          i += 1
        end
        total < @capacity
      end

      def snapshot
        GameSnapshot.new(@width, @height, @seed, @body.dup, @food, @score, @ticks, @alive, @won, @death_reason)
      end

      private

      def spawn_food
        occupied = Array.new(@capacity, false)
        @body.each { |c| occupied[c] = true }
        empty = []
        @cycle.each { |c| empty << c unless occupied[c] }
        empty.empty? ? -1 : empty[@rng.below(empty.size)]
      end
    end
  end
end
