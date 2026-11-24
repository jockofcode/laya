# laya-coreml-snake in Spinel: Laya plays Snake, live in the terminal.
#
#   laya_snake MODEL_DIR [options]              live demo (needs a TTY, or --headless)
#   laya_snake benchmark MODEL_DIR [options]    survival + latency report (JSON)
#   laya_snake replay RECORDING.jsonl [options] play a recording back at 1x
#
# The model directory is the same one bin/laya uses (models/laya-multilingual);
# LAYA_BACKEND / LAYA_THREADS / LAYA_COREML_UNITS choose how it runs. With
# coreml (~9 ms a question, three questions a move) it keeps up with 12 fps;
# the CPU backends play the same game, just slower.
require "laya"
require "laya/snake"

module SnakeCLI
  S = Laya::Snake

  PLAY_HELP = <<~TEXT
    usage: laya_snake MODEL_DIR [options]
      --prompt compact|detailed   question wording (default compact)
      --backend NAME              auto, coreml, accelerate, native, spinel
      --width N --height N        board size (default 24x16)
      --seed N                    first round's seed (default 7)
      --initial-length N          (default 6)
      --fps N                     decisions per second (default 12)
      --max-speed                 one move per finished inference, unpaced
      --duration SECONDS          stop after this long, excluding warmup
      --steps N                   stop after N game steps
      --unassisted                execute raw Laya top-1 (safety shield off)
      --record FILE.jsonl         write every real decision and board
      --headless                  no display (no TTY needed)
      --no-alt-screen             keep the final frame in scrollback
    Keys: SPACE pause, Up/Down or +/- speed, R reset, Q quit.
    Also: laya_snake benchmark --help | laya_snake replay --help
  TEXT

  def self.fail_usage(message, help)
    warn message
    warn help
    exit 2
  end

  # A tiny argparse: "--name value" and "--flag" options after positionals.
  def self.parse(argv, flags, valued, help)
    positional = []
    opts = {}
    i = 0
    while i < argv.size
      a = argv[i]
      if a == "-h" || a == "--help"
        puts help
        exit 0
      elsif flags.include?(a)
        opts[a] = "1"
      elsif valued.include?(a)
        fail_usage("#{a} needs a value", help) if i + 1 >= argv.size
        opts[a] = argv[i + 1]
        i += 1
      elsif a.start_with?("--") && a.include?("=") && valued.include?(a.split("=")[0])
        opts[a.split("=")[0]] = a[a.index("=") + 1, a.length]
      elsif a.start_with?("-")
        fail_usage("unknown option #{a}", help)
      else
        positional << a
      end
      i += 1
    end
    [positional, opts]
  end

  def self.int(opts, key, default)
    opts.key?(key) ? opts[key].to_i : default
  end

  def self.float(opts, key, default)
    opts.key?(key) ? opts[key].to_f : default
  end

  def self.load_policy(dir, backend, guarded, prompt)
    warn "Loading Laya from #{dir}; no network requests..."
    agent = Laya.load(dir, 0, backend)
    warn "backend: #{agent.backend}#{agent.fallback.empty? ? "" : " (long prompts: #{agent.fallback})"}"
    S::LayaPolicy.new(agent, dir, guarded, prompt)
  end

  def self.settings_json(opts)
    parts = opts.keys.sort.map { |k| "#{Laya::JsonText.str(k.sub("--", "").tr("-", "_"))}: #{Laya::JsonText.str(opts[k])}" }
    "{#{parts.join(", ")}}"
  end

  def self.play(argv)
    flags = ["--max-speed", "--unassisted", "--headless", "--no-alt-screen"]
    valued = ["--prompt", "--backend", "--width", "--height", "--seed", "--initial-length", "--fps",
              "--duration", "--steps", "--record"]
    pos, opts = parse(argv, flags, valued, PLAY_HELP)
    fail_usage("MODEL_DIR is required", PLAY_HELP) if pos.size != 1
    width = int(opts, "--width", 24)
    height = int(opts, "--height", 16)
    seed = int(opts, "--seed", 7)
    initial = int(opts, "--initial-length", 6)
    fps = float(opts, "--fps", 12.0)
    duration = float(opts, "--duration", 0.0)
    steps_limit = int(opts, "--steps", 0)
    fail_usage("--fps must be positive", PLAY_HELP) unless fps > 0.0 && fps.finite?
    fail_usage("--steps must be positive", PLAY_HELP) if opts.key?("--steps") && steps_limit < 1
    fail_usage("--duration must be positive", PLAY_HELP) if opts.key?("--duration") && !(duration > 0.0)
    headless = opts.key?("--headless")
    unassisted = opts.key?("--unassisted")
    max_speed = opts.key?("--max-speed")
    begin
      game = S::SnakeGame.new(width, height, seed, initial)
    rescue ArgumentError => e
      fail_usage(e.message, PLAY_HELP)
    end
    if !headless && !S::Terminal.tty?
      fail_usage("Interactive display needs a TTY. Use --headless for a non-interactive run.", PLAY_HELP)
    end
    policy = load_policy(pos[0], opts["--backend"] || "", !unassisted, opts["--prompt"] || "compact")

    warm = S::SnakeGame.new(width, height, seed + 10000, initial)
    6.times do
      break unless warm.alive
      warm.step(policy.decide(warm).executed)
    end

    record = opts.key?("--record") ? S::Recorder.new(opts["--record"], policy.metadata_json, settings_json(opts)) : nil
    stats = S::Stats.new(policy.hardware, policy.engine, policy.guarded)
    calls = 0
    total_steps = 0
    deaths = 0
    timestamps = []
    inference = []
    shown_board = game.snapshot
    shown_decision = S::Decision.none
    term = headless ? nil : S::Terminal.new(!opts.key?("--no-alt-screen"))
    started = S.now
    begin
      term&.open
      loop do
        now = S.now
        break if duration > 0.0 && now - started >= duration
        break if steps_limit > 0 && total_steps >= steps_limit
        pressed = term.nil? ? "" : term.read.downcase
        break if pressed.include?("q") || pressed.include?("\x03")
        stats.paused = !stats.paused if pressed.include?(" ")
        fps = [240.0, fps + 2].min if pressed.include?("\e[a") || pressed.include?("+")
        fps = [1.0, fps - 2].max if pressed.include?("\e[b") || pressed.include?("-")
        if pressed.include?("r")
          stats.round += 1
          game = S::SnakeGame.new(width, height, seed + stats.round - 1, initial)
          shown_board = game.snapshot
          shown_decision = S::Decision.none
        end
        if stats.paused
          stats.elapsed = now - started
          term&.draw(S.compose(shown_board, shown_decision, stats).ansi)
          sleep 0.03
          next
        end
        unless term.nil?
          need = S.layout_size(game.width, game.height)
          have = S::Terminal.size
          if have[0] < need[0] || have[1] < need[1]
            term.draw("Resize terminal to at least #{need[0]} columns × #{need[1]} rows.\r\nThe game is waiting. Q quits.")
            sleep 0.1
            next
          end
        end
        decision = policy.decide(game)
        calls += 1
        inference << decision.inference_ms
        stats.interventions += 1 if decision.intervened
        shown = S.now
        timestamps << shown
        timestamps.shift if timestamps.size > 60
        stats.elapsed = shown - started
        stats.steps_per_second = timestamps.size > 1 ? (timestamps.size - 1) / (timestamps[-1] - timestamps[0]) : 0.0
        stats.best = game.score if game.score > stats.best
        board = game.snapshot
        shown_board = board
        shown_decision = decision
        term&.draw(S.compose(board, decision, stats).ansi)
        record&.frame(shown - started, board, decision, stats)
        unless max_speed
          remaining = 1.0 / fps - (S.now - now)
          sleep remaining if remaining > 0
        end
        game.step(decision.executed)
        total_steps += 1
        stats.best = game.score if game.score > stats.best
        if !game.alive || game.won
          deaths += 1 unless game.alive
          record&.round_end(S.now - started, game.snapshot)
          break if unassisted
          unless term.nil?
            term.draw(S.compose(game.snapshot, S::Decision.none, stats).ansi)
            sleep 1
          end
          stats.round += 1
          game = S::SnakeGame.new(width, height, seed + stats.round - 1, initial)
        end
      end
    rescue Interrupt
      nil
    ensure
      term&.close
    end
    elapsed = S.now - started
    mean = nil
    unless inference.empty?
      total = 0.0
      inference.each { |v| total += v }
      mean = total / inference.size
    end
    summary = "{\n  \"steps\": #{total_steps},\n  \"inference_calls\": #{calls},\n  " \
              "\"seconds\": #{Laya::JsonText.float(elapsed)},\n  " \
              "\"steps_per_second\": #{Laya::JsonText.float(elapsed > 0 ? total_steps / elapsed : 0.0)},\n  " \
              "\"score\": #{game.score},\n  \"length\": #{game.body.size},\n  \"best_score\": #{stats.best},\n  " \
              "\"interventions\": #{stats.interventions},\n  \"deaths\": #{deaths},\n  " \
              "\"guarded\": #{policy.guarded},\n  \"network\": \"offline\",\n  " \
              "\"engine\": #{Laya::JsonText.str(policy.engine)},\n  " \
              "\"mean_inference_ms\": #{mean.nil? ? "null" : Laya::JsonText.float(mean)}\n}"
    record&.finish(summary.gsub("\n", "").gsub("  ", " ").gsub("{ ", "{"), game.snapshot)
    puts summary
    0
  end

  BENCH_HELP = <<~TEXT
    usage: laya_snake benchmark MODEL_DIR [options]
      --prompt compact|detailed   (default compact)
      --backend NAME              auto, coreml, accelerate, native, spinel
      --width N --height N        (default 24x16)
      --rates LIST                paced rates to sweep (default 10,20,30,40,50,60)
      --sweep-steps N             steps per paced/uncapped episode (default 120)
      --soak-steps N              steps per soak episode (default 600)
      --seeds LIST                soak seeds (default 101,102,103,104)
      --raw-steps N               steps per unshielded top-1 episode (default 200)
      --quick                     40-step episodes, rates 5,10, two seeds
      --output FILE               report (default benchmarks/results/snake.json)
    Stable = no deaths, finite outputs, cycle order kept, food progress, and at
    most 1% of ticks over the frame budget. Rendering is included (to memory).
  TEXT

  class EpisodeResult
    attr_reader :json, :passes, :fps

    def initialize(json, passes, fps)
      @json = json
      @passes = passes
      @fps = fps
    end
  end

  def self.run_episode(policy, seed, steps, width, height, fps)
    game = S::SnakeGame.new(width, height, seed)
    stats = S::Stats.new(policy.hardware, policy.engine, policy.guarded)
    stats.steps_per_second = fps
    trace = []
    inference = []
    active = []
    misses = 0
    started = S.now
    last_food = 0
    max_food_gap = 0
    interventions = 0
    rendered = 0
    steps.times do
      tick_start = S.now
      decision = policy.decide(game)
      interventions += 1 if decision.intervened
      stats.interventions = interventions
      stats.elapsed = tick_start - started
      rendered += S.compose(game.snapshot, decision, stats).ansi.bytesize
      ate = game.step(decision.executed)
      active_ms = (S.now - tick_start) * 1000.0
      if ate
        max_food_gap = game.ticks - last_food if game.ticks - last_food > max_food_gap
        last_food = game.ticks
      end
      if policy.guarded && game.alive && !game.cycle_order_valid
        raise RuntimeError, "Guarded game broke its cycle-order invariant"
      end
      if policy.guarded && game.ticks - last_food > game.capacity
        raise RuntimeError, "Guarded game stopped making food progress"
      end
      miss = fps > 0 && active_ms > 1000.0 / fps
      misses += 1 if miss
      inference << decision.inference_ms
      active << active_ms
      trace << "{\"tick\": #{game.ticks}, \"head_after\": [#{game.head % width}, #{game.head / width}], " \
               "\"score\": #{game.score}, \"length\": #{game.body.size}, " \
               "\"proposed\": #{Laya::JsonText.str(decision.proposed)}, \"executed\": #{Laya::JsonText.str(decision.executed)}, " \
               "\"intervened\": #{decision.intervened}, \"dead_end_risk\": #{Laya::JsonText.float(decision.dead_end_risk)}, " \
               "\"food_reachable\": #{Laya::JsonText.float(decision.food_reachable)}, " \
               "\"inference_ms\": #{Laya::JsonText.float(decision.inference_ms)}, " \
               "\"active_tick_ms\": #{Laya::JsonText.float(active_ms)}, \"deadline_miss\": #{miss}, " \
               "\"input_tokens\": #{decision.input_tokens}}"
      if fps > 0
        remaining = 1.0 / fps - (S.now - tick_start)
        sleep remaining if remaining > 0
      end
      break if !game.alive || game.won
    end
    elapsed = S.now - started
    n = trace.size
    miss_fraction = misses.to_f / n
    passes = game.alive && miss_fraction <= 0.01
    sorted = active.sort
    p99 = S.percentile(sorted, 99)
    puts format("%s seed=%d target=%s steps=%d score=%d alive=%s actual=%.1f/s p99=%.1fms miss=%.2f%%",
                policy.guarded ? "shield" : "top-1", seed, fps > 0 ? Laya::JsonText.float(fps) : "uncapped",
                n, game.score, game.alive, n / elapsed, p99, 100.0 * miss_fraction)
    $stdout.flush
    json = "{\"seed\": #{seed}, \"target_fps\": #{fps > 0 ? Laya::JsonText.float(fps) : "null"}, " \
           "\"requested_steps\": #{steps}, \"steps\": #{n}, \"seconds\": #{Laya::JsonText.float(elapsed)}, " \
           "\"achieved_steps_per_second\": #{Laya::JsonText.float(n / elapsed)}, \"score\": #{game.score}, " \
           "\"length\": #{game.body.size}, \"alive\": #{game.alive}, \"won\": #{game.won}, " \
           "\"death_reason\": #{game.death_reason.empty? ? "null" : Laya::JsonText.str(game.death_reason)}, " \
           "\"interventions\": #{interventions}, \"max_completed_food_gap\": #{max_food_gap}, " \
           "\"inference\": #{S.percentiles_json(inference)}, \"active_tick\": #{S.percentiles_json(active)}, " \
           "\"deadline_misses\": #{misses}, \"miss_fraction\": #{Laya::JsonText.float(miss_fraction)}, " \
           "\"passes\": #{passes}, \"rendered_bytes\": #{rendered}, \"trace\": [#{trace.join(", ")}]}"
    EpisodeResult.new(json, passes, fps)
  end

  def self.benchmark(argv)
    valued = ["--prompt", "--backend", "--width", "--height", "--rates", "--sweep-steps", "--soak-steps",
              "--seeds", "--raw-steps", "--output"]
    pos, opts = parse(argv, ["--quick"], valued, BENCH_HELP)
    fail_usage("MODEL_DIR is required", BENCH_HELP) if pos.size != 1
    quick = opts.key?("--quick")
    width = int(opts, "--width", 24)
    height = int(opts, "--height", 16)
    rates = (opts["--rates"] || (quick ? "5,10" : "10,20,30,40,50,60")).split(",").map { |r| r.to_f }.uniq.sort
    seeds = (opts["--seeds"] || (quick ? "101,102" : "101,102,103,104")).split(",").map { |s| s.to_i }
    sweep_steps = int(opts, "--sweep-steps", quick ? 40 : 120)
    soak_steps = int(opts, "--soak-steps", quick ? 40 : 600)
    raw_steps = int(opts, "--raw-steps", quick ? 40 : 200)
    output = opts["--output"] || "benchmarks/results/snake.json"
    fail_usage("Step counts must be positive", BENCH_HELP) if [sweep_steps, soak_steps, raw_steps].min < 1
    fail_usage("Rates must be positive and finite", BENCH_HELP) if rates.any? { |r| !(r > 0.0 && r.finite?) }
    policy = load_policy(pos[0], opts["--backend"] || "", true, opts["--prompt"] || "compact")
    warm = S::SnakeGame.new(width, height, 9001)
    20.times { warm.step(policy.decide(warm).executed) }

    policy.guarded = false
    raw = seeds.first(3).map { |seed| run_episode(policy, seed, raw_steps, width, height, 0.0).json }
    policy.guarded = true
    uncapped = run_episode(policy, 7, sweep_steps, width, height, 0.0).json
    sweep = rates.map { |rate| run_episode(policy, 7, sweep_steps, width, height, rate) }
    soak = seeds.map { |seed| run_episode(policy, seed, soak_steps, width, height, 0.0).json }
    attempts = []
    fastest = "null"
    candidates = sweep.select { |r| r.passes }.map { |r| r.fps }
    candidates.reverse.each do |rate|
      episodes = []
      ok = true
      seeds.each do |seed|
        e = run_episode(policy, seed, soak_steps, width, height, rate)
        episodes << e.json
        unless e.passes
          ok = false
          break
        end
      end
      attempts << "{\"fps\": #{Laya::JsonText.float(rate)}, \"episodes\": [#{episodes.join(", ")}], \"passes\": #{ok}}"
      if ok
        fastest = Laya::JsonText.float(rate)
        break
      end
    end
    settings = "{\"model\": #{Laya::JsonText.str(pos[0])}, \"prompt\": #{Laya::JsonText.str(policy.prompt)}, " \
               "\"width\": #{width}, \"height\": #{height}, \"rates\": [#{rates.map { |r| Laya::JsonText.float(r) }.join(", ")}], " \
               "\"sweep_steps\": #{sweep_steps}, \"soak_steps\": #{soak_steps}, \"seeds\": [#{seeds.join(", ")}], " \
               "\"raw_steps\": #{raw_steps}}"
    report = "{\"created_utc\": #{Laya::JsonText.str(Time.now.utc.strftime("%Y-%m-%dT%H:%M:%S.%6N+00:00"))}, " \
             "\"model\": #{policy.metadata_json}, \"settings\": #{settings}, " \
             "\"method\": {\"stable\": \"Zero deaths, finite outputs, maintained cycle order and food progress; <=1% ticks exceed the computation budget at each paced test rate.\", " \
             "\"timing\": \"Synchronized real model predict, planner, ANSI composition, and game step. Paced rates also include real sleeps.\", " \
             "\"excluded\": \"Model loading, warmup, and the terminal emulator's own drawing.\"}, " \
             "\"raw_top1\": [#{raw.join(", ")}], \"uncapped\": #{uncapped}, " \
             "\"sweep\": [#{sweep.map { |e| e.json }.join(", ")}], \"uncapped_soak\": [#{soak.join(", ")}], " \
             "\"soak_attempts\": [#{attempts.join(", ")}], \"fastest_tested_stable_fps\": #{fastest}}"
    dir = File.dirname(output)
    system("mkdir", "-p", dir) unless File.directory?(dir)
    File.write("#{output}.tmp", JSON.pretty_generate(JSON.parse(report)) + "\n")
    File.rename("#{output}.tmp", output)
    puts "{\n  \"report\": #{Laya::JsonText.str(output)},\n  \"fastest_tested_stable_fps\": #{fastest}\n}"
    fastest == "null" ? 1 : 0
  end

  REPLAY_HELP = <<~TEXT
    usage: laya_snake replay RECORDING.jsonl [options]
      --start SECONDS     recording time to start from (default 0)
      --seconds SECONDS   how long to play (default: to the end)
      --frame SECONDS     print the single frame at that time as plain text and exit
    Plays back at the original wall-clock speed. Works on laya-coreml's
    recordings as well as this port's.
  TEXT

  def self.frame_at(frames, t)
    index = 0
    frames.each_with_index { |f, i| index = i if f.at <= t }
    frames[index]
  end

  def self.replay(argv)
    pos, opts = parse(argv, [], ["--start", "--seconds", "--frame"], REPLAY_HELP)
    fail_usage("RECORDING is required", REPLAY_HELP) if pos.size != 1
    frames = S.load_record(pos[0])
    if opts.key?("--frame")
      f = frame_at(frames, opts["--frame"].to_f)
      puts S.compose(f.game, f.decision, f.stats).plain
      return 0
    end
    fail_usage("Replay needs a TTY (or use --frame)", REPLAY_HELP) unless S::Terminal.tty?
    start = [frames[0].at, float(opts, "--start", 0.0)].max
    finish = frames[-1].at
    finish = [finish, start + opts["--seconds"].to_f].min if opts.key?("--seconds")
    fail_usage("Requested interval is outside the recording", REPLAY_HELP) if start > frames[-1].at
    term = S::Terminal.new(true)
    begin
      term.open
      clock = S.now - start
      shown = -1
      loop do
        t = S.now - clock
        break if t > finish
        pressed = term.read.downcase
        break if pressed.include?("q") || pressed.include?("\x03")
        f = frame_at(frames, t)
        if f.at != shown
          term.draw(S.compose(f.game, f.decision, f.stats).ansi)
          shown = f.at
        end
        sleep 0.01
      end
      sleep 1
    rescue Interrupt
      nil
    ensure
      term.close
    end
    0
  end
end

argv = ARGV.dup
code = if argv[0] == "benchmark"
         SnakeCLI.benchmark(argv.drop(1))
       elsif argv[0] == "replay"
         SnakeCLI.replay(argv.drop(1))
       else
         SnakeCLI.play(argv)
       end
exit code
