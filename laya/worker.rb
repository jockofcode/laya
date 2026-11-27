# Laya on a background thread, for games and other frame loops that must
# never wait on it. Opt-in:
#   require "laya"
#   require "laya/worker"
#
#   worker = Laya::Worker.new(Laya.find_model("MYGAME_LAYA_MODEL"))
#   worker.start                       # loads on its own thread
#   # once a frame:
#   worker.poll
#   worker.ask(id, state, question) if worker.ready? && !worker.busy?
#   reply = worker.reply               # nil until an answer arrives
#   ...
#   worker.stop
#
# One question at a time: the main thread hands over a state and a question,
# and later collects a Reply. The two threads share only the queues. Loading
# takes about a second on the CPU backends (the tokenizer dominates) and an
# answer about 100 ms (accelerate) to 250 ms (native), so a game uses Laya
# for decisions that may arrive a few frames late. On a Mac with the Core ML
# package already compiled (coreml/model.mlmodelc) the worker loads Core ML
# straight away (about half a second, then ~10 ms an answer). Before the
# first compile it starts on the CPU, compiles on a second thread (~23 s)
# and moves to the Neural Engine between questions; see
# Laya.upgrade_to_coreml?.
module Laya
  # The weights directory: $<env_name>, $LAYA_MODEL, then a laya checkout
  # beside the current directory or beside the executable's project
  # (build/bin/<exe> -> ../laya). "" when none has the weights.
  def self.find_model(env_name = "LAYA_MODEL")
    candidates = []
    [ENV[env_name], ENV["LAYA_MODEL"]].each do |v|
      candidates << v unless v.nil? || v.empty?
    end
    candidates << "../laya/models/laya-multilingual"
    candidates << "laya/models/laya-multilingual"
    exe_dir = File.dirname(File.expand_path($0))
    candidates << File.join(exe_dir, "../../../laya/models/laya-multilingual")
    candidates.each do |d|
      return File.expand_path(d) if File.exist?(File.join(d, "model.safetensors"))
    end
    ""
  end

  # The fastest backend to *load* here: $LAYA_BACKEND if set, else Core ML
  # when its package is already compiled (it opens in about half a second),
  # else the first CPU backend (the first Core ML open compiles the package,
  # ~23 s, too long for a title screen).
  def self.quick_backend(dir)
    env = ENV["LAYA_BACKEND"]
    return env unless env.nil? || env.empty?
    return "coreml" if Agent.available(dir).include?("coreml") && CoreMLRunner.compiled?(dir) &&
                       ENV["LAYA_COREML_UPGRADE"] != "0"
    cpu_backend(dir)
  end

  # The fastest CPU backend here (accelerate on a Mac, else native).
  def self.cpu_backend(dir)
    pick = "spinel"
    Agent.available(dir).each do |b|
      pick = b if b != "coreml" && b != "spinel" && pick == "spinel"
    end
    pick
  end

  # Should a worker that picked a CPU backend move to Core ML once it opens?
  # Yes on a Mac with the Core ML package, unless $LAYA_BACKEND chose a
  # backend or $LAYA_COREML_UPGRADE=0.
  def self.upgrade_to_coreml?(dir)
    env = ENV["LAYA_BACKEND"]
    return false unless env.nil? || env.empty?
    return false if ENV["LAYA_COREML_UPGRADE"] == "0"
    Agent.available(dir).include?("coreml")
  end

  class WorkerJob
    attr_reader :id, :state, :question

    def initialize(id, state, question)
      @id = id
      @state = state
      @question = question
    end
  end

  # An answered job: the caller's id, Answer#probabilities in label order,
  # and how long the model took.
  class WorkerReply
    attr_reader :id, :probabilities, :ms

    def initialize(id, probabilities, ms)
      @id = id
      @probabilities = probabilities
      @ms = ms
    end
  end

  class Worker
    GC_EVERY = 20

    attr_reader :dir, :backend, :status, :error, :note

    # `dir`: the weights (Laya.find_model); "" leaves the worker :missing.
    # `backend`: "" picks Laya.quick_backend.
    def initialize(dir, backend = "")
      @dir = dir
      @backend = backend
      @status = dir.empty? ? :missing : :idle   # :idle :loading :ready :failed :missing
      @error = ""
      @note = ""
      @upgrading = false
      @runners = Queue.new
      @jobs = Queue.new
      @replies = Queue.new
      @news = Queue.new
      @busy = false
      @ready_reply = nil
    end

    def ready?
      @status == :ready
    end

    def busy?
      @busy
    end

    # Where answers come from, for a status line.
    def engine
      case @backend
      when "coreml" then "NEURAL ENGINE"
      when "accelerate" then "ACCELERATE"
      when "native" then "CPU"
      else @backend.upcase
      end
    end

    # True while Core ML is opening in the background (answers keep coming
    # from the quick backend meanwhile).
    def upgrading?
      @upgrading
    end

    # Starts loading on a background thread (once).
    def start
      return unless @status == :idle
      @status = :loading
      dir = @dir
      backend = @backend.empty? ? Laya.quick_backend(dir) : @backend
      # Picked for us and Core ML is here: answer on the quick backend now,
      # move to the Neural Engine once it has opened.
      upgrade = @backend.empty? && backend != "coreml" && Laya.upgrade_to_coreml?(dir)
      # Picked Core ML for us (compiled package): if it still won't open,
      # answer from the CPU instead of failing.
      retry_on = @backend.empty? && backend == "coreml" ? Laya.cpu_backend(dir) : ""
      @backend = backend
      jobs = @jobs
      replies = @replies
      news = @news
      runners = @runners
      Thread.new do
        begin
          agent = nil
          begin
            agent = Laya.load(dir, 0, backend)
          rescue StandardError => e
            raise e if retry_on.empty?
            news << "note Core ML did not open (#{e.message}); using #{retry_on}"
            agent = Laya.load(dir, 0, retry_on)
          end
          news << "ready #{agent.backend}"
          if upgrade
            news << "upgrading"
            Thread.new do
              begin
                runners << agent.open_coreml
              rescue StandardError => e
                news << "note Core ML did not open (#{e.message}); staying on #{backend}"
              end
            end
          end
          answered = 0
          loop do
            job = jobs.pop
            break if job.id < 0
            until runners.empty?
              agent.use_coreml(runners.pop)
              news << "ready #{agent.backend}"
            end
            t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
            answer = agent.ask(job.state, job.question)
            ms = (Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0) * 1000.0
            replies << WorkerReply.new(job.id, answer.probabilities, ms)
            # Memory: the collector waits for the heap (~500 MB live, mostly
            # the tokenizer) to about double, so each answer's garbage piles
            # up toward ~1.1 GB. A minor collection every GC_EVERY answers,
            # after the reply is queued, keeps it flat for ~0.5 ms each.
            answered += 1
            GC.start(full_mark: false) if answered % GC_EVERY == 0
          end
        rescue StandardError => e
          news << "error #{e.message}"
        end
      end
    end

    # Main thread, once a frame: picks up load progress and the latest reply.
    def poll
      until @news.empty?
        note = @news.pop
        if note.start_with?("ready ")
          @status = :ready
          @backend = note[6, note.size - 6]
          @upgrading = false if @backend == "coreml"
        elsif note == "upgrading"
          @upgrading = true
        elsif note.start_with?("note ")
          @upgrading = false
          @note = note[5, note.size - 5]
        else
          @status = :failed
          @error = note[6, note.size - 6]
        end
      end
      until @replies.empty?
        @ready_reply = @replies.pop
        @busy = false
      end
    end

    # Queues a question unless Laya is loading or still on the last one.
    def ask(id, state, question)
      return false if @status != :ready || @busy
      @busy = true
      @jobs << WorkerJob.new(id, state, question)
      true
    end

    # The newest reply since the last call, or nil.
    def reply
      r = @ready_reply
      @ready_reply = nil
      r
    end

    def stop
      @jobs << WorkerJob.new(-1, "", Question.noul("stop", "stop")) if @status == :ready || @status == :loading
    end
  end
end
