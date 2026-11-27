# laya

[Laya](https://huggingface.co/convaiinnovations/laya-multilingual), a
non-autoregressive "System 1" decision engine, for
[Spinel](https://github.com/matz/spinel) Ruby. One encoder pass answers a
typed question about a state with calibrated probabilities. It generates no
tokens.

- **choice**: pick one of N labelled options
- **score**: an expected level on a 0..k-1 rubric
- **noul**: probability a yes/no statement holds

This is a port of [laya-coreml](https://github.com/mizorewww/laya-coreml)'s
runtime. These parts are always Spinel:

- the Gemma-style byte-fallback BPE tokenizer (from `tokenizer.json`)
- prompt construction
- the act head
- calibration

The model itself, a 22-layer ModernBERT encoder plus a 2-layer decision head,
runs on one of four backends.

## Backends

| backend | where it runs | platform | precision |
|---|---|---|---|
| `coreml` | laya-coreml's Core ML package, on the Neural Engine | macOS | float16 |
| `accelerate` | the C kernels' matrix products on Apple Accelerate | macOS | float32 |
| `native` | portable C kernels (SIMD vector types + pthreads) | any OS | float32 |
| `spinel` | pure Spinel | any OS | float64 (the reference) |

`Laya.load` picks the first backend in `Laya::BACKENDS` that works here. That
list is `coreml`, `accelerate`, `native`, `spinel`, ordered fastest first by
`bin/laya_bench.rb`. Choose one explicitly with `Laya.load(dir, 0, "native")`
or `LAYA_BACKEND=native`, and reorder the list if your benchmarks disagree.

The Core ML package has a fixed shape of 96 tokens and 32 options. A longer
prompt automatically runs on the next backend (`Agent#fallback`), which is
loaded on first need. `Agent#backend_for(state, question)` tells you where a
question will run. `Agent#notes` lists the backends `auto` skipped and why.

Measured on a 6-core Apple Silicon Mac (2 performance and 4 efficiency cores),
6 threads, using `build/bin/laya_bench models/laya-multilingual`:

| backend | load | ~55-token question | ~110-token question | max probability difference vs `spinel` |
|---|---|---|---|---|
| `coreml` | 0.6 s (first open ever: ~23 s) | **9 ms** | (falls back to `accelerate`) | 0.0006 |
| `accelerate` | 0.6 s | 114 ms | 360 ms | < 0.00001 |
| `native` | 0.7 s | 231 ms | 619 ms | < 0.00001 |
| `spinel` | 0.5 s | 1,086 ms | 2,955 ms | 0 |

For comparison, laya-coreml in Python takes 8 ms on the Neural Engine and
17 ms on its CPU-only path. The first Core ML open ever compiles the package
and caches it as `coreml/model.mlmodelc`, which took ~23 s; after that an open
takes about 0.6 s (load plus first answer, measured with `build/bin/laya` as a
fresh process). Now and then an open is slow again, 30–45 s, while macOS
prepares the model for the Neural Engine anew: we saw it right after the
cache had been rebuilt and while other processes were opening Core ML at the
same time. The call is declared `blocking: true`, so a program can create its
agent on a background `Thread` while it starts up (`Laya::Worker` does).
`CoreMLRunner.compiled?(dir)` tells whether the cache is there.

Results never depend on the thread count: every dot product is summed in the
same order however the work is split. The default thread count is
`$LAYA_THREADS`, else `$SPINEL_WORKERS`, else 4. Core ML's compute units come
from `$LAYA_COREML_UNITS`: `cpu_ne` (the validated default), `all`, `cpu` or
`cpu_gpu`.

## Model weights

The weights are not in the repository. Fetch them once:

```sh
sh bin/fetch_model.sh                 # -> models/laya-multilingual/
sh bin/fetch_model.sh /some/other/dir
```

This downloads the Apache-2.0 upstream checkpoint (644 MB fp16), which every
backend uses. On macOS it also downloads laya-coreml's Neural Engine package
(240 MB) into `coreml/`. `LAYA_COREML=0` skips that download and `LAYA_COREML=1`
forces it.

## Usage

Add it as a dependency, the same way `sdl` is added:

```toml
[dependencies]
laya = { path = "../laya" }                         # local checkout
# laya = { git = "https://github.com/jockofcode/laya" }   # once published
```

The package carries C, and on macOS Objective-C, which `laya/native/build.sh`
compiles. As with sdl, the first build asks for consent. Answer `always`, or
run `spin trust laya` beforehand. On Linux the same build produces the portable
kernels and a Core ML stub that reports itself unavailable.

Typed API (no Hashes, which suits simulation code):

```ruby
require "laya"

agent = Laya.load("/path/to/models/laya-multilingual")   # backend "auto"
agent.backend                                            # => "coreml"

state = "I am very hungry. There is a ripe apple next to me and a rock behind me."
act   = Laya::Question.choice("act", "What should I do next?", ["eat", "sleep", "walk"],
                              ["eat the food", "", "move away"])   # optional descriptions
hungry  = Laya::Question.noul("hungry", "Am I hungry?")
urgency = Laya::Question.score("urgency", "How urgent is eating?",
                               ["not urgent", "somewhat", "very urgent"])

a = agent.ask(state, act)
a.choice            # => "eat"
a.probabilities     # => [0.889, 0.011, 0.09]   (unrounded, in label order)
a.probability("walk")
a.confidence        # 1 - normalized entropy (noul: max(p, 1 - p))
a.act_probability   # the act-vs-escalate head
a.logits            # raw option logits

agent.ask(state, hungry).yes?     # noul > 0.5
agent.ask(state, urgency).score   # sum(i * p_i)
agent.ask_all(state, [act, hungry, urgency])
```

laya-coreml's JSON request and response are also supported, byte for byte:

```ruby
agent.predict_json('{"state": "...", "questions": {"q": {"type": "noul", "instructions": "..."}}}')
```

Command line:

```sh
spin build
build/bin/laya models/laya-multilingual '{"state": "...", "questions": {...}}'
LAYA_TIMING=1 LAYA_BACKEND=native build/bin/laya models/laya-multilingual < request.json
build/bin/laya_bench models/laya-multilingual        # time every backend
build/bin/laya models/laya-multilingual --state "..." --questions examples/fajitas_questions.json
```

The last form is laya-coreml's `predict` command, with indented output.
`examples/fajitas.json` is the playground's `/v1/decide` request, which can be
piped in as a whole.

## Snake demo

laya-coreml's `laya-coreml-snake` demo is also ported: Laya plays Snake live in
the terminal. Each move asks three questions: which direction to take, whether
a safe route exists, and whether the food is reachable. A Hamiltonian-cycle
planner describes each move to the model, and an optional shield vetoes
unsafe picks.

```sh
build/bin/laya_snake models/laya-multilingual                 # live, 12 fps
build/bin/laya_snake models/laya-multilingual --unassisted    # raw top-1, shield off
build/bin/laya_snake models/laya-multilingual --headless --steps 200 --record run.jsonl
build/bin/laya_snake replay run.jsonl                         # 1x playback
build/bin/laya_snake replay run.jsonl --frame 12.5            # one frame as text
build/bin/laya_snake benchmark models/laya-multilingual --quick
```

`--help` on each command lists the remaining options. These match the Python
demo: `--prompt`, `--fps`, `--max-speed`, `--duration`, `--width`/`--height`,
`--seed` and the rest. `--backend` picks the backend. The keys are the same too:
SPACE pauses, Up/Down or +/- change speed, R resets, Q quits.

On coreml the demo keeps 12 moves a second (about 50 ms a move); the benchmark
found it stable at 10 fps. The CPU backends play the same game but more slowly,
about 3 moves a second on `accelerate`.

The same seed gives the same board as the Python demo: `PyRandom` reproduces
CPython's Mersenne Twister and `choice`. Recordings use laya-coreml's
`laya-coreml-snake-v1` JSONL format, so `replay` also plays the Python demo's
recordings. Not ported: laya-coreml's MP4, GIF and PNG export, which needs
Pillow and ffmpeg.

The game code is in `laya/snake/` and is loaded with `require "laya/snake"`;
`require "laya"` alone does not load it.

## Background worker

`require "laya/worker"` adds `Laya::Worker`, which runs an agent on its own thread so a frame
loop never waits on it (Invaders and Choplifter use it for their title-screen demos):

```ruby
worker = Laya::Worker.new(Laya.find_model("MYGAME_LAYA_MODEL"))   # "" -> status :missing
worker.start                         # loads on a background thread
# once a frame:
worker.poll
worker.ask(id, state, question) if worker.ready? && !worker.busy?
reply = worker.reply                 # nil, or a WorkerReply (id, probabilities, ms)
worker.stop
```

`Laya.find_model` looks at the named variable, `$LAYA_MODEL`, then a laya checkout beside the
current directory or beside the executable's project. Unless told otherwise the worker uses
`Laya.quick_backend`: `$LAYA_BACKEND`, else `coreml` when the package is already compiled
(it opens in about half a second), else the fastest CPU backend. In that last case, on a Mac with
the Core ML package, the worker answers from the CPU at once, compiles Core ML on a second thread
(~23 s, first run only) and moves to the Neural Engine between questions. If Core ML was picked
but will not open, the worker falls back to the CPU and says so in `Worker#note`.
`LAYA_COREML_UPGRADE=0` keeps it on the CPU. The worker thread runs a minor garbage collection
(~0.5 ms) after every 20th answer, which keeps a Core ML worker near 190 MB (macOS footprint)
instead of letting the heap swing up to ~1.1 GB between collections.

## HTTP server

`build/bin/laya_server` loads the model once and answers the same JSON as `build/bin/laya`
(laya-coreml's request and response, the playground's `/v1/decide` format) over HTTP:

```sh
build/bin/laya_server                                  # http://127.0.0.1:8080
curl -s localhost:8080/v1/decide -d @examples/fajitas.json
curl -s 'localhost:8080/v1/decide?logits=1' -d @examples/fajitas.json   # with raw logits
curl -s localhost:8080/health      # {"status": "ok", "backend": "coreml", "upgrading": false, ...}
```

Options: `laya_server [MODEL_DIR] [--host HOST] [--port PORT]` (or `$LAYA_HOST`, `$LAYA_PORT`);
the weights default as for `Laya.find_model`, then `./models/laya-multilingual`. It picks its
backend like the worker: Core ML straight away when compiled (up in about a second), otherwise
it serves from the CPU while Core ML compiles in the background, and switches before the next
request once it is ready. Answers carry `X-Laya-Backend` and `X-Laya-Ms` headers; bad JSON or
questions get a 400 with `{"error": "..."}`. A short question takes ~10 ms round trip on the
Neural Engine. It handles one request at a time and closes each connection after answering; it
listens on 127.0.0.1 only unless `--host` says otherwise, and has no authentication.

Memory (macOS footprint, Core ML): about 190 MB once running, flat over thousands of requests.
The server runs a full garbage collection after loading and a minor one (~0.5 ms) after every
10th reply; without them the heap swings between ~0.5 and ~1.1 GB, because the collector waits
for it to double past the ~500 MB the load leaves behind. A prompt too long for Core ML loads
the CPU model's float32 weights (~500 MB more, kept for later long prompts), and a run of long
prompts peaks at 1.1–1.6 GB.

## Fidelity and tests

`spin test` runs seven snapshot tests, and none of the snapshots but the
worker's come from this port:

- `tokenizer_test` matches Hugging Face `tokenizers` on 26 strings, including
  CJK, emoji (byte fallback), control characters, added tokens and the
  `<mask>` lstrip.
- `prompt_test` matches laya-coreml's own prompt construction.
- `agent_test` runs the `spinel` backend on 12 questions (up to 150 tokens, so
  the sliding-window layers are exercised). It agrees with `tools/reference.py`
  to 4 decimal places on probabilities and 5 on logits. That reference is a
  float64 numpy port of laya-coreml's `torch_model.py`, cross-checked against
  the laya-coreml Core ML runtime.
- `backends_test` runs every other backend available on the machine against
  the same reference: the same choices, and probabilities within 0.005
  (float32 C) or 0.02 (float16 Core ML).
- `kernels_test` checks small kernels against CRuby.
- `snake_test` checks the Snake rules, planner and side panel against
  laya-coreml's own `game.py` and `ui.py` (`tools/snake_oracle.py`).
- `worker_test` checks that `Laya::Worker` loads the backend `Laya.quick_backend`
  picks, answers through its queues, refuses a second question while busy and
  makes the right choice. Its output names no backend, so it holds on any machine.

To regenerate the snapshots you need Python with `laya-coreml`, `numpy`,
`safetensors` and `tokenizers`:

```sh
python tools/make_fixtures.py models/laya-multilingual
```

## Memory

The C and Spinel backends hold a float32 copy of the encoder and head weights
(about 500 MB). The 256000×768 embedding table stays memory-mapped and is read
only for the rows a prompt uses. Peak resident memory is about 1.1–1.3 GB, much
of it from parsing the 34 MB `tokenizer.json`. With `coreml` the float32 copy is
only built if a prompt needs the fallback.

## Layout

```
laya.rb                  require "laya"
laya/agent.rb            Agent, backend choice, calibration, JSON adapter
laya/coreml.rb           the coreml backend (Spinel side)
laya/model.rb            ModernBERT encoder + decision head + act head
laya/kernels.rb          Spinel kernels + wrappers for the C ones
laya/native.rb           FFI declarations for laya/native/
laya/native/             C kernels, Core ML shim (+ stub), build.sh
laya/tokenizer.rb        BPE tokenizer (added tokens, Metaspace, byte fallback)
laya/question.rb         Question (choice / score / noul) and Answer
laya/prompt.rb           prompt layout and token budget
laya/safetensors.rb      mmap'd .safetensors reader, fp16 decode
laya/json_text.rb        JSON text exactly as Python's json.dumps writes it
bin/laya.rb              CLI
bin/laya_bench.rb        backend benchmark
bin/laya_server.rb       HTTP server (POST /v1/decide, GET /health)
bin/laya_snake.rb        Snake demo: play / benchmark / replay
bin/fetch_model.sh       downloads the weights
laya/snake.rb            require "laya/snake" (game, policy, ui, recordings)
laya/worker.rb           require "laya/worker": Laya on a background thread
examples/                sample requests; examples/secret_scan/ is an example app
tools/                   Python oracle and fixture generator (development only)
```

## License

The checkpoint and the Core ML package are Apache-2.0
(convaiinnovations/laya-multilingual, aac6fef/laya-multilingual-coreml-ane).
The runtime logic follows laya-coreml (Apache-2.0), which adapts laya-mlx.
