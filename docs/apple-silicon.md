# Apple Silicon path (vllm-metal)

Reference machine: Mac mini M4, 16 GB unified memory, macOS 27.3.

Every number on this page was measured on that one Mac on 2026-12-28 and
2026-12-29, with vllm-metal `0.36.0.dev20261229004255` and the model
`mlx-community/Qwen3-4B-4bit`. Most are single runs. Your Mac and your
build will print other numbers. Each step says which line to read.

## What you will do

[vllm-metal](https://github.com/vllm-project/vllm-metal) is vLLM's own
project for Apple Silicon. It runs the same `vllm serve` command as the
NVIDIA path and it has a TurboQuant cache. On this page you will:

1. Start a server with the normal KV cache and read how many tokens fit.
2. Ask it for a password hidden in 10,000 tokens of text, then in 16,000.
3. Start the server again with TurboQuant on and read the count again.
4. Ask the same two questions again.

On the reference Mac the waits add up to a little over 4 minutes: about
2 minutes for the two starts (the first one downloads the model, about
2.3 GB) and about 2 and a half minutes for the three answers. The
install before it took 26 seconds.

`./setup.sh` and `./quickstart.sh` do not run this path. On a Mac they
still run the older llama.cpp path, which is the second half of this
page. Here you type the commands yourself.

## Before you start: free some memory

A Mac shares one pool of memory between the model, macOS and your apps.
At every start, vllm-metal tests whether the cache you asked for fits.
Its log calls this the "KV commit probe".

**Restart the Mac, or quit large apps, before the first start.**

What happened on the reference Mac:

| When | Free memory before the start (`memory_pressure`) | Starts that passed |
|---|---|---|
| 2026-12-28, Mac in use, other apps open | 53 to 57% | 0 of 7 |
| 2026-12-29, 11 minutes after a restart | 81 to 82% | 2 of 2 |
| 2026-12-29, same, with Safari (10 tabs) and Mail open | 78 to 80% | 2 of 2 |
| 2026-12-29, the five timed runs after that | 75 to 78% | 5 of 5 |
| 2026-12-29, 7 to 16 minutes after a second restart | 75 to 84% | 4 of 4 |

A failed start ends with this message:

```text
ValueError: KV commit probe: the machine paged memory out while testing --kv-cache-memory-bytes=2147483648 (2.15GB). Refusing to silently shrink an explicit budget. Lower that value, or free memory before retrying. forced 512 MiB resident in 0.09s: available 2.8->3.0 GiB, compressed +448 MiB, swap out +0 MiB
```

If you see it, quit apps or restart, then run the same command again.
Leave the test on. The failed starts had 2.5 to 2.8 GiB of memory
available, the 13 starts that passed on 2026-12-29 had 4.4 to 5.9 GiB.
When the test sees macOS compress memory, vllm-metal's source puts the
line at the cache size plus about 1 GiB, so about 3 GiB for the 2 GiB
cache used here. Part 2 adds a speed setting that moves the line to
about 3.3 GiB.

To see your own number:

```bash
memory_pressure | tail -1
```

## Set up once

Install vllm-metal's development build with the project's installer. It
creates `~/.venv-vllm-metal` and installs `uv` if you do not have it.

```bash
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash
source ~/.venv-vllm-metal/bin/activate
pip show vllm-metal
```

On the reference Mac the installer took 26 seconds. It printed about
250 lines that start with `WARN Fixing invalid version specifier` and
ended with `✓ Installation complete!`. The warnings stopped nothing.

The last command prints your build. This page was measured with
`0.36.0.dev20261229004255`. The installer takes the newest development
build, so yours may be newer.

Then get this repo, which holds the test client:

```bash
git clone https://github.com/ryanjmichie-git/turboquant-101
cd turboquant-101
```

## Part 1: the normal cache

**Terminal 1.** Start the server:

```bash
source ~/.venv-vllm-metal/bin/activate
vllm serve mlx-community/Qwen3-4B-4bit --host 127.0.0.1 --port 8000 \
  --max-model-len 12288 --max-num-batched-tokens 2048 \
  --kv-cache-memory-bytes 2147483648
```

The first start downloads the model. On the reference Mac it took 93
seconds, and later starts took 16 to 20 seconds. The log has a few
warnings (file limit, Triton, Inductor, Hugging Face token). None of
them stopped the server. Wait for `Application startup complete.`, then
scroll up to this line:

```text
CPU KV cache size: 14,560 tokens, Maximum concurrency for 12,288 tokens per request: 1.18x
```

The 2 GiB cache holds 14,560 tokens. The line says `CPU` on a Mac even
though the model runs on the GPU.

What the three options do:

- `--kv-cache-memory-bytes 2147483648` gives the cache a fixed 2 GiB, so
  both servers on this page get the same memory.
- `--max-model-len 12288` is the longest request the server accepts. It
  has to be smaller than the room in the cache.
- `--max-num-batched-tokens 2048` is how many tokens the server reads
  per step. Larger values did not shorten the waits (see the results).

**Terminal 2.** Hide a password in the first 10,000 tokens of *Pride and
Prejudice* and ask for it:

```bash
cd turboquant-101
source ~/.venv-vllm-metal/bin/activate
python3 scripts/needle_http.py
```

The first run prints a `Downloading Pride and Prejudice` line while it
fetches the book (public domain, under 1 MB). Every run then prints four
lines and nothing more until the answer comes. On the reference Mac that
took 37 seconds:

```text
Server:   http://127.0.0.1:8000  (model mlx-community/Qwen3-4B-4bit)
Document: the first 10,000 tokens of Pride and Prejudice
Needle:   'The secret password is PURPLE-OTTER-42.', hidden 50% of the way in
Question: 'What is the secret password? Reply with the password only.'
Answer:   PURPLE-OTTER-42
Check:    FOUND ('PURPLE-OTTER-42' in the answer)
Time:     37.0 s to the first word, 37.3 s in all
Tokens:   10038 read, 9 written
```

Now a longer text:

```bash
python3 scripts/needle_http.py --doc-tokens 16000
```

The server refuses at once:

```text
The server answered 400:
{"error":{"message":"This model's maximum context length is 12288 tokens. However, your prompt contains at least 12289 input tokens, which exceeds this limit even without any output tokens. Please reduce the length of the input prompt. (parameter=input_tokens, value=12289)","type":"BadRequestError","param":"input_tokens","code":400}}
```

Read this refusal for what it is. The request is over the 12,288 limit
that you set. The limit cannot go up to 16,000, because the cache holds
14,560 tokens: a normal server started with `--max-model-len 32768`
stopped with "the estimated maximum model length is 14544".

Stop the server with Control-C in Terminal 1.

## Part 2: TurboQuant on

**Terminal 1.** Same model, same 2 GiB, a higher request limit, and
TurboQuant switched on:

```bash
VLLM_METAL_TQ_PREFILL=1 \
vllm serve mlx-community/Qwen3-4B-4bit --host 127.0.0.1 --port 8000 \
  --max-model-len 32768 --max-num-batched-tokens 2048 \
  --kv-cache-memory-bytes 2147483648 \
  --additional-config '{"turboquant":true,"k_quant":"q8_0","v_quant":"q3_0"}'
```

The first line is a speed setting. Without it, the reference Mac read a
text 3 to 4 times slower with TurboQuant on. "Measured results" has both
sets of times and says what the setting does.

After `Application startup complete.`, find these three lines:

```text
TurboQuant enabled via --additional-config: k_quant=q8_0, v_quant=q3_0
TurboQuant prefill: reserving 256.00 MiB within the Metal memory budget before KV sizing.
CPU KV cache size: 37,280 tokens, Maximum concurrency for 32,768 tokens per request: 1.14x
```

The second line shows that the speed setting is on. The same 2 GiB now
holds 37,280 tokens. 37,280 / 14,560 = 2.56 times as many. Compare token
counts only. The "Maximum concurrency" number at the end of the line is
not a compression ratio.

**Terminal 2.** The same two requests:

```bash
python3 scripts/needle_http.py
python3 scripts/needle_http.py --doc-tokens 16000
```

Allow about 40 seconds for the first and a little over a minute for the
second. The second one on the reference Mac, sent to a newly started
server:

```text
Server:   http://127.0.0.1:8000  (model mlx-community/Qwen3-4B-4bit)
Document: the first 16,000 tokens of Pride and Prejudice
Needle:   'The secret password is PURPLE-OTTER-42.', hidden 50% of the way in
Question: 'What is the secret password? Reply with the password only.'
Answer:   PURPLE-OTTER-42
Check:    FOUND ('PURPLE-OTTER-42' in the answer)
Time:     71.8 s to the first word, 72.3 s in all
Tokens:   16038 read, 9 written
```

The 16,000-token text that the normal server refused now gets an answer.

If the start fails with the `KV commit probe` message, free memory as in
"Before you start". If it fails in another way, or an answer is wrong,
leave out the first line of the command. The answers then take longer:
about 2 minutes and about 4 minutes on the reference Mac.

Stop the server with Control-C.

## Measured results

Mac mini M4, 16 GB, macOS 27.3, vllm-metal `0.36.0.dev20261229004255`,
`mlx-community/Qwen3-4B-4bit`, 2 GiB cache, batch 2,048. Both TurboQuant
columns use 8-bit keys and 3-bit values. "Faster reading" is the speed
setting of Part 2.

| | Normal | TurboQuant, default reading | TurboQuant, faster reading |
|---|---|---|---|
| Request limit | 12,288 | 32,768 | 32,768 |
| Tokens that fit in 2 GiB | 14,560 | 37,280 (2.56x) | 37,280 (2.56x) |
| 10,000-token text, time to the first word | 36.7 s and 37.0 s | 116.6 s, 118.4 s and 122.6 s | 37.0 s |
| 16,000-token text, on a new server | refused (HTTP 400) | 284.6 s | 71.8 s |
| 16,000-token text, after the 10,000-token request | refused (HTTP 400) | 242.8 s | not run |
| 25,000-token text | refused (HTTP 400) | 652.9 s | not run |

The 36.7 s, 116.6 s and 242.8 s are from 2026-12-29, when this page was
followed from a restart: one server per cache, the 10,000-token request
first. Part 2 did not have the speed setting then. The faster-reading
column is from the same session, each time on a newly started server.
The 118.4 s and 284.6 s are from earlier that day, each on a newly
started server. The other times are from 2026-12-28. Every request that
a server accepted got the right answer: 17 of 17 over both days,
counting the 4-bit-value runs and the faster-reading runs below.

The 242.8 s request followed the 10,000-token request on the same
server. The two texts share their first 5,000 tokens or so, and the
server's log showed a prefix cache hit rate of 19.6% during that
request, so it did not have to read that part again. That is at least
part of the gap to 284.6 s.

**The cost on this Mac is reading time.** With TurboQuant on and
vllm-metal's default settings, reading 10,000 tokens took about 3 times
as long, and the time grew faster than the text: 1.6 times the tokens
took 2.4 times as long. On the NVIDIA path the cost shows up in a
different place (replies come about one quarter slower). Where the cost
lands depends on the build.

**Faster reading took most of that cost away.** By default on an M1 to
M4 chip, vllm-metal reads a prompt with the cache kept compressed, and
its log says so: `TurboQuant prefill stays compressed without NAX;
VLLM_METAL_TQ_PREFILL=1 opts into uncalibrated tiled prefill`. With
`VLLM_METAL_TQ_PREFILL=1` in front of the server command, the server
decodes the cache pages it needs into a temporary work area and reads
them with its existing attention code. What it stores is the same
compressed cache. On the reference Mac, with a new server for each
request:

- The cache line still said 37,280 tokens.
- The 10,000-token answer came after 37.0 s. In the same session it took
  116.6 s without the setting and 36.7 s with the normal cache.
- The 16,000-token answer came after 71.8 s, against 284.6 s without the
  setting.
- Both answers were right.

The setting costs memory. The log shows `TurboQuant prefill: reserving
256.00 MiB within the Metal memory budget before KV sizing`, and the
startup test keeps 0.27 GB more in reserve. The line from "Before you
start" moves from about 3 GiB to about 3.3 GiB.

vllm-metal turns this path on by default only on M5 chips. Its
`docs/turboquant.md` (read on `main` at `3a89612`) lists tests on an
M5 Pro, an M3 Air and an M1 Pro, and says more hardware has to be tested
before M1 to M4 get it by default. Two requests on one M4 do not change
that. Part 2 uses the setting because it worked here and the waits are
much shorter. Without it, expect the times of the middle column.

**A larger batch limit did not help.** At 10,000 tokens: 118.4 s with
2,048, 119.0 s with 4,096, 120.1 s with 8,192. One run each.

**4-bit values.** With `"v_quant":"q4_0"` the same 2 GiB held 34,512
tokens (2.37x). Its times were within about 2% of the 3-bit times.

**Memory.** Free memory fell from 61 to 64% when the server was ready to
41 to 46% after a TurboQuant request, the same for 10,000 and 16,000
tokens. No swap was written in any of the 13 runs on 2026-12-29. The
log line `Keeping 36 KV cache regions (2.00 GiB) resident from first
use` fits that: the whole 2 GiB is taken at the first request.

## Deviations from the paper

The paper (Zandieh et al., arXiv:2504.19874) rotates every vector with a
random rotation, quantizes each coordinate with a Lloyd-Max codebook,
and adds a 1-bit sketch of the residual (QJL) when inner products must
be unbiased. What the cache tested here does instead, read in vllm-metal's
`vllm_metal/attention/caches/turboquant.py` at commit `3a89612`
(2026-12-29):

1. **Keys are not rotated.** `q8_0` keys get plain 8-bit quantization
   with one scale and one zero point per block of 32 numbers.
2. **Values use a fixed rotation.** Sign flips from a fixed table and a
   fast Walsh-Hadamard transform stand in for the paper's random
   rotation.
3. **Values use a Lloyd-Max codebook for a unit normal,** 3 bits per
   number, with one scale per block of 32 numbers.
4. **No QJL stage.** The same is true of vLLM's NVIDIA presets.
5. **It is not the NVIDIA preset.** `turboquant_4bit_nc` on the NVIDIA
   path uses other bit widths and a norm correction step. The 2.56x here
   and the 2.91x there come from different methods, models and cache
   sizes. Do not set them side by side as one result.
6. **The model differs.** `4bit` in `mlx-community/Qwen3-4B-4bit`
   describes the weights. It says nothing about the cache.
7. **The test is small.** One hidden sentence, one position, single
   runs. This is a check that retrieval still works. It does not measure
   quality the way the 180-trial benchmark on the other paths does.

The source was read on `main`. The installed build was cut from `main`
the same day; the two were not compared file by file.

## Not tested

- Any other Mac: 8 GB, M1 to M3, M5.
- The install on a Mac without `uv`. The reference Mac already had it,
  so the installer did not have to add it.
- The stable Homebrew install.
- A Mac under heavier load than Safari with 10 tabs and Mail.
- A chat window such as Open WebUI.
- Part 2 exactly as written. With faster reading on, each request was
  timed on its own newly started server. The two requests one after the
  other on one server were run only without the setting.
- Faster reading with a text over 16,000 tokens or with 4-bit values.

## The older path: llama.cpp

This is what `./setup.sh` and `./quickstart.sh` run on a Mac. It teaches
KV cache compression with llama.cpp's own cache types. They are not
TurboQuant.

### The situation in July 2026

Mainline llama.cpp **does not ship TurboQuant cache types**. The community
PR that added them (`tbq3_0` / `tbq4_0`, PR #21089) was **closed by the
maintainers in June 2026** -- their position: nobody demonstrated a clear
quality-per-bit win over the existing cache quants, especially after the
Hadamard-rotation idea (TurboQuant's core trick) was absorbed into
mainline's existing quants via a separate change (PR #21038). Even on the
PR branch, Metal KV offload crashed and needed a keep-KV-on-CPU
workaround. The full saga is a genuinely useful case study -- see
"A short history" in LEARN.md.

So this path teaches KV cache compression with what mainline actually
supports, and points you at a fork if you want TurboQuant-family types
in llama.cpp.

### Path A (the scripts' default): mainline llama.cpp, quantized KV cache

```bash
brew install llama.cpp
./setup.sh             # once: checks llama.cpp, downloads the GGUF
./quickstart.sh        # the checks -- or by hand:

llama-server -hf Qwen/Qwen3-4B-GGUF:Q4_K_M -c 16384 -fa on \
  -ctk q8_0 -ctv q8_0 --port 8080
```

`-ctk` / `-ctv` set the Key and Value cache types. `f16` is the baseline;
`q8_0` shrinks the cache ~1.9x with negligible quality cost; `q4_0` gives
~3.6x with a measurable but usually acceptable hit. **Flash attention
(`-fa on`) is required for a quantized V cache** -- without it llama.cpp
either refuses or silently dequantizes per step and gets slower.

Then, in another terminal:

```bash
python scripts/verify.py --backend llamacpp --ctk q8_0 --ctv q8_0
python scripts/demo.py   --backend llamacpp
python scripts/benchmark.py --backend llamacpp --label q8_0-kv
```

`demo.py` and `benchmark.py` talk to the server you started, so the
label must name that server's cache types. To test `q4_0`, restart the
server with `-ctk q4_0 -ctv q4_0` and change the two commands to match.

Same concept as the CUDA path, same benchmark, same honesty rules. Note
what you are and aren't testing: q8_0/q4_0 KV are simple per-block
quantizers, not the rotate-then-quantize TurboQuant recipe. The
*phenomenon* (trade a little fidelity for a lot of cache memory) is
identical; the *algorithm* is not. Do not present Path A numbers as
TurboQuant numbers.

#### Chat with the server you already have

The `llama-server` command above stays up until you stop it (the one
quickstart.sh starts is temporary -- it's killed when the script exits).
It speaks the OpenAI API, so once it's healthy you can just talk to it:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Say hello. /no_think"}],
       "max_tokens": 64}'
```

For a chat window instead of curl, point any OpenAI-compatible UI --
[Open WebUI](https://docs.openwebui.com/), for example -- at
`http://127.0.0.1:8080/v1`. That's everyday local serving, with the
quantized cache you just verified underneath it.

### Measured results (reference M4 16 GB, llama.cpp b9960, Qwen3-4B Q4_K_M)

180 paired trials per condition (identical documents), 2026-07-18:

| condition | KV @ 8K ctx | retrieval | think artifacts | decode 8K/16K | prefill vs f16 |
|---|---|---|---|---|---|
| f16 | 1,152 MiB | 180/180 | 0 | 26.3 / 19.8 tok/s | — |
| q8_0 | 612 MiB (1.88x) | 180/180 | 0 | 25.7 / 20.1 | −20% / −29% |
| q4_0 | 324 MiB (3.56x) | 165/180 | 22 trials | 25.2 / 19.5 | −17% / −25% |

Three lessons the table compresses:

* **On Metal, quantized KV costs prefill, not decode** — the opposite
  of TurboQuant on CUDA, where decode pays and prefill doesn't. Where
  the bill lands depends on the implementation, not the concept.
* **q8_0 is the sweet spot on Apple Silicon**: indistinguishable from
  f16 in 180 paired trials (and in decode speed) at half the cache.
* **q4_0's failures were NOT lost memory.** Replaying every failing
  prompt showed the model retrieved the exact needle 52/52 times — but
  emitted it inside a thinking block, which llama-server routes to
  `reasoning_content`, leaving the answer channel empty. What breaks
  under q4_0 is the `/no_think` soft switch's reliability (plus rare
  token-level noise: a stray fragment, one case-flipped character).
  Strict scoring counts those as task failures — quote them as
  "instruction discipline degrades", never as "forgets the document".

### Path B (advanced): a fork with real TurboQuant-family types

The most maintained option is the `TheTom/llama-cpp-turboquant` fork,
which ships Metal kernels for WHT-rotated polar-codebook cache types
(selected through the same `--cache-type-k/v` flags) plus prebuilt
binaries. Practical notes as of mid-2026:

* Use their prebuilt releases if one matches your machine; an Apple
  Silicon Metal startup-crash fix landed in their PR #200, so avoid
  older builds.
* Their own guidance: keep K conservative (f16 or q8_0) and compress V
  with the turbo types first; symmetric aggressive K+V settings break
  some model families.
* It is a fork. It drifts from mainline, its benchmarks are
  self-reported, and anything you measure on it should be labeled as
  fork results.

Measured on the reference Mac on 2026-12-28 with the fork's release
`tqp-v0.4.0` (keys `q8_0`, values `turbo4`): the cache at 8,192 cells
shrank from 1,152.00 MiB to 454.50 MiB (2.53x), and the 16K benchmark
found 25 of 25 needles (f16 also 25 of 25). Both benchmark runs wrote to
swap. Swap in use peaked at 11,829 MiB for f16 and 8,310 MiB for
`turbo4`, so a 16 GB Mac is too small for that benchmark as this repo
runs it.

### 16 GB unified-memory reality check

Weights (Q4_K_M Qwen3-4B ~= 2.5 GB) + macOS + your apps all share the same
16 GB. The KV cache is still the thing that scales with context, so cache
quantization still buys you real context headroom -- but expect smaller
absolute numbers than the 16 GB *dedicated-VRAM* CUDA card, and measure
rather than extrapolate.

### Gotchas

* **KV size lines are hidden at the default log level.** Current
  llama.cpp builds (verified on build 9960) only print the KV buffer
  allocation lines at raised verbosity, which used to make verify.py
  report "could not find KV buffer size lines". verify.py now passes
  `-lv 4` to the server automatically; add it yourself if you run
  llama-server by hand and want to see the sizes.
* **First run downloads the model.** `-hf Qwen/Qwen3-4B-GGUF:Q4_K_M`
  pulls ~2.5 GB into your HF cache (confirmed resolving on brew
  llama.cpp build 9960; 2.32 GiB download). If that repo/tag doesn't
  resolve on your llama.cpp version, download a Qwen3-4B GGUF manually
  and pass `-m /path/to/model.gguf` (and `--gguf` to verify.py).
* **Qwen3 thinking mode.** The scripts append `/no_think`; if you drive
  the server yourself and answers start with `<think>`, that's why.
  Measured caveat: under q4_0 KV the soft switch itself gets flaky
  (~12% of trials on the reference M4) — see the results table above.
* **Cache type names drift.** `llama-server --help | grep cache-type`
  is the source of truth for your build, not any document -- including
  this one.
