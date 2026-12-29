# Hardware validation report — turboquant-101

**Date:** 2026-07-12 (CUDA pass), updated 2026-07-13 (Apple Silicon
pass) · **Scope:** Phase 0 (census), Phase 1 (CPU demo), Phase 2
(CUDA/vLLM path) run directly on the RTX 5080 machine; Phase 3 (Apple
Silicon / llama.cpp) executed 2026-07-13 on a Mac mini M4 by an
independent agent run against the published repo (commit `ab9bed8`) —
its findings are folded in below (§3 Q7/Q8, §8).

**Verdict:** the repo's core claims survive on real hardware — verify.py
PASSES (3.16x), retrieval is 60/60 in both conditions, and the decode
cost is real (~-42% at 16K). But the shipped repo could not run at all
as written: the vLLM pin predates the TurboQuant backend entirely, and
three independent environment bugs each prevented engine startup on a
fresh WSL2 box. Several documented numbers (max context, decode
methodology, the 288 KiB/token arithmetic, paper author names) did not
survive contact with measurement and have been corrected.

---

## 1. Environment census

| item | value |
|---|---|
| Host OS | Windows 11 Pro 10.0.26200 |
| WSL | 2.6.3.0, kernel 6.6.87.2-microsoft-standard-WSL2 |
| Distro | Ubuntu 22.04.5 LTS |
| GPU | NVIDIA GeForce RTX 5080, 16,303 MiB (15.92 GiB), Blackwell sm_120 (compute 12.0) |
| Driver / CUDA | 591.74 (WDDM) / CUDA 13.1 (per nvidia-smi) |
| CPU / RAM | AMD Ryzen 9 9950X3D / 64 GB (31 GiB visible in WSL) |
| Python | 3.10.12 (WSL), venv `.venv` in-repo, pip 26.1.2 |
| Repo location | `~/turboquant-101` on ext4 (copied off `/mnt/c` per docs) |
| Ambient VRAM | ~1,004 MiB used by Windows desktop processes at start (dwm, Edge, VS Code, Claude, ChatGPT, Teams, Ollama — `ollama ps` showed **no** model resident). Nothing was closed. |
| Model | Qwen/Qwen3-4B, BF16 safetensors, 7.6 GB snapshot `1cfa9a72` (HF cache already contained blobs dated 2026-05-04 — this machine had run Qwen3-4B before) |

Validated software stack: **vllm 0.25.0, torch 2.11.0+cu130, transformers
5.13.1, flashinfer 0.6.13 (sampler disabled), Python 3.10.12**.

## 2. Phase 1 — CPU demo (control)

PASS. Naive 3-bit retrieval 82.8% (well below FP16's 98.6%); rotated+MSE
3-bit 98.2% ≈ FP16; norm correction takes norm error to 0.0%. Matches the
expected story exactly.

One friction point fixed: stock Ubuntu/WSL2 lacks `python3.10-venv`, so
`python3 -m venv` fails (and there is no passwordless sudo). quickstart.sh
now falls back to `venv --without-pip` + a get-pip bootstrap.

## 3. Answers to the maintainer-notes questions

### Q1 — which exact vLLM version works? Does vllm==0.19.1 install and run?

`vllm==0.19.1` **installs and runs** on this machine (its bundled torch
2.10.0+cu128 supports sm_120 natively — no PyTorch nightly needed), **but
it does not contain the TurboQuant backend at all**: its `CacheDType`
literal has no `turboquant_*` values and the package has zero turboquant
code. The pin's comment ("first release with the merged PR #38479
backend") was wrong: 0.19.1 was released 2026-04-18 but cut from the
pre-merge 0.19 branch; PR #38479 merged into main 2026-04-15 and **first
shipped in v0.20.0 (2026-04-27)**.

Verified working pin: **vllm==0.25.0** (pulls torch 2.11.0+cu130; sm_120
in the wheel's arch list; kernels verified on the RTX 5080).
`requirements-cuda.txt` updated accordingly. Three environment fixes were
required to actually run it (each fatal on a fresh WSL2 install):

1. **torchcodec import crash.** vLLM 0.25.0's `torchcodec` dependency
   raises `RuntimeError` at `import vllm` on machines without FFmpeg
   shared libraries, escaping vLLM's `except ImportError` guard. Fix:
   uninstall torchcodec (repo is text-only); quickstart.sh now does this
   automatically if `import vllm` fails.
2. **"RuntimeError: UVA is not available".** vLLM ≥0.25's GPU worker
   requires pinned host memory, which vLLM disables by default under
   WSL2. Fix: `VLLM_WSL2_ENABLE_PIN_MEMORY=1`, now set (setdefault) by
   `niah/backends.py` and `scripts/verify.py`.
3. **FlashInfer sampler JIT.** Engine warm-up JIT-compiles FlashInfer's
   sampling kernels, needing nvcc + a host toolchain; no CUDA toolkit
   exists on a fresh WSL2, and pointing `CUDA_HOME` at the pip-shipped
   cu13 toolkit fails anyway ("CUDA compiler and CUDA toolkit headers are
   incompatible" against flashinfer 0.6.13's bundled CCCL). Fix: scripts
   default to `VLLM_USE_FLASHINFER_SAMPLER=0` (native sampler; identical
   for greedy decoding; overridable).

Cosmetic: a stale `nvidia-cutlass-dsl-libs-cu12` from the 0.19.1 install
triggers a pip resolver warning next to 0.25.0's cu13 set; harmless in
practice (fresh installs never see it).

### Q2 — verify.py detection path

Capacity came from the **log regex** `GPU KV cache size:\s*([\d,]+)\s*tokens`
(first pattern in `VLLM_LOG_PATTERNS`) for both probes. The attribute
chains cannot be relied on in vLLM 0.25.0: the V1 engine core runs in a
separate process, and although `llm_engine.vllm_config.cache_config.num_gpu_blocks`
did resolve in some runs, `num_gpu_blocks × block_size` **under-reports
turboquant capacity by exactly 2×** (TQ's packed slots store more tokens
per block than `cache_config.block_size` implies; measured 70,160 via
attrs vs 140,320 via the engine log for the same engine). Had the attr
chain fired for both probes, verify would have reported ~1.6x — a false
FAIL. verify.py was patched to (a) prefer the engine log, (b) print which
source produced each number, and (c) compute the "Maximum concurrency"
fallback correctly (it previously captured `max_model_len`, which would
have returned identical numbers for both probes → false FAIL).

Measured (defaults: max_model_len 8192, util 0.85): baseline **38,544**
tokens, compressed **121,984** tokens, ratio **3.16x** → PASS, exit 0.
Re-verified on the final script state: same numbers, PASS, exit 0.

### Q3 — skip_layers

The real mechanism in this vLLM version is
`kv_cache_dtype_skip_layers: list[str]` (CLI
`--kv-cache-dtype-skip-layers`; accepts layer indices or
`"sliding_window"`). It **is** wireable via
`--extra-engine-kwargs '{"kv_cache_dtype_skip_layers": [...]}'` — but it
can only *add* skipped layers. Whenever a turboquant dtype is set,
`create_engine_config` unconditionally **unions** the user list with
`TurboQuantConfig.get_boundary_skip_layers(model_config, n=2)`: on dense
models the first 2 and last 2 attention layers are always left
uncompressed (vLLM's rationale, in-source: GSM8K drops ~30 points on
Qwen3-4B without it on aggressive presets). There is no flag, env var, or
kwarg to disable it. **`skip_layers=0` — the reference protocol's clean
A/B — is not achievable in this vLLM version.** All published numbers use
the default coverage: 32/36 layers compressed (layers 0, 1, 34, 35 stay
BF16). Documented in docs/cuda.md ("Which layers actually get
compressed"), including the arithmetic consequence: per-compressed-layer
ratio 4.34x (512 B → 118 B) blends to the measured 3.16x.

### Q4 — `<think>` leakage

None. demo.py with `turboquant_k3v4_nc` retrieved **5/5** with bare-code
answers; `grep -ci think` over the full run log = 0. The
`chat_template_kwargs={"enable_thinking": False}` path works directly on
vLLM 0.25.0 — the TypeError fallback never fired (0 occurrences).

### Q5 — max context at gpu_memory_utilization=0.9

Engine-init bisection (verify.py's probe subprocess; init success/failure
as the signal):

| condition | max_model_len that initializes | limiter |
|---|---|---|
| baseline, as shipped | **40,960** | model config (`max_position_embeddings`) |
| turboquant_k3v4_nc, as shipped | **40,960** | model config |
| baseline, YaRN ×4 override | **43,008** (44,032 fails) | memory (KV capacity 43,951 tok) |
| turboquant_k3v4_nc, YaRN ×4 | **131,072** | YaRN config ceiling (memory would allow ~139K) |

The headline discovery: **Qwen3-4B's own config caps context at 40,960
tokens**, so as shipped the reference-style "max context that fits"
comparison is 40,960 vs 40,960 — compression buys *concurrency* (KV
capacity 44,336 vs 140,320 tokens; "maximum concurrency" 1.07x vs 3.43x),
not length. Only with Qwen's documented YaRN rope-scaling override
(factor 4) does context expansion become measurable: **43,008 → 131,072 =
3.05x**, vs the reference claim of ~45K → ~128K (2.86x). The original
reference numbers are only consistent with a YaRN-style override that was
never recorded. verify.py gained `--hf-overrides` so this is now
reproducible first-class.

### Q6 — memory-math reconciliation

Resolved: it was an **arithmetic slip in the docs, not an accounting
mystery**. `2 × 36 × 8 × 128 × 2 bytes = 147,456 B = 144 KiB/token` — the
prose in cpu_demo.py and LEARN.md stated "288 KiB" for its own formula
(the code's table always used the correct value). With 144 KiB everything
closes to within block rounding, from the live engine logs (util 0.85):

- BF16 weights: "Model loading took 7.56 GiB"
- "Available KV cache memory: 5.29 GiB" → 5.29 GiB ÷ 144 KiB = 38.5K
  tokens; engine reports 38,544 ✓
- Budget: 15.92 GiB × 0.85 = 13.53 GiB − 7.56 (weights) − ~0.7
  (activation/workspace profiling) ≈ 5.29 GiB ✓
- Compressed: 32×8×118 B + 4×8×512 B = 46,592 B/token → 5.29 GiB ÷
  46,592 B = 121.9K; engine reports 121,984 ✓ (ratio 3.165x = measured)

A worked example with these numbers was added to LEARN.md §1. The naive
"288 KiB → can't fit 45K on 16 GB" tension that motivated note #10
disappears once the factor-2 slip is fixed.

### Q7 — does `-hf Qwen/Qwen3-4B-GGUF:Q4_K_M` resolve?

**Yes.** Confirmed on brew llama.cpp build 9960 (Mac mini M4, 16 GB,
macOS 15.7.4): the tag resolves and downloads 2.32 GiB. No
unsloth/bartowski fallback needed; `HF_GGUF` unchanged.

### Q8 — which `LLAMACPP_KV_PATTERNS` regex matched?

The patterns were fine — **the lines weren't there**: current llama.cpp
builds only print KV allocation lines at raised log verbosity, so as
published, verify.py found nothing and quickstart's `set -e` aborted at
the verification step. Fixed: the probe now passes `-lv 4` to
llama-server. A second bug surfaced once lines were visible: the flat
sum matched both the "KV self size" total *and* its same-line K/V
component figures, so displayed MiB was exactly 2× reality (ratios
survived only because the doubling was symmetric). Fixed: patterns are
now grouped into priority-ordered categories (buffer-size lines → self
size → K/V components) and only the first matching category is summed.

Measured on the M4 at 8K context: **f16 1,152 MiB · q8_0 612 MiB (1.88×)
· q4_0 324 MiB (3.56×)** — the f16 figure confirms 144 KiB/token exactly
(8,192 × 144 KiB = 1,152 MiB), and the ratios match the ~1.9×/~3.6×
claims in docs/apple-silicon.md. The q8_0 five-needle demo scored 5/5
exact matches (implying `/no_think` worked on this build; an explicit
`<think>` grep of raw outputs is still recommended when the full Mac A/B
benchmark is run). Raw decode on the M4: ~21–26 tok/s.

## 4. Benchmark results (validated run)

Protocol: 5 needles × 3 depths (25/50/75%) × 2 contexts (8K/16K) × 2
jittered reps = 60 trials/condition, greedy, seed 1234, max_tokens 64.
Stack: vllm 0.25.0 / torch 2.11.0+cu130 / Qwen3-4B BF16 / RTX 5080 16 GB
/ WSL2. `max_model_len=20000`, `gpu_memory_utilization=0.90`.

```
label             context  retrieved  decode tok/s  e2e tok/s
---------------- -------- ---------- ------------- ----------
baseline            8,192     30/30             87          9
baseline           16,384     30/30             77          4
turboquant          8,192     30/30             61          9
turboquant         16,384     30/30             45          4
```

- Retrieval: **60/60 both conditions** — matches the original reference.
- Decode cost at 16K: 77 → 45 tok/s (**−42%**), consistent with the
  original reference's ~79 → ~46 and the "compression costs speed" story.
- "decode tok/s" is a new dedicated probe (see §5 item 9) — the
  previously shipped per-trial number ("e2e tok/s" column) divides
  ~10-token answers by whole-request time including prefill and is
  useless as a decode A/B (it reads 9 vs 9 and 4 vs 4 above).

Max-context and capacity numbers: §3 Q5.

## 5. Every change made to the repo

1. **requirements-cuda.txt** — repinned `vllm==0.19.1` → `vllm==0.25.0`;
   comment now records the 0.19.1/0.20.0 release history and the
   torchcodec gotcha. *Why:* 0.19.1 has no TurboQuant backend; 0.25.0 is
   the version actually validated on this hardware.
2. **niah/backends.py** — `VLLMBackend` sets
   `VLLM_WSL2_ENABLE_PIN_MEMORY=1` and `VLLM_USE_FLASHINFER_SAMPLER=0`
   (both `setdefault`, overridable) before importing vLLM. *Why:* engine
   cannot start on WSL2 / without a CUDA toolkit otherwise (Q1).
3. **niah/backends.py** — added `decode_speed()` to both backends: vLLM
   uses paired short/long generations on two *distinct* same-length
   documents (`ignore_eos=True`), so prefill cancels and prefix caching
   cannot contaminate the delta; llama.cpp uses the server's own
   `timings.predicted_per_second`. *Why:* the shipped per-trial "tok/s"
   is prefill-dominated for 10-token answers (maintainer note #11
   understated this); the first probe design without distinct documents
   measured an impossible 182 tok/s at 16K vs 115 at 8K due to vLLM's
   default prefix caching.
4. **scripts/benchmark.py** — runs the decode probe per context (distinct
   needle seed so probe prompts can't prefix-collide with trial prompts),
   stores `decode_probe` in results JSON; report table now shows
   `decode tok/s` and relabels the old column `e2e tok/s` with an
   explanatory footnote. *Why:* same as (3).
5. **scripts/verify.py** — probe env fixes (same as 2); prefers the
   engine startup log over attribute chains and prints which source
   produced each capacity number; fixed the "Maximum concurrency"
   fallback pattern to multiply `max_model_len × multiplier` (it
   previously captured max_model_len itself → identical values for both
   probes → guaranteed false FAIL if it ever fired); records the matched
   attr chain in the probe JSON; optional `TQ101_PROBE_LOG_DIR` dump of
   full probe logs (tags include an `-ovr` suffix for override runs);
   new `--hf-overrides` flag for probing beyond the model's native
   context. *Why:* Q2's attr-chain 2× under-report for TQ configs; Q5
   needs rope overrides; the probe logs are the ground truth for the
   memory math.
6. **quickstart.sh** — venv creation falls back to
   `--without-pip` + get-pip.py when `python3 -m venv` fails (stock
   Ubuntu without python3-venv, no sudo); uninstalls torchcodec if
   `import vllm` fails after the CUDA install. *Why:* both were hit on
   this fresh WSL2 box.
7. **scripts/cpu_demo.py** — "288 KiB PER TOKEN" → "144 KiB PER TOKEN"
   (prose now matches its own formula and the code); context-expansion
   blurb updated to measured numbers + model-ceiling caveat.
8. **LEARN.md** — 144 KiB fix (§1) plus a fully-measured worked example
   reconciling arithmetic with the live engine (§1); §5 updated with
   measured 3.16x → 3.05x numbers and a new paragraph on the model's
   position-limit ceiling; paper author names corrected in Further
   reading.
9. **README.md** — reference-results table replaced with the validated
   run (hardware + versions labeled), original reference run kept and
   marked as pre-validation history with its YaRN inconsistency noted;
   "one distinction" section updated (3.05x, layer-coverage and
   model-ceiling caveats); credits author names corrected ("Hanov &
   Zadeh" → "Hadian & Mirrokni", per arXiv:2504.19874).
10. **docs/cuda.md** — new section "Which layers actually get compressed"
    (boundary protection, union semantics, 4.34x-vs-3.16x arithmetic);
    gotchas updated: WSL2 UVA/pin-memory, torchcodec, FlashInfer-sampler
    JIT, Blackwell marked verified-working with the pin, attention
    backend section rewritten for 0.25.0 (dedicated TURBOQUANT backend +
    expected FA2 downgrade warning; #40094 workaround kept for old
    versions only); "healthy run" numbers replaced with measured values;
    PR-shipping note (v0.20.0).
11. **docs/maintainer-notes.md** — validation-status preamble; inline
    `RESOLVED` annotations under items 1–5, 10, 11 with the measured
    outcomes; items 6–9 explicitly marked not-yet-validated.
12. **VALIDATION_REPORT.md** — this file.

Added 2026-07-13 after the M4 pass (fixes for the five findings of the
independent Mac agent run):

13. **scripts/verify.py** — llama.cpp probe passes `-lv 4` (KV lines are
    hidden at default verbosity on current builds — this is what broke
    quickstart on the Mac); KV patterns regrouped into priority-ordered
    categories with first-match-wins summation (the old flat sum
    double-counted the "KV self size" total plus its same-line K/V
    components — displayed MiB was exactly 2× reality).
14. **niah/protocol.py** — jitter seed switched from Python's salted
    builtin `hash()` to `zlib.crc32`. *Why:* `hash()` randomizes per
    process, so the baseline and compressed benchmark invocations
    silently received different haystack documents — the docstring's
    reproducibility claim was false, weakening the A/B pairing. (Trial
    *documents* change relative to earlier runs; retrieval results were
    60/60 on both protocols.)
15. **scripts/demo.py** — per-trial rate relabeled "tok/s end-to-end"
    with one decimal (it printed "0 tok/s" on the M4's 32-second
    requests) and a comment pointing at the real decode probe.
16. **quickstart.sh** — enforces Python ≥ 3.10 with a friendly message.
    *Why:* macOS's system python3 is 3.9, which pairs with NumPy 2.x to
    spew spurious warnings through the CPU demo; the CUDA path needs
    ≥3.10 regardless.
17. **requirements-base.txt** — comment documenting the Python floor.
18. **docs/apple-silicon.md** — new gotcha for the log-verbosity
    behavior; model-resolution gotcha updated with the confirmed build
    9960 result.
19. **docs/maintainer-notes.md** — items 6–8 annotated RESOLVED with M4
    measurements; status preamble updated.

Added 2026-07-16 after a third-pass static review (independent LLM audit
of commit `c78b3f2`; see §9):

20. **scripts/verify.py** — llama.cpp probe stdout is now read on a
    background thread through a queue, so `--startup-timeout` actually
    fires. *Why:* the old `readline()` loop only checked the deadline
    between newline-terminated lines; a server stalling silently (or
    emitting `\r`-only download progress) blocked indefinitely.
21. **scripts/verify.py** — KV-size parsing extracted into
    `_extract_kv_mib()` (pure function over log lines) so the
    category-priority logic is unit-testable; wrong `vllm>=0.19.1` in the
    rejected-dtype error message corrected to "first shipped in 0.20.0".
22. **quickstart.sh** — recreates a pre-existing `.venv` whose
    interpreter is older than 3.10 (the version gate previously checked
    only the system `python3`, so venvs created before the gate existed
    were silently reused); hard-fails with the server log tail if
    llama-server never passes its health check (the wait loop previously
    fell through to the demo after 120 failed tries).
23. **niah/__init__.py** — explicit `__all__` (lint-clean re-exports).
24. **tests/ + .github/workflows/ci.yml** — regression suite (prompt
    determinism across PYTHONHASHSEED values, llama.cpp log-fixture
    parsing incl. the double-count case, silent-server timeout,
    quickstart version-gate rejection) and CI running the tests, ruff,
    `bash -n`, and the full CPU quickstart path on Python 3.10 and 3.12.
    *Why:* three separate validation passes had hand-built the same
    throwaway checks; they are now permanent.

## 6. Docs claims contradicted by measured reality

Fixed (unambiguous):

- "0.19.1 is the first release with the backend" — false; 0.20.0 is
  (requirements-cuda.txt, docs/cuda.md).
- "288 KiB per token" — arithmetic slip; 144 KiB (cpu_demo.py, LEARN.md).
- "Max context ~45K → ~128K (2.86x)" presented unconditionally — as
  shipped, both conditions cap at the model's 40,960 limit; the expansion
  requires a YaRN override (README, docs/cuda.md, LEARN.md).
- Issue #40094 TRITON_ATTN workaround presented as the expected path —
  obsolete on the pinned version (docs/cuda.md).
- Paper credited to "Zandieh, Daliri, Hanov & Zadeh" — actual authors
  Zandieh, Daliri, Hadian, Mirrokni (README, LEARN.md).
- Maintainer note #11's "small HTTP/engine overhead" — the overhead is
  the entire prefill; the number was never a decode rate (benchmark.py,
  maintainer-notes annotation).

Verified accurate (no change needed): the four-preset table and its
ratio/PPL numbers (match vLLM's docs); the QJL-omitted story (verbatim in
vLLM's own source docstring); the llama.cpp history in LEARN.md §7
(PR #21089 closed unmerged 2026-06-02; PR #21038 rotation merged
2026-04-01); PR #38479 author and merge date; the vLLM blog's
FP8-first/avoid-k3v4_nc guidance.

## 7. Remaining risks for publishing

1. **Apple Silicon path: closed** (see §§8, 10) — the fixed flow ran
   end-to-end on the M4 and the full three-condition Mac benchmark is
   done at 180 paired trials per condition. Only the optional
   TheTom-fork exploration (maintainer note 9) remains untested, by
   choice.
2. **The vLLM environment is fragile across versions.** Three of the
   four startup blockers found here are vLLM/dependency packaging issues
   (torchcodec, UVA-on-WSL2, FlashInfer JIT) that may appear, disappear,
   or mutate in other releases; the pin comment says "see
   maintainer-notes before bumping" and that advice is now load-bearing.
3. **Boundary protection is upstream policy.** If a future vLLM makes
   n configurable (or changes n=2), the measured 3.16x and the
   layer-coverage doc section shift; the numbers are correct only for
   the pinned version.
4. **Decode-speed probe granularity.** The probe is one paired
   measurement per context per run (no reps); run-to-run variance of a
   few tok/s is expected. Fine for the A/B story; don't quote single
   tok/s digits as precise.
5. **Windows desktop VRAM pressure.** ~1 GB of ambient VRAM use by the
   host desktop was present during all measurements; a cleaner headless
   box would shift capacities slightly upward. (Nothing was closed
   during this pass.)
6. **The original reference run's provenance** (whose numbers seeded the
   README) remains unknown — its context row implies an unrecorded YaRN
   override. The README now says this explicitly; if the original run's
   notes surface, reconcile.

## 8. Second-pass validation (Mac mini M4, 2026-07-13)

An independent agent run (OpenAI Codex on the owner's Mac mini M4,
16 GB, macOS 15.7.4) cloned the published repo at commit `ab9bed8`,
executed the Apple Silicon path, and cross-validated the CPU demo. Key
outcomes:

- **CPU demo replicated**: 98.6% → 82.8% naive → 98.2% rotated, matching
  the CUDA-machine run digit-for-digit.
- **KV math independently confirmed**: f16 KV at 8K context measured
  1,152 MiB — exactly the corrected 144 KiB/token, on different
  hardware and a different inference engine.
- **Docs ratios confirmed**: q8_0 1.88× and q4_0 3.56× vs the claimed
  ~1.9× and ~3.6×.
- **Five genuine defects found** (all fixed, §5 items 13–17): the
  quickstart-breaking log-verbosity change, the 2× KV MiB
  double-count, the non-reproducible `hash()` jitter (also affects the
  CUDA benchmark's trial pairing), the mislabeled demo "decode" rate,
  and the Python 3.9/NumPy 2 warning storm.
- **Still open**: the full Mac A/B benchmark (`mac-f16-kv` vs
  `mac-q4_0-kv` labels) and an explicit `<think>` grep of raw outputs;
  the optional TheTom-fork path (item 9).

## 9. Third-pass review (static audit, 2026-07-16)

An independent LLM audit of commit `c78b3f2` (no GPU; static review +
CPU-level tests) confirmed the second-pass fixes and found six further
issues, all verified against the code and addressed (§5 items 20–24):
an ineffective `--startup-timeout` (blocking `readline()`), the Python
floor not applying to pre-existing venvs, the mac health-check loop
falling through on failure, a stale `vllm>=0.19.1` error message, this
report's sections being out of order (fixed by this edit), and the
absence of any regression tests — now a `tests/` suite plus CI.

## 10. Publication evidence run (2026-07-18, both machines, code frozen at fb9f13c)

Purpose: the single statistically thin claim (the Mac q4_0 quality drop,
56/60 vs 60/60, Fisher p ≈ 0.06) needed more paired trials, and all
timing claims needed spread estimates. Design: expand each condition to
**180 paired trials** via `--reps 6` (new deterministic documents,
identical across conditions; reps 0–1 re-execute the earlier 60-trial
documents as an embedded determinism check), plus 3 independent
decode-probe pairs per context per condition, plus a post-hoc replay of
the four originally failing prompts capturing raw server responses.

### RTX 5080 / vLLM 0.25.0 (Qwen3-4B BF16)

| condition | retrieval | decode 8K (median of 3 [range]) | decode 16K | KV capacity ratio |
|---|---|---|---|---|
| baseline | 180/180 | 86.1 [82.2–112.0] | 76.7 [66.7–77.1] | — |
| turboquant_k3v4_nc | **180/180 ×2 runs** | 61.2 [59.3–72.4] | 45.1 [45.0–45.5] | 3.16x |
| turboquant_4bit_nc | 180/180 | 73.6 [69.5–89.7] | 61.0 [61.0–62.1] | **2.91x** (verify PASS; matches slot arithmetic 3.82x/layer blended over 32/36 layers) |

- **Determinism**: the k3v4_nc condition was run twice end-to-end;
  all 180 paired trials produced **byte-identical response text**.
- **Preset guidance now measured**: `4bit_nc` delivers 92% of k3v4's
  capacity at roughly half its decode cost (−20% vs −41% at 16K), on
  top of its far smaller documented perplexity risk.
- **Transient disclosed**: one end-of-session probe after the first
  k3v4 180-trial run read 20/19 tok/s (2–3x slow). It did not reproduce
  in a 60-generation same-session diagnostic (58.7/41.1 tok/s, no clock
  throttling, 68 °C) nor in the full 180-trial replication (59/46).
  Treated as a one-off host-side transient; excluded from medians.
- CUDA determinism vs the *original* 60-trial runs is not checkable —
  those predate the crc32 jitter fix and used different documents.

### Mac mini M4 16 GB / llama.cpp b9960 (Qwen3-4B Q4_K_M, run by an independent agent)

| condition | strict retrieval | think-artifact trials | decode 8K/16K (median of 3) | prefill vs f16 | KV @8K |
|---|---|---|---|---|---|
| f16 KV | **180/180** | 0 | 26.3 / 19.8 | — | 1,152 MiB |
| q8_0 KV | **180/180** | 0 | 25.7 / 20.1 | −20% / −29% | 612 MiB (1.88x) |
| q4_0 KV | **165/180** (91.7%, Wilson CI 86.7–94.9%) | **22** (15 empty responses + 7 anomalous hits) | 25.2 / 19.5 | −17% / −25% | 324 MiB (3.56x) |

- **Paired significance**: q4_0 vs f16 on identical documents = 15
  discordant pairs, all in one direction → exact McNemar p ≈ 6×10⁻⁵.
  The run-1 ambiguity is resolved: the effect is real. Failure rate on
  the 120 brand-new documents (9.2%) matches the original 60 (6.7%).
- **Failure classification (the key finding): not retrieval loss.**
  Replaying the four originally failing prompts 13× each per condition:
  under q4_0, **52/52 replays produced the exact needle — inside the
  server's `reasoning_content` field with empty `content`**
  (finish_reason "stop"; identical with and without prompt caching).
  Under f16: 52/52 clean answers in `content`, no reasoning field. The
  model's memory of the document is intact; what q4_0 degrades is
  **`/no_think` instruction discipline** — the model re-enters
  thinking-mode formatting and llama-server's parser routes the answer
  to the reasoning channel. The benchmark's strict scoring (answer must
  appear in the answer channel) correctly reports this as task failure,
  but it must not be quoted as memory corruption.
- Two token-level artifacts under q4_0 among scored hits:
  `"ainment\n\nLANTERN-2612"` (stray fragment) and `"DYNAMo-1572"`
  (case-flipped character; scored as a hit by case-insensitive match).
- **Determinism on Metal**: reps 0–1 outcomes are identical to the
  earlier 60-trial runs — same hits, same failures, same `</think>`
  fragment strings — across separate server processes and days.
- **q8_0 is indistinguishable from f16** on every measured axis while
  halving KV memory; its only cost is prefill (slightly *worse* than
  q4_0's — more quantized bytes written/read at store time).
- Cost-profile contrast across stacks, now with spreads: on CUDA,
  TurboQuant costs decode (−20…−41%) and leaves prefill alone; on
  Metal, quantized KV costs prefill (−17…−29%) and leaves decode alone.

Run manifests: 5080 — vllm 0.25.0/torch 2.11.0+cu130, ambient desktop
VRAM ~1.2 GB, nothing closed. M4 — macOS 15.7.4, llama-server b9960
(a935fbffe), 2026-07-18 09:35–19:41 UTC, no crashes/sleep/throttling;
one pre-benchmark detached server launch was cleaned up before any
trial ran. Raw result JSONs live in each machine's `results/`
(gitignored by design).

## 11. Small-card settings (2026-12-28, RTX 5080 only)

Purpose: make every script step fit an NVIDIA card with 8 GB. Sections
1–10 stay as the record for the full-size model (`Qwen/Qwen3-4B`, BF16)
on a share of a 16 GB card. This section covers the defaults that
replaced it:

- the model's 4-bit build, `Qwen/Qwen3-4B-AWQ` (Qwen's own upload,
  Apache-2.0, a 2.5 GiB download, 2.5 GiB on the GPU against 7.56);
- a fixed 1.75 GiB KV cache (`kv_cache_memory_bytes`), with 0.50 as
  `gpu_memory_utilization` for vLLM's free-memory check at start;
- 2,048-token chunks (`max_num_batched_tokens`), which is what
  `vllm serve` uses by default;
- `turboquant_4bit_nc` in `quickstart.sh`.

**Limits of this evidence.** Everything here ran on the RTX 5080
(15.92 GiB, WSL2 Ubuntu 22.04, vLLM 0.25.0). No 8 GB card has run it.
"Peak" is GPU memory in use above what the Windows desktop held before
the step (0.85 GiB), sampled every 250 ms with `nvidia-smi`. An 8 GB
card has 8.0 GiB in total, so a 5.8 GiB peak leaves it 2.2 GiB for the
desktop.

### Capacity

With the fixed cache the counts do not depend on the card:

| cache | tokens in 1.75 GiB | ratio |
|---|---|---|
| baseline | 12,736 | — |
| turboquant_4bit_nc | 37,056 | 2.91x |
| turboquant_k3v4_nc | 40,320 | 3.17x |

`--gpu-mem-util 0.85` goes back to a share of the card. On the 5080
that gives 75,344 baseline and 238,432 `turboquant_k3v4_nc` tokens with
the 4-bit model (3.16x).

### The reader's steps, on the branch code

One run per step, code at `bcc2906` (the long-text step and the
`turboquant_k3v4_nc` benchmark at `f62533d`), every step
exit 0:

| step | result | peak |
|---|---|---|
| `./quickstart.sh` | PASS 2.91x, needles 5/5, 110 s | 5.70 GiB |
| `hide_needle.py` (10,000 tokens) | PURPLE-OTTER-42 in both runs | 5.37 GiB |
| `hide_needle.py --doc-tokens 25000` | baseline: does not fit (needs 27,296, holds 12,736; since 2026-12-29 the script reports the exact need, 25,120); TurboQuant: PURPLE-OTTER-42 | 5.37 GiB |
| `hide_needle.py`, Mr. Bennet's key, question ends "Reply in one short sentence." | right in both runs | 5.37 GiB |
| `verify.py --cache-dtype turboquant_4bit_nc` | PASS 2.91x | 5.36 GiB |
| `verify.py` (default `turboquant_k3v4_nc`) | PASS 3.17x | 5.41 GiB |
| `benchmark.py` defaults, baseline | 30/30, decode 172.0 tok/s at 8K | 5.63 GiB |
| `benchmark.py` defaults, `turboquant_4bit_nc` | 30/30, decode 129.5 tok/s at 8K | 5.68 GiB |
| `benchmark.py` defaults, `turboquant_k3v4_nc` | 30/30, decode 94.9 tok/s at 8K | 5.75 GiB |
| `vllm serve` with the fixed cache, first and second start | 37,056 tokens both times; chat reply; password found over HTTP in 10,000 and 25,000-token texts | 5.74 and 5.76 GiB |
| `download_model.py` into an empty folder, then `verify.py` from it offline | 2.5 GiB in 52 s; PASS 2.91x | 5.37 GiB |

The server command:

```bash
vllm serve Qwen/Qwen3-4B-AWQ --kv-cache-dtype turboquant_4bit_nc \
  --max-model-len 32768 --kv-cache-memory-bytes 1879048192 \
  --gpu-memory-utilization 0.50 \
  --enable-auto-tool-choice --tool-call-parser hermes
```

### Retrieval and decode speed (180 paired trials, as in §10)

`python scripts/benchmark.py --backend vllm --model Qwen/Qwen3-4B-AWQ
--gpu-mem-util 0.85 --reps 6 --max-model-len 20000 --contexts 8192 16384
--label ...`, once per condition. One decode probe per context (§10
used the median of three).

| condition | retrieval | decode 8K | decode 16K |
|---|---|---|---|
| baseline | 180/180 | 172.3 | 144.4 |
| turboquant_4bit_nc | 179/180 | 119.3 | 92.4 |
| turboquant_k3v4_nc | 178/180 | 95.2 | 62.5 |

The same three conditions with 2,048-token chunks, the chunk size of the
fixed-cache default (the same command plus `--extra-engine-kwargs
'{"max_num_batched_tokens": 2048}'`):

| condition | retrieval | decode 8K | decode 16K |
|---|---|---|---|
| baseline | 180/180 | 172.1 | 144.5 |
| turboquant_4bit_nc | 179/180 | 131.0 | 97.7 |
| turboquant_k3v4_nc | 177/180 | 95.5 | 62.6 |

- **Every miss is the same slip:** the model wrote `TAMERIND-2375` for
  `TAMARIND-2375`. The full-size model scored 180/180 on all three
  conditions (§10). So with 4-bit weights and a compressed cache, one
  letter of one code goes wrong about once in 100 to 200 tries.
- **The 4-bit model decodes about twice as fast** as the full-size one
  (172 against 86 tok/s at 8K, baseline).
- **Why `quickstart.sh` moved to `turboquant_4bit_nc`:** in the
  five-needle demo with 2,048-token chunks, `turboquant_k3v4_nc` scored
  4 of 5 in 5 of 6 runs (the same slip) and `turboquant_4bit_nc` scored
  5 of 5 in all 6.
- The two-context command from the header of `benchmark.py`, run on the
  branch code (`1244e40`) with 60 trials per condition: baseline 60/60, 169 and
  142 tok/s; `turboquant_4bit_nc` 60/60, 128 and 96 tok/s.

### Other findings

- **A long text shows what the room is for.** A 25,000-token text is
  refused by the baseline cache (12,736 tokens) and read with
  `turboquant_4bit_nc` (37,056). This is the new second step of the
  tutorial's needle chapter.
- **Question wording.** With the 4-bit model, "Where does Mr. Bennet
  keep his spare key?" was answered at 5,000 and 25,000 tokens and not
  at 10,000 or 16,000: the model commented on the text instead. With
  "Reply in one short sentence." added, it answered at every size.
- **Chunk size moves the peak.** With the `LLM` class's default of
  8,192 tokens per step, the five-needle demo peaked 1.1 GiB higher.
- **System memory.** With the process group held to 7.4 GiB and to
  3.6 GiB of RAM (`systemd-run --user --scope -p MemoryMax=...`), every
  step still passed with no slowdown. Peak use was 2.3 to 3.9 GiB.
- **A 1 GiB cache** gives 7,280 and 21,152 tokens and peaks of 4.6 to
  5.0 GiB. It was not adopted; it is the starting point if 6 GB cards
  are ever targeted.

### Repeating the full-size run of sections 1–10

`--model Qwen/Qwen3-4B --gpu-mem-util 0.9` selects the July
configuration on a 16 GB card. For `benchmark.py` add
`--max-model-len 20000 --contexts 8192 16384`. Checked on the branch
code at 0.85: `python scripts/verify.py --backend vllm --model
Qwen/Qwen3-4B --gpu-mem-util 0.85` reported 38,544 and 121,984
tokens (3.16x), the counts of the July run (§3, Q2). A share of the card
changes nothing else in the engine settings: the 2,048-token chunks
belong to the fixed-cache default only.

### Not measured

- A real 8 GB card, and what Windows does when a card is full.
- Laptops, RTX 20-series cards, and 6 GB cards.
- Open WebUI itself on a small card (the server was tested over HTTP).

## 12. Apple Silicon with vllm-metal (2026-12-28 and 2026-12-29, Mac mini M4)

Purpose: a TurboQuant path for Mac readers. Sections 8 and 10 cover
llama.cpp on the same Mac, and llama.cpp has no TurboQuant cache types.
vLLM's Apple Silicon project, vllm-metal, has one.
`docs/apple-silicon.md` is the reader's page for it.

**Who ran what.** An independent agent ran three sessions on the Mac
from written test pages: 2026-12-28, 2026-12-29 after a restart, and
later on 2026-12-29 after a second restart. This repo's scripts were not
used: the servers were started with `vllm serve` and queried with the
client that is now `scripts/needle_http.py`. The reports of the second
and third sessions were checked against their own raw files (server
logs, client outputs, memory readings); every table cell, time and
reading was recomputed and none differed. The raw files are kept outside
this repo.

**Environment.** Mac mini M4, 16 GiB unified memory, macOS 27.3
(26C62). `vllm-metal 0.36.0.dev20261229004255`, `vLLM 0.36.0+cpu`,
`mlx 0.32.5`. Model `mlx-community/Qwen3-4B-4bit` (revision `4dcb3d1`).
Every server: `--kv-cache-memory-bytes 2147483648
--max-num-batched-tokens 2048` unless a row says otherwise. Normal
servers: `--max-model-len 12288`. TurboQuant servers:
`--max-model-len 32768 --additional-config
'{"turboquant":true,"k_quant":"q8_0","v_quant":"q3_0"}'`.

**Limits of this evidence.** One Mac, one development build, and single
runs for every time. The archive of the second session holds no saved
`pip show` output. The third session saved it for its own new
environment and for the environment of the first two sessions: both
report `0.36.0.dev20261229004255`.

### Capacity

| KV cache | normal | 8-bit keys, 3-bit values | 8-bit keys, 4-bit values |
|---|---|---|---|
| 2 GiB | 14,560 | 37,280 (2.56x) | 34,512 (2.37x) |
| 4 GiB | 29,120 | 74,560 (2.56x) | 69,040 (2.37x) |

Read from the engine's `CPU KV cache size` line (2026-12-28). The 2 GiB
counts for normal and 3-bit values were printed again in all 13 starts
of 2026-12-29. The 4 GiB row is from startup checks only.

### Retrieval and waits

One hidden sentence at 50% depth in the first N tokens of *Pride and
Prejudice*. "First word" is seconds from sending the request to the
first piece of the answer.

2026-12-28, three requests per server in this order, prefix caching on:

| server | 10,000, password | 25,000, password | 10,000, spare key |
|---|---|---|---|
| normal | found, 37.0 s | HTTP 400 | found, 21.9 s |
| 3-bit values | found, 122.6 s | found, 652.9 s | found, 86.7 s |
| 4-bit values | found, 121.3 s | found, 639.2 s | found, 84.9 s |

2026-12-29, a newly started server for each request, 3-bit values
unless noted:

| run | batch limit | N | result | first word |
|---|---|---|---|---|
| t0 | 2,048 | 10,000 | found | 118.4 s |
| t1 | 2,048 | 16,000 | found | 284.6 s |
| t2 (normal server) | 2,048 | 16,000 | HTTP 400 | — |
| t3 | 4,096 | 10,000 | found | 119.0 s |
| t4 | 8,192 | 10,000 | found | 120.1 s |

12 of 12 accepted requests in these two sessions returned the right
answer. Both refusals name the request limit of 12,288 ("your prompt contains at least 12289
input tokens"); they are not a measurement of a full cache. Reading
time with TurboQuant grew faster than the text: 1.6 times the tokens
took 2.4 times as long (t0 to t1).

### Starts that failed

vllm-metal tests a 512 MiB sample of the cache at every start ("KV
commit probe"). On 2026-12-28, with the Mac at 53 to 57% free memory,
seven starts failed this test: five with the 2 GiB cache and two with a
4 GiB cache. The first one ended with:

```text
ValueError: KV commit probe: the machine paged memory out while testing --kv-cache-memory-bytes=2147483648 (2.15GB). Refusing to silently shrink an explicit budget. Lower that value, or free memory before retrying. forced 512 MiB resident in 0.09s: available 2.8->3.0 GiB, compressed +448 MiB, swap out +0 MiB
```

Those seven had 2.5 to 2.8 GiB available and saw 180 to 448 MiB
compressed. Ten later starts that day passed after another benchmark
had moved about 6 GB of other memory to swap. On 2026-12-29, 11 minutes
after a restart, nine of nine starts passed at 75 to 82% free (4.5 to
5.6 GiB available), two of them with Safari (10 tabs) and Mail open.
Five of the nine still saw 238 to 439 MiB compressed. After a second
restart that day, four of four starts passed at 75 to 84% free (4.4 to
5.9 GiB available). The first of them, which also downloaded the model,
saw 359 MiB compressed.

The rule, read in `vllm_metal/v1/cache_policy.py` on `main` at
`3a89612`: if the sample moves more than one eighth of its size into
the compressor or swap, the cache must fit in the memory that was
available before the sample, less a reserve (1.07 GB on this Mac). A
2 GiB cache then needs about 3 GiB available. With
`VLLM_METAL_TQ_PREFILL=1` the work area of that setting (256 MiB on this
Mac) is held back as well, which makes it about 3.3 GiB.

### Memory

2026-12-29: free memory fell from 62 to 64% at ready to 41 to 44% after
each TurboQuant request, the same for 10,000 and 16,000 tokens, and
stayed at 62% after the refused request. The swap-out counter stayed at
zero through all nine runs. The third session: 61 to 63% at ready, 44
to 46% after each TurboQuant request and 40% after the normal 10,000-token
request, with the swap-out counter at zero through all four servers.
2026-12-28: no new swap writes during the runs that passed, with about
6 GB of older swap still allocated.

### Walkthrough of the reader's page (2026-12-29, third session)

The agent followed `docs/apple-silicon.md` at commit `3a18d13` from a
restart: a new install at the default folder `~/.venv-vllm-metal`, a
new model download, one server per cache, the 10,000-token request
first and the 16,000-token request second. Two more servers followed
with `VLLM_METAL_TQ_PREFILL=1` in front of the TurboQuant command, one
request each.

| server | `VLLM_METAL_TQ_PREFILL` | start | tokens that fit | N | result | first word |
|---|---|---|---|---|---|---|
| normal | not set | 93.2 s, with the model download | 14,560 | 10,000 | found | 36.7 s |
| | | | | 16,000 | HTTP 400 | — |
| q3 | not set | 17.7 s | 37,280 | 10,000 | found | 116.6 s |
| | | | | 16,000 | found | 242.8 s |
| s0 | 1 | 17.6 s | 37,280 | 10,000 | found | 37.0 s |
| s1 | 1 | 17.2 s | 37,280 | 16,000 | found | 71.8 s |

5 of 5 accepted requests returned the right answer, which makes 17 of
17 over the three sessions.

**The page against the Mac.** Both server commands ran as the page
gives them. Every log line and client line that the page quotes
appeared as quoted, apart from the times. The installer exited 0 after
26.0 s and printed 246 `Fixing invalid version specifier` warnings.
Three statements of the page did not hold and were corrected:

1. "The installer always takes the newest development build, so yours
   will be newer." The new install got the same build.
2. "It prints four lines, then nothing until the answer comes." The
   first run printed a download line for the book before those four.
3. The 16,000-token example showed 284.6 s, which was measured on a
   newly started server. In the page's order, after the 10,000-token
   request on the same server, it took 242.8 s. The server's log showed
   a prefix cache hit rate of 19.6% during that request, about 5,100 of
   the 26,076 prompt tokens of the two requests.

**The setting.** With `VLLM_METAL_TQ_PREFILL=1` the logs of s0 and s1
show `TurboQuant prefill: reserving 256.00 MiB within the Metal memory
budget before KV sizing` and `Metal: bounded TurboQuant prefill lane
active.`, and the line `TurboQuant prefill stays compressed without NAX`
is gone. The `KV commit probe` line ends with "and 0.27 GB the engine
holds later". The cache line is unchanged at 37,280 tokens.

| N | not set | 1 | ratio |
|---|---|---|---|
| 10,000 | 116.6 s (q3, same session) | 37.0 s (s0) | 3.2x |
| 16,000 | 284.6 s (t1, new server, second session) | 71.8 s (s1) | 4.0x |

At 10,000 tokens the time with the setting is within 1% of the normal
cache's (36.7 s). These are single runs. s0 and s1 each ran on a newly started
server, so a second request on the same server with the setting on was
not timed. The test page asked for control runs without the setting
only if the build had changed; it had not. vllm-metal's `docs/turboquant.md`
(`main` at `3a89612`) says the setting decodes the cache pages a step
needs into a temporary work area and uses the existing attention
kernel, lists tests on an M5 Pro, an M3 Air and an M1 Pro, and says
more hardware has to be tested before M1 to M4 get it by default.

### Not measured

- Any other Mac, any other build, and the stable Homebrew install.
- A Mac under heavier load than Safari with 10 tabs and Mail.
- `VLLM_METAL_TQ_PREFILL=1` beyond the two requests above: a text
  over 16,000 tokens, 4-bit values, a second request on the same server.
- The install on a Mac without `uv`. This Mac already had it.
- Quality beyond one hidden sentence. The 180-trial protocol of
  sections 10 and 11 has not run on this path.
- This repo's `verify.py`, `demo.py`, `benchmark.py` and the two shell
  scripts on this path. They still run llama.cpp on a Mac.
