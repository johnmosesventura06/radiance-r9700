# radiance-r9700

A fork of [radiance](https://codeberg.org/StillDeadcode/radiance) (an inference server for AMD GPUs,
by Deadcode, Apache-2.0), based on upstream 2.4.1, tuned for one machine: two AMD Radeon AI PRO R9700 cards (RDNA4, `gfx1201`,
32 GB each) serving one model at a time with tensor parallelism over both (TP 2). One build serves
three "lanes", picked by a config file:

| Lane | Model | Container | Decode (real text) | Prefill |
|---|---|---|---|---|
| `deepseek-v41-iq2` | DeepSeek-V4.1-Flash, every routed expert IQ2_XXS, DSpark block drafter | 275 GB, converted here | 54.7-55.0 tok/s (49 after a 32K-token tool-calling session) | ~2,200 tok/s at a 24K prompt, ~1,900 tok/s at 48K |
| `flashnext-iqr` | Qwen3.8-Flash-Next, IQR-V4 (4-bit experts, int8 trunk), MTP, vision | 113 GiB, upstream's | 311-320 tok/s | ~7,600 tok/s at 3K |
| `heretic-q8` | Qwen3.8-Flash-Next-heretic-2, every routed expert int8, MTP, vision | 169 GiB, converted here | 130-137 tok/s | ~1,300 tok/s at 3K |

All three run with a 512K-token context. "Real text" is `scripts/bench/realtext.py`: three chat
requests of ~600 new tokens each, thinking off, greedy, client-side timing over the streamed tokens.
Prefill numbers are prompt tokens divided by time to first token (`scripts/bench/bench-3k.py` at 3K).
The DeepSeek lane's second decode figure is the same kind of measurement taken right after a 32K-token
session with a tool call, which is how the lane is used.

Everything upstream radiance does still works; its README is kept as
[`README.upstream.md`](README.upstream.md). This page only covers what this fork adds.

## Radiance 2.4.1

The fork now sits on upstream 2.4.1 (it was on 2.3.0); the changes below were ported unchanged. The
prefill gains of this move come from upstream's 2.4 work, not from the fork: Flash-Next at 3K
6,546 -> ~7,640 tok/s, DeepSeek at a 23.6K prompt 2,023 -> 2,215 tok/s and at 48K 1,841 -> 1,928.
Flash-Next and DeepSeek give greedy output identical to the 2.3.0-based build. The int8 lane with the
CPU tail is identical from boot to boot on 2.4.1 but not to the 2.3.0 build. A KV journal written by an
earlier build starts over, since its fingerprint names the binary. The numbers in the sections below
were measured on the 2.3.0-based build unless they say otherwise.

## The machine

- CPU: AMD Ryzen 9 9950X (16 cores). RAM: 128 GB DDR5 (measured 55 GB/s copy).
- GPUs: 2x Radeon AI PRO R9700, 32 GB, each on PCIe Gen5 x8 under its own root port (about 26-29 GB/s
  to host memory per card in practice), Resizable BAR on.
- Storage: a PCIe Gen5 NVMe for the model containers (11-13 GB/s reads); a second NVMe for the KV journal.
- Software: Linux 7.0, the in-tree `amdgpu` driver, ROCm from TheRock SDK wheels 7.14 (clang 23).

## Models

- DeepSeek-V4.1-Flash: the official release `deepseek-ai/DeepSeek-V4.1-Flash-1017` (bf16/fp8/MXFP4,
  ~510 GB), converted with `data/recipes/deepseek41-iq2xxs-d2.recipe`. IQ2_XXS needs an importance
  matrix; the one that ships with `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` was used for the trunk, and
  `scripts/make-drafter-imatrix.py` adds proxy entries for the drafter. The DSpark drafter is part of
  the release (its MTP stages); its confidence head is folded into a side file by
  `scripts/make-dspark-conf.py`.
- Qwen3.8-Flash-Next IQR-V4: upstream's container, `StillDeadcode/qwen3.8-next-flash-iqr-v4` on Hugging Face.
- Heretic-2: the bf16 checkpoint `trohrbaugh/Qwen3.8-Flash-Next-heretic-2`, converted with
  `data/recipes/qwen38-flash-next-heretic2-i8x.recipe` reusing every weight it did not edit from the
  IQR-V4 container (`scripts/convert-heretic-q8.sh`, CPU only, ~30 min).

## What this fork adds

The numbers are decode tok/s on the same machine unless stated, before -> after. Each was measured on
fresh boots, and every change that should not alter the output was checked to give greedy output
identical to the run without it.

### DeepSeek-V4.1-Flash (a 275 GB container on 64 GB of VRAM)

The model's routed experts do not fit the two cards. They are placed in three tiers: VRAM, a pinned
host-memory pool the cards read in place over PCIe, and the model file on NVMe.

- **Expert file tier for GGUF-block experts.** Experts that fit neither VRAM nor the host pool are read
  from the container at the layer that routes them and repacked into the kernel's block layout as they
  are read. Without it the stock engine refused these experts, so the model could not start.
- **Relay thread pool.** The repacking of one read window runs on worker threads while the next window
  is read: read + repack 5.6 -> 11.1-11.7 GB/s (the drive alone reads 11.9-13.7).
- **Routing counts kept persistent.** The per-layer counts of routed experts lived in recycled scratch
  memory, so the file tier read whole layers. Reading only the routed experts: 0.24 -> 8.2 tok/s, and
  NVMe reads ~45 -> 0.3-0.4 GB per token.
- **Recorded passes with the file stager.** Decode passes are recorded and replayed (fewer host
  launches) even when the stager's hooks run inside them: 12.3 -> 12.9.
- **Split reads.** A decode-sized file read is split into 4 MiB reads and ~1 MiB repack jobs across the
  pool: 12.9 -> 13.3; one expert miss 3.0 -> 2.6 ms.
- **Chained launches** for the DeepSeek-V4.1 decode kernels (elementwise, GGUF MoE GEMMs, sparse
  attention): dependent kernels start without waiting for the packet processor's barrier: 13.3 -> 13.4-13.6.
- **IQ2_XXS container.** Every routed trunk expert at IQ2_XXS instead of IQ3_XXS: the container drops to
  ~275-285 GB and more experts fit the faster tiers: 13.5 -> 28.8, NVMe reads 0.01 GB per token.
- **Host spin, early shared expert, compressor rows.** A host wait polls its signal for a while before
  it sleeps in the driver (`RADIANCE_HOST_SPIN_US`); the shared expert runs while the host is busy with
  the routed experts' reads (`RADIANCE_DS41_SH_EARLY`); the attention compressor's tail runs only over
  the rows it needs (`RADIANCE_DS41_COMP_ROWS`): 28.3 -> 31.0-31.4.
- **Prefill: long chunks, arena lending, prefill staging.** SwiGLU kernels handle more than 65,535 rows,
  so prefill chunks can be long; the activation arena, idle at decode, is lent to the expert cache and
  taken back for a prefill (`RADIANCE_ARENA_QUIET` makes the loan regrow right after the prompt);
  pooled experts are copied to the card a few layers ahead of a prefill step
  (`RADIANCE_STAGE_DISK_TIER`). Prefill at a 21.7K prompt 369 -> 1,260-1,320 tok/s; the arena loan alone
  +16% decode (28.3 -> 32.8); with 8K chunks the lane decoded 37.4.
- **DSpark drafting with a confidence window** (`--draft-confidence`). The release's block drafter
  proposes up to 5 tokens a step. Its confidence head, calibrated against the tokens actually emitted,
  decides how many of them a step verifies: the width with the most expected tokens per millisecond,
  from measured step times per width. The drafter's own experts are converted to IQ2_XXS so they sit
  in VRAM. 37.4 -> 41.3-41.7, then 44.4-45.2 with the arena loan kept under drafting
  (`RADIANCE_DS41_DRAFT_LEVELS`); acceptance 0.80-0.82.
- **Host pool sized to empty the NVMe tier.** The host KV tier was cut to one session (1.75 GiB) and the
  expert pool grown to 104 GiB, until no expert is read from the NVMe at decode: 44.9 -> 50.1-51.2.
  Prefill at a 23.6K prompt 2,023 tok/s.
- **Drafting always on.** Step prices for the window come only from true decode steps (no prefill
  chunks, no warm-up), the one-row price only from its own samples, and the drafter never switches
  itself off (`RADIANCE_DRAFT_HEAD_GATE=1` restores the old gate). After a 32K-token tool-calling
  session the lane had dropped to 37.5 (the drafting-off speed); with the fix it holds 49.2.
- **KV journal** (all lanes, below): a 324K-token conversation returns in 4.8 s after it was parked and
  5.3 s after a restart (319,488 tokens read from disk), against 246 s to prefill it cold.
- **Chat template.** The jinja engine gained Python's `dict(mapping, **kwargs)`, which the model's chat
  template calls.

### Qwen3.8-Flash-Next-heretic-2, true Q8

- **Rotated int8 experts.** Every routed expert as int8 codes with one bf16 scale per 128 weights,
  Hadamard-rotated (`i8a8h`), converted in 31.5 min by reusing everything Heretic did not edit from the
  IQR-V4 container. With `prefill-span: 4`: 3K prefill 1,147 -> 1,310 tok/s, a 92K prompt's first token
  60.6 -> 19.7 s; a needle at 440K is found.
- **int8 CPU tail** (`RADIANCE_CPU_TAIL=1`). At decode, the routed experts the step would read from the
  host pool over PCIe are computed on the CPU (AVX-512 VNNI) while the cards compute the rest; a merge
  after the down projection copies the CPU rows in. A watchdog bounds the wait and the card recomputes
  any late job. Real-text decode 104-111 -> 121-128 on Radiance 2.1, 126-133 on 2.3.0, 130-137 on 2.4.1.

### Qwen3.8-Flash-Next IQR-V4

- Upstream's container on this build: 300.8 -> 307.8-308.8 real text and 6,546 tok/s prefill at 3K on
  2.3.0; 311-320 and ~7,640 on 2.4.1. MTP and vision unchanged.

### All lanes

- **KV journal** (`prefix-cache-disk-dir`, `prefix-cache-disk-gib`). Finished KV blocks are written
  through to an add-only, checksummed journal on NVMe and come back after a restart. A model with other
  weights refuses a journal by its fingerprint. Flash-Next: a 30K conversation after a restart starts in
  0.45 s instead of 4.2 s cold, a 200K one in 1.5 s instead of 25.8 s, fetched at 6.1-6.3 GB/s; no
  measurable cost to prefill or decode.
- **One engine.** The three lanes run from one binary; `scripts/lane-up.sh` starts one by name and stops
  the one that runs.

## What did not work

Measured and dropped (DeepSeek lane unless noted):

- Prefetching the next layer's experts from disk using the last pass's routing: 9.2 -> 7.9 (10% hit rate).
  Router-ahead prefetch and staging into VRAM, synchronous or asynchronous: slower in every form.
- The drafter's experts in host memory instead of VRAM: slower than no drafting (acceptance 0.33-0.42).
- The CPU tail on the IQ2 lane: -17% (42.6 vs 51.2). Host memory (55 GB/s) is already the limit for
  the two links; the CPU reads the same memory.
- Lending a busy card's host-pool reads to the idle card: the per-layer agreement between the cards
  cost 1-2 tok/s, more than it saved.
- Splitting decode attention across more workgroups: no gain (attention is not on the critical path).
- Running the drafter ahead of the trunk (0 stale drafts accepted), issuing the next step before the
  window is chosen, keeping only N drafter experts, q8_0 / IQ4_NL drafter weights, verify-width probes.

## Quality

- Every decode feature except the CPU tails gives greedy output identical to the run without it.
- The CPU tails are not bit-identical to the card (another summation order): rel. L2 error 2.4e-4 on the
  int8 lane, 3.4e-5 to 4.9e-5 on IQ3 experts; greedy text can differ at near-ties.
- A small battery (8 math, 4 code with the code executed, 4 facts, thinking off) scores 16/16 on all three
  lanes. IQ2_XXS and IQ3_XXS DeepSeek containers both score 16/16; this battery is too easy to separate
  them, and no larger benchmark has been run on the IQ2 lane. IQ2_XXS trunk experts carry a relative
  Frobenius error of 0.35-0.36 against the original weights.
- Flash-Next IQR-V4: KL divergence 0.0224 and 94.9% top-1 agreement against bf16, from its model card.
- For reference, Unsloth's published results for DeepSeek-V4.1-Flash-1017 (their mixed UD quants, which keep some
  sensitive layers at higher precision; not this container, whose routed experts are all IQ2_XXS): UD-IQ2_XXS averages
  86.6 over six benchmarks (AIME25, HMMT Feb26, GPQA-D, MMLU-Pro, IFEval, LiveCodeBench v6) against 87.7 for
  UD-Q8_K_XL, about 98.8% retained; KL divergence 0.203 / 0.142 and top-1 agreement 90.5% / 91.2% (wiki / long-context
  sets). Source: https://unsloth.ai/docs/models/deepseek-v4.1-flash

## Build

```sh
ROCM=/opt/rocm          # or TheRock's _rocm_sdk_devel directory
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/radiance-r9700 \
  -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1201 -DRAD_HIPCC=$ROCM/bin/hipcc \
  -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=$ROCM
cmake --build build -j6
ctest --test-dir build -L fast -j8
cmake --install build
```

A full build needs about 15 GB of free RAM at `-j6`. See `README.upstream.md` for Docker and the
upstream options.

## Run

```sh
cp scripts/radiance.env.example scripts/radiance.env     # paths: ROCm, install prefix, models, journal
scripts/lane-up.sh deepseek-v41-iq2                       # or flashnext-iqr, heretic-q8; "off" stops it
python3 scripts/bench/realtext.py 8190 ds41               # model ids: ds41, flashnext, heretic2-i8x
```

`lane-up.sh` fills the `@PLACEHOLDERS@` in `lanes/<lane>.yaml`, sets the lane's environment (the
DeepSeek decode settings, or the CPU tail for `heretic-q8`) and waits for `:8190`.

Building the DeepSeek container: `scripts/make-ds41-overlay.sh` (two tensor fixes the release needs on
the converter's release path), then `scripts/convert-ds41-iq2xxs.sh` and
`scripts/convert-ds41-iq2xxs-drafter.sh`. The release's chat template does not compile in the
server's template engine; the lane uses the template from the Unsloth GGUF's header
(`scripts/extract-gguf-template.py`).

## License

Apache-2.0, as upstream ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). The models keep their own licenses.
