llama.cpp for the RX 580: large MoE models on an 8 GB Polaris card
====================================================================

**Upstream llama.cpp plus 10 small patches that make big Mixture-of-Experts models usable on an AMD RX 580 8 GB
over Vulkan.** Same model files, same server and API, same output. The patches change where the weights live and
how the Vulkan backend schedules work on a GPU that has no fp16 math, no integer dot product and no matrix cores.

Tested on one machine: **RX 580 8 GB** (Polaris 10, GCN4, PCIe 3.0, Mesa RADV), i7-10700, 64 GB DDR4, models on
NVMe. Day-to-day use goes through [llama-panel](https://github.com/PrivacyPolicy404/llama-panel), a small web panel
that starts and stops the models and measures every response.

> **Status: in daily use on real hardware.** Base: upstream `master` at build 13106 (`cb82de9b0`, 2026-12-08),
> rebased from the earlier b12745 branch. It has been the only build on this machine since 2026-12-08. Only the
> RX 580 has been tested. This is a personal fork, not an official build: for anything outside the patches below,
> report issues to [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).

## Why an RX 580

A used RX 580 is cheap. It has 8 GB of fast VRAM (256 GB/s) but almost none of the features that modern inference
code assumes, so several Vulkan paths in llama.cpp fall back to slower shaders or to the CPU. MoE models change the
problem: only a few experts run per token, so the experts can stay in system RAM and the card only has to hold the
dense part, the KV cache and an expert cache. The hard parts are the limits around that split: pinned host memory
(GTT) is capped at half of the RAM, PCIe 3.0 is slow, and VRAM that is even slightly overcommitted silently spills
to system memory.

## Numbers

Two models run here every day. Single user, one slot, desktop off, memory clock pinned.

**Qwen4-35B-A3B** ([ISTA-DASLab GSQ-RCO `IQ3_XXS`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
35B MoE, ~3B active per token), **160K of context in 8 GB**:

| | this fork |
|---|---|
| generation, short prompt | **27 tok/s** cold, **31-33 tok/s** over a cached prompt |
| generation, 5K-60K of context (real use) | **23-32 tok/s** |
| prompt processing, 1.5K-3K tokens | **187-221 tok/s** |
| MTP draft acceptance (2 drafts) | 62-79 % |
| expert cache hit rate in VRAM | ~70 % |

Another RX 580 user reported ~12 tok/s for this model with stock llama.cpp. That figure was not measured here.

**Qwen3.8-Flash-Next** ([SC117 GSQ-RCO abliterated `Q2_0`](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF),
125B MoE, ~6B active, 66 GB of weights, about eight times the card's memory), 64K of context:

| | stock configuration | this fork |
|---|---|---|
| generation, short prompt | 12.8 tok/s | **20.0 tok/s** (+56 %) |
| generation at 12K / 30K of context | did not fit | **19.8 / 18.4 tok/s** |
| long-prompt processing | 62 tok/s | **134 tok/s** |
| context that fits | 8K | **64K** |

**Rebase check (b12745 vs b13106)**, Qwen4-35B-A3B at 160K, versions alternated, 6 short and 2 long runs each:

| | b12745 (`b5558bbe5`) | b13106 (this branch) |
|---|---|---|
| prompt, 3K tokens | 213.7 tok/s | 220.9 tok/s (+3 %) |
| prompt, 16K tokens | 192.2 tok/s | 198.7 tok/s (+3 %) |
| generation | 28.3-29.0 tok/s | 27.1-28.6 tok/s (within MTP noise) |
| VRAM peak | 7907 MiB | 7935 MiB |

`test-backend-ops` passes on Vulkan for `MUL_MAT`, `MUL_MAT_ID`, `FLASH_ATTN_EXT`, `LIGHTNING_INDEXER`, `ADD` and
`SET_ROWS`.

**Caveats, plainly:**

- All figures come from one card and one machine. The Flash-Next numbers and the Qwen4 short and real-use runs were
  measured on b12745; the rebase check shows b13106 at the same level.
- "Stock configuration" is the same model loaded with the settings that work without tuning, on stock llama.cpp.
- With MTP and sampling, speed moves about ±5 % between seeds. Small differences need temperature 0 and alternated
  runs (see [how to measure](docs/rx580.md#how-to-measure-without-fooling-yourself)).
- If VRAM gets within ~150 MiB of full, part of the allocations goes to system memory and generation falls to
  6-7 tok/s until the model is reloaded. Leave 0.3-0.4 GB free.

Every number, file and command, and how each was measured: **[docs/rx580.md](docs/rx580.md)**.

## What's inside

One commit per patch, on top of upstream. `git log upstream/master..main` lists them with their measurements.

| # | Patch | What it does | Gain here |
|---|---|---|---|
| 1 | `-ot` accepts pinned host buffer types (`Vulkan_Host`, `CUDA_Host`, ...) | pin only part of the experts in host memory, so they fit under the GTT cap | long prompt 104 -> 125 tok/s on Flash-Next |
| 2 | fp32 lightning indexer for devices without `shaderFloat16` | the indexer runs on the GPU instead of falling back to the CPU | 122 -> 98 graph splits per token, decode +4-5 % |
| 3 | `llama-quantize COPY --tensor-type` | requantize only the named tensors, copy the rest | BF16 hyper-connections to Q8_0: -0.55 GB of VRAM, same perplexity |
| 4 | `multi_add` fusion on AMD drivers without RTE fp16 | fuse the adds that combine the routed experts | 2980 -> 2591 dispatches per token, decode +2.5 % |
| 5 | faster Q2_0 x Q8_0 `mul_mat_id` on AVX2 | CPU experts read at the RAM limit (33 -> 40 GB/s) | Flash-Next decode +12.5 % |
| 6 | sparse flash attention from 4x on GCN | the sparse path starts at ~8K of context instead of ~32K | +7 % at 20K, +6 % at 30K |
| 7 | `GGML_VK_FIRST_SUBMIT_NODES` | submit the first batch of each graph early | decode +2.9 % without MTP, about +1 % with it |
| 8 | reduced output vocabulary (`d2t`) for MTP draft files | the draft scores 65536 of 248320 tokens; the target still verifies against all of them | decode +2 %, -0.24 GiB of VRAM |
| 9 | q3_K / q5_K mat-vec, scales folded once per row | 4 columns fit in 128 VGPRs, so GCN runs two waves per SIMD | up to +1.1 % decode with MTP |
| 10 | iq4_xs mat-vec in two halves | the 3-column MTP verify batch fits in 128 VGPRs | 283 -> 173 us per call, up to +2.4 % decode |

Not a patch but part of the branch: `scripts/` has the tools to build a reduced-vocabulary MTP draft for patch 8.

**Upstream status.** Upstream b13171 added its own lightning indexer for devices without fp16
([#33937](https://github.com/ggml-org/llama.cpp/pull/33937)), with a change that makes it 2-3x faster on RADV.
This branch predates it and still carries patch 2. At the next rebase, patch 2 will be compared against upstream's
version and dropped if upstream is as fast.

## Use it

```bash
# 1. build (Vulkan; patch 5 needs AVX2)
git clone https://github.com/PrivacyPolicy404/llama.cpp
cd llama.cpp
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server llama-quantize -j 8

# 2. check that Vulkan sees the card
build/bin/llama-server --list-devices
#   Vulkan0: AMD Radeon RX 580 Series (RADV POLARIS10) (8192 MiB, ...)

# 3. run Qwen4-35B-A3B with 160K of context
export GGML_VK_VISIBLE_DEVICES=0 GGML_VK_MAX_NODES_PER_SUBMIT=16 GGML_VK_FIRST_SUBMIT_NODES=2
export RADV_PERFTEST=nogttspill
build/bin/llama-server -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  -ngl 99 -np 1 -c 163840 -t 8 -b 2048 -ub 1024 -fa on -ctk q8_0 -ctv q8_0 \
  -lm none --lazy-mode on --no-host -ot 'blk\.[0-9]+\.ffn_.*_exps=Vulkan_Host' \
  --moe-cache-mib 2304 --moe-cache-cpu-share 0.8 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0
```

The Flash-Next command, the `--models-preset` versions of both and what every option does are in
[docs/rx580.md](docs/rx580.md). With less than 64 GB of RAM, pin fewer expert layers and send the rest to `CPU` in
the same `-ot` list.

| Variable | Default | Does |
|---|---|---|
| `GGML_VK_FIRST_SUBMIT_NODES` | off | patch 7: submit the first batch of each graph after N nodes. 2 is best here |
| `GGML_VK_MAX_NODES_PER_SUBMIT` | upstream's | submit GPU work more often; 16 gives +1.4 % with short GPU splits |
| `GGML_VK_VISIBLE_DEVICES` | all | pick the card, so an iGPU or llvmpipe is not used |
| `RADV_PERFTEST=nogttspill` | off | Mesa: do not spill VRAM allocations into GTT behind your back |

## Tips for Polaris

- **Pin the memory clock.** With experts on the CPU the GPU works in bursts and amdgpu halves the memory clock in
  the pauses. `echo manual > power_dpm_force_performance_level; echo 2 > pp_dpm_mclk` gives +2-3 % with MTP.
  Set it back to `auto` when done.
- **GTT is capped at half of the RAM** (31 GiB with 64 GB). Pinning more than fits fails or loses the Vulkan device.
- **Read per-process memory, not "VRAM used".** Spilled allocations show up only in `drm-memory-gtt` in
  `/proc/PID/fdinfo`. Long prompts reveal VRAM pressure; short ones do not.
- **One slot.** The default 4 slots halve the speed and eat pinned memory.
- **MTP with 2 drafts** is the sweet spot for MoE with CPU experts; 3-4 make the CPU read more experts.
- **An op that is faster in `test-backend-ops` is not a faster model.** Close every change with an end-to-end A/B
  at temperature 0, versions alternated.
- On Polaris, sub-4-bit mat-vec shaders are ALU-bound, so requantizing to a "faster" type rarely pays off.
- When a shader variant costs more than its work explains, check `RADV_DEBUG=shaderstats`: above 128 VGPRs GCN
  runs one wave per SIMD instead of two. Patches 9 and 10 came from that.

What was measured and did not help, so you don't have to try it again:
[docs/rx580.md](docs/rx580.md#things-that-were-measured-and-did-not-help).

## Branches and versions

- `main` (default): upstream b13106 + the 10 patches. Rebased on upstream from time to time, after the same checks
  as above; each rebase that goes into `main` gets a release tag.
- `ot-host-buffers`: the previous branch, upstream b12745 + the same patches. Frozen; kept so older links work.
- Tags: `ot-host-buffers-b12745-b5558bb` (previous base) and `rx580-b13106` (this one).

## Credits

- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) and [ggml](https://github.com/ggml-org/ggml): everything
  outside the patches.
- [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) and [SC117](https://huggingface.co/SC117): the GSQ-RCO quants
  and MTP drafts these patches were tuned for.
- [Strata](https://github.com/Niko1221/Strata) (MIT): its MTP draft strategies and kernels were studied for ideas.
  No Strata code is included.
- FR-Spec: the idea behind the frequency-ranked draft vocabulary of patch 8.

## License

MIT, the same as upstream llama.cpp: see [LICENSE](LICENSE). Upstream's documentation in [docs/](docs/) is
unchanged; upstream's own README is at [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).
