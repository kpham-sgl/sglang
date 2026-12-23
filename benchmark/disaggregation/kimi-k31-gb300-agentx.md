# Kimi K3.1 Pro on GB300 · AgentX experiment tracker

**First decision** — Can PP8 or expert DWDP8 serve more AgentX input per prefill GPU than the existing MegaMoE layout at comparable latency? Start with B1 through B3, then run P1 and W1 separately. Use the winners for the full prefill/decode (PD) sweep.

**Status** — The three fork branches exist. No GB300 result has been recorded for these commits. The [nine published reference points](#reference-curve) came from a different image.

## Code and evidence

| Branch | Pinned revision | What is available |
| --- | --- | --- |
| [Shared](https://github.com/kpham-sgl/sglang/tree/kpham/k31-agentx-gb300) | [0501a4d8ab](https://github.com/kpham-sgl/sglang/commit/0501a4d8abe7f8796b885fd4b4b7558db872f1df) | Upstream `0fafbacb2e` includes [MXFP4 prefill MoE #59662](https://github.com/sgl-project/sglang/pull/59662) and [stage-local PP results #56605](https://github.com/sgl-project/sglang/pull/56605). Added [DCP relayout #59702](https://github.com/sgl-project/sglang/pull/59702) and [chunk sharing and age caps #54949](https://github.com/sgl-project/sglang/pull/54949). |
| [AsyncPP](https://github.com/kpham-sgl/sglang/tree/kpham/k31-agentx-gb300-pp) | [cc762ef9ff](https://github.com/kpham-sgl/sglang/commit/cc762ef9ffa63677fd12b45f7600485e1e878053) | Ported the bounded send window and receive-ahead threads from [#56628](https://github.com/sgl-project/sglang/pull/56628). The switch defaults to off. [Roadmap #52619](https://github.com/sgl-project/sglang/issues/52619) tracks the remaining stages. |
| [Expert DWDP](https://github.com/kpham-sgl/sglang/tree/kpham/k31-agentx-gb300-dwdp) | [a6ce6923ea](https://github.com/kpham-sgl/sglang/commit/a6ce6923eac0f00a0070b269f1de10dd98a0f8ec) | Added [rotated prefetch and configurable depth #59400](https://github.com/sgl-project/sglang/pull/59400). Ported Kimi wrapper discovery and rank-local execution from [#54535](https://github.com/sgl-project/sglang/pull/54535). Scale prefetch and the fabric gather remain open. |

Local checks covered 56 DCP planning cases, scheduler thresholds, DWDP8/16 expert coverage, three isolated Kimi tests, seven PP window tests, 256 PP eligibility combinations and a two-process Gloo smoke test. Full SGLang test collection stopped at a missing `tqdm` dependency. GPU correctness, throughput and cache behavior remain unverified.

## Experiment queue

Claim an ID by adding a row to the [run log](#run-log) with your handle and revision. Update the state in the queue when the evidence changes. Keep losing results with their configuration so another run can build on them.

- **Ready** means no new implementation is expected once the named prerequisites pass. **Ported** means the code has local checks and needs runtime validation.
- **Blocked** identifies an unsupported combination. **Planned** means a design or implementation is still needed.
- Use **Running**, **Keep** or **Drop** once a run has an owner. Link evidence for each decision.

### P0 · Establish the controls

| ID | State | Experiment | Next test and decision |
| --- | --- | --- | --- |
| B1 | Ready | Reproduce the submission | Pin the [#5371 image and recipes](https://github.com/SemiAnalysisAI/InferenceX/pull/5371). Start at c960, then c520 and c104. Repeat one control to measure run-to-run spread. Save p90 interactivity and TTFT alongside the score. |
| B2 | Ported | Validate the shared branch | Run SGLang unit suites in the target image, then test DCP2 to DCP2 and DCP2 to DCP8 on both roles. Check partial pages, KDA ownership, draft state and token parity. Record missing recipe features before comparing with B1. |
| B3 | Ready | Establish a prefill control | Capture a fixed warm-prefix replay on an eight-GPU DP4 x DCP2, EP8 MegaMoE worker. Log new tok/s/GPU, served input tok/s/GPU, prefix hits, queue depth and per-rank idle time. Reuse this trace for P1 and W1. |

### P0 · Pipeline parallelism

| ID | State | Experiment | Next test and decision |
| --- | --- | --- | --- |
| P1 | Ported | Pure PP8 and the MXFP4 kernel | On the PP branch, run TP1/EP1 per stage. Omit the [incompatible shortest-prefill tier flags](https://github.com/kpham-sgl/sglang/blob/0501a4d8ab/python/sglang/srt/arg_groups/validation_hook.py#L397-L430). Hold host decoupling off and toggle the kernel. Compare first at matched KV capacity, then give freed memory to KV and KDA. Record per-stage peak HBM, parity and warm TTFT. |
| P2 | Ported | Decouple host progress | With P1's kernel fixed, compare the PP switch off/on under early allocation and Mooncake. Verify the startup vote and active path. Measure the interval between completed microbatches, slowest-stage utilization and p90 TTFT. |
| P3 | Blocked | AsyncPP with HiCache and deferred allocation | The [eligibility check](https://github.com/kpham-sgl/sglang/blob/cc762ef9ff/python/sglang/srt/managers/scheduler_pp_mixin.py#L557-L593) falls back to lockstep. Validate load-back ordering and parked sends separately, including aborts, before enabling both and repeating P2. |
| P4 | Planned | Overlap activation and state transfers | After P2, try a copy-engine activation ring, then stage-local KV release. Check proxy metadata, draft state, transfer completion and queue stalls under bursty load. |
| P5 | Planned | Balance pipeline stages | Use measured KDA, DSA and MoE stage costs to tune splits and microbatch depth. Compare PP8, PP16 and PP4 x DEP8 where supported. Check admission pressure on stage 0 and end-to-end latency. |

### P0 · Expert weight prefetch

| ID | State | Experiment | Next test and decision |
| --- | --- | --- | --- |
| W1 | Ported | Expert DWDP8 and DWDP16 | Start on eight GPUs with speculation off. Validate the wrapped model, empty ranks, uneven tokens and per-layer outputs. Toggle the MXFP4 kernel, then repeat at 16 GPUs against a matched 16-GPU control. Track exposed copy time and cache hit rate. |
| W2 | Blocked | DFlash handoff | The [DWDP argument checks](https://github.com/kpham-sgl/sglang/blob/a6ce6923ea/python/sglang/srt/arg_groups/parallel_hook.py#L612-L641) reject speculative decoding. Implement the prefill-to-draft state contract. Check request rows, draft ring, KDA state, aborts and acceptance before full PD replay. |
| W3 | Planned | MXFP4 scales and VMM | Prefetch block scales together with expert weights. Validate strides, edge pages and slot reuse against gathered tensors. Measure HBM saved and use it for additional prefix capacity. |
| W4 | Ready | Tune rotated prefetch | After W1 parity, sweep depth 2, 3 and 4 with slicing disabled. Then vary one slice setting at a time. Compare copy-engine stalls, slot memory, NVLink contention and served input per GPU. |
| W5 | Planned | Dense plus expert DWDP | Compare expert-only with additional dense sharding at fixed chunk size. Then retune chunk and KV budgets. Use the [TensorRT-LLM design](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog31_Dense_DWDP_Extending_Distributed_Weight_Data_Parallelism_to_Dense_Weights_on_Vera_Rubin_NVL72.md) as a design reference. Its measurements are on Rubin. |
| W6 | Blocked | DWDP24 | The [manager](https://github.com/kpham-sgl/sglang/blob/a6ce6923ea/python/sglang/srt/layers/moe/dwdp/dwdp_manager.py#L66-L74) requires equal expert counts. Test 8 ranks with 38 experts and 16 with 37. Verify all 896 experts and their scales are covered exactly once before profiling. |

### P0 · Cache, scheduling and GPU allocation

| ID | State | Experiment | Next test and decision |
| --- | --- | --- | --- |
| C1 | Ready | Retain KDA tail checkpoints | Join served prefix length, previous prompt, worker and idle time. Compare the current policy with [tail-aware eviction #47339](https://github.com/sgl-project/sglang/pull/47339) over 3600 s. Count whole-prefix losses beyond 480 s and extra tokens recomputed. |
| C2 | Planned | Size host KDA and KV independently | With C1 fixed, sweep state slots at fixed total host bytes. Record host RSS, KV eviction rate, restored states and cold misses. |
| C3 | Planned | Shared host L2 and prefix routing | Compare local write-back with shared L2 using decode-host capacity. Test prefix-ordered eviction, parent-prefix affinity and early load-back separately. Measure useful hits, bytes transferred and queue delay. |
| C4 | Planned | Balance attention cost across DP ranks | Charge requests by new tokens and cached context. Let lighter ranks take more work while keeping aggregate tokens steady. Compare maximum rank time, MegaMoE wait, prompt starvation and TTFT. |
| G1 | Planned | Enable smaller decode groups | Test DEP24 using 16 redundant expert slots for 912 physical slots and 896 logical experts. Keep online rebalancing off initially. Validate routing, memory and output parity. Investigate DEP20 separately. |
| G2 | Planned | Sweep PD allocations | After W2 or P3 and G1, compare 32P+28D, 32P+24D, 32P+32D and 40P+24D. Add 24P+24D once that prefill layout works. Compare total tok/s/GPU at matched p90 interactivity and check TTFT. |
| G3 | Planned | Evaluate the NVFP4 checkpoint | Run a separate checkpoint comparison with native accuracy checks. Record which projections changed precision. Keep the MXFP4 kernel study on its original checkpoint. |

### P1 · Continue the serving work

| ID | State | Experiment | Next test and decision |
| --- | --- | --- | --- |
| R1 | Ported | Profile DCP fan-out | On B2, isolate packing and transfer time from scheduler queueing. Try destination-layout writes, pack reuse and layer-wise sends. Check prefill step time while transfers are active. |
| R2 | Planned | Decode routing and radix cache | Compare radix off, radix on with existing routing, then prefix-aware late binding. Record prompt reuse, bytes skipped, load imbalance and transfer latency. |
| R3 | Planned | Adaptive admission and chunk sharing | At c24, c44 and c104, compare [fixed admission caps](https://github.com/sgl-project/sglang/pull/54634) with a step-time budget and a max-wait guard. Tune chunk sharing separately where supported. Track starvation and TTFT. |
| R4 | Planned | Prefill collectives and DSA | Profile TP all-reduce, DCP gathers and indexer top-k on warm and cold traces separately. Evaluate fused reduction and norm, [row sharding](https://github.com/sgl-project/sglang/pull/53167) and selective top-k only where they remove measured work. |
| R5 | Planned | DFlash and megakernel continuation | Review [runtime hooks](https://github.com/sgl-project/sglang/pull/54680) with [mega #141](https://github.com/sgl-project/sgl-nvidia-mega/pull/141). Test verify metadata, graph acceptance and [sharded sampling](https://github.com/sgl-project/sglang/pull/56907) independently. Measure accepted tokens per millisecond across batch sizes. |
| R6 | Planned | Draft and decode tuning | Compare DFlash2, DSpark and Domino where supported. Sweep draft length with the matching golden curve, graph buckets, KDA replay traffic and attention-weight prefetch. Check native acceptance separately. |
| R7 | Planned | Frontend and launch overhead | Profile CPU preprocessing and inter-step gaps. Test [segment encoding reuse](https://github.com/sgl-project/sglang/pull/54665) with token-ID parity and peak RSS. Investigate graph coverage and host syncs only where traces show a gap. |

### P2 · Longer-term designs

| ID | State | Experiment | Next test and decision |
| --- | --- | --- | --- |
| X1 | Blocked | Combine PP and expert DWDP | The current DWDP path requires PP1. After both independent paths pass, audit stage-local layer indices, slot lifetimes and process groups. Compare PP4 x DWDP2 with PP8 and DWDP8. |
| X2 | Planned | Hybrid expert residency | Use layer-wise routing histograms to compare static hot-expert replicas, selective prefetch and hybrid EP. Count memory spent per avoided transfer. |
| X3 | Planned | Share data across roles | Microbenchmark remote KV reads or decode-resident weight fetches over NVLink. Include interference with live decode and compare against local copies. |
| X4 | Planned | Independent attention and MoE scheduling | Replay real ready times to estimate the benefit of continuous expert batches or elastic P/D sizing before building a new scheduler. Charge extra dispatch, buffering and migration time. |

## Run protocol

1. Pin both role SHAs, image digest, model and draft revisions, GPU topology, trace window, concurrency and cache budgets. Keep sampling and the acceptance curve fixed within each comparison. Match PD wire versions.
2. Prove the selected code path ran. Set `SGLANG_USE_CUDA_MXFP4_PREFILL_MOE=1` only for eligible full-expert layers. For P2 use a text-only worker with HiCache off, set `SGLANG_ENABLE_PP_PD_DECOUPLE_HOST=1` and check every stage voted yes. Treat a fallback to lockstep as an invalid comparison. For W4 use `SGLANG_DWDP_PREFETCH_DEPTH` and either `SGLANG_DWDP_PREFETCH_SLICE_EXPERTS` or `SGLANG_DWDP_PREFETCH_SLICE_MB`.
3. Check token and state parity first. Run native-acceptance GSM8K and add repeated AIME26 evaluation for numerical changes. Keep accuracy runs separate from simulated-acceptance throughput runs.
4. Use 900 s for compute screens. Use 3600 s for cache experiments and final PD points. Alternate control and candidate on the same nodes. Repeat close calls and report spread, errors, cancellations and rejected trials.
5. For prefill, record new tokens/s/GPU and token-weighted cache hit fraction. Estimate served input as `new tokens/s/GPU / (1 - hit fraction)` and cross-check against measured input. For PD, divide total scored throughput by all serving GPUs. Keep a change only if it improves the throughput/interactivity frontier beyond observed noise and passes accuracy. Report latency tradeoffs.

## Reference curve

[InferenceX #5371 results](https://github.com/SemiAnalysisAI/InferenceX/pull/5371#issuecomment-7571413915) · Kimi K3.1 Pro FP4 · GB300 · Dynamo + SGLang. Concurrency counts conversations. E2EL measures end-to-end response latency. Record p90 interactivity independently for every new run.

| Concurrency | Prefill | Decode | GPUs | Total tok/s/GPU | p90 E2EL (s) |
| ---: | --- | --- | ---: | ---: | ---: |
| 960 | 5 x TP8 | TP28 | 68 | 58,205 | 44.40 |
| 520 | 3 x TP8 | TP32 | 56 | 41,249 | 39.02 |
| 300 | 2 x TP8 | TP32 | 48 | 32,431 | 27.23 |
| 104 | TP8 | 5 x TP8 MK | 48 | 13,486 | 13.84 |
| 64 | TP8 | 5 x TP8 MK | 48 | 10,208 | 9.83 |
| 44 | TP8 | 5 x TP8 MK | 48 | 6,699 | 8.27 |
| 24 | TP8 | 5 x TP8 MK | 48 | 3,936 | 7.11 |
| 16 | TP8 | 3 x TP16 MK | 56 | 2,081 | 6.27 |
| 1 | Aggregated TP16 MK | Same worker | 16 | 1,692 | 10.65 |

MK means megakernel. Compare [TokenSpeed's DWDP24 + DEP24](https://github.com/SemiAnalysisAI/InferenceX/pull/5755) and [vLLM's PP4 x DEP8 + DEP24 proposal](https://github.com/SemiAnalysisAI/InferenceX/pull/5466) as layout ideas. Checkpoints, drafts and cache implementations differ.

## Run log

Add a row per arm. Link the full recipe, counters, accuracy output and logs under Evidence. Use a separate row for each repeat. Leave unknown values blank.

| ID / arm | Owner | Date / SHA | Layout / GPUs / concurrency | Seconds | tok/s/GPU | p90 tok/s/user | p90 TTFT / E2EL (s) | Hit % / error % | Evidence and decision |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| B1 / control | | | | | | | | | |
