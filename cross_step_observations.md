# Cross-Step Investigation Notes

## Context

Goal: check what the existing `cross-step` implementation in `EqM/sample_gd.py` actually does, whether it matches the paper claim, and whether the benchmark path works on this machine.

## Environment Findings

- Machine GPU exists and is visible outside sandbox:
  - `NVIDIA GeForce RTX 3090`
  - 24 GB VRAM
- Created a local `uv` environment at `EqM/.venv`.
- Installed:
  - `torch==2.5.1+cu121`
  - `torchvision==0.20.1+cu121`
  - `diffusers`, `timm`, `accelerate`, `torchdiffeq`, `psutil`, `matplotlib`, `scikit-learn`, `tqdm`
- Verified in the `EqM/.venv` interpreter outside sandbox:
  - `torch.cuda.is_available() == True`
  - device name is `NVIDIA GeForce RTX 3090`

## Code Findings

- Existing `cross-step` logic is in `EqM/sample_gd.py`.
- It also appears in a separate prototype path in `EqM/denoising_diffusion_pytorch_1d.py`.
- Current `sample_gd.py` cross-step behavior:
  - warmup with one normal step
  - later updates use the previous output (`out_prev`) after the first iteration
- This is best described as a **lagged/stale-update sampler variant**.
- I did **not** find clear runtime overlap machinery in the EqM sampling path:
  - no `torch.cuda.Stream`
  - no CUDA events for dependency scheduling
  - no explicit multistream execution
  - no CUDA Graph-based overlap logic

## Paper/Code Mismatch

- The draft frames cross-step as a **system-level overlap optimization** and discusses step-level parallelism / scheduling.
- The visible EqM implementation currently looks more like an **algorithmic approximation** than a true overlap runtime.

## Benchmark Instrumentation Added

Modified `EqM/sample_gd.py` to support phase-1 benchmarking:

- `--benchmark`
  - saves timing data to `benchmark_timings.csv`
- `--compare-baseline`
  - with `--cross-step`, also runs a sequential reference on the same inputs
  - saves drift metrics to `cross_step_drift.csv`
- `--skip-save`
  - skips PNG writing
- `--skip-npz`
  - skips `.npz` creation

The script now records:
- sampling loop latency
- per-step timing
- warmup vs steady-state timing
- cross-step drift against sequential on identical inputs

## Smoke Benchmark Run

Used a random-weight smoke test because no trained EqM checkpoint exists in the workspace.

Runs:

- Cross-step:
  - `EqM-B/2`
  - `num-fid-samples=4`
  - `global-batch-size=4`
  - `num-sampling-steps=8`
  - `--benchmark --cross-step --compare-baseline --skip-save --skip-npz`
- Sequential:
  - same setup without `--cross-step`

Generated outputs:

- `EqM/smoke_cross_random/benchmark_timings.csv`
- `EqM/smoke_cross_random/cross_step_drift.csv`
- `EqM/smoke_seq_random/benchmark_timings.csv`

Observed timing:

- Sequential sampling loop: `320.335 ms`
- Cross-step sampling loop: `388.405 ms`

Observed drift:

- Relative L2 drift vs sequential: `0.0`

## Interpretation

These smoke-run results are expected:

1. Random-weight EqM is not meaningful for real quality/drift conclusions.
   - `EqM/models.py` zero-initializes output-related layers.
   - Without a checkpoint, the model produces near-zero updates.
   - Sequential and cross-step therefore behave nearly identically.

2. Current cross-step is slower in smoke test because:
   - it adds control-flow/benchmark overhead
   - it does not appear to create real GPU overlap

## Important Limitation

There is currently **no trained EqM checkpoint in the workspace**.

That means:
- smoke benchmark validates the benchmark path only
- it does **not** validate paper-facing performance/quality claims

## Recommended Next Steps

1. Obtain a trained EqM checkpoint.
2. Run the same sequential vs cross-step benchmark on the checkpoint.
3. Capture a profiler trace to determine whether there is any real overlap.
4. Decide whether to:
   - present cross-step as an approximation method, or
   - implement true stream/event-based overlap to match the paper claim.

## Update: Real Checkpoint Benchmark

Downloaded public checkpoint:

- `EqM/checkpoints/EqM-B-2.pt`

Ran single-GPU timing-only benchmarks on the RTX 3090 with:

- model: `EqM-B/2`
- checkpoint: `EqM/checkpoints/EqM-B-2.pt`
- samples: `4`
- batch size: `4`
- `--skip-save --skip-npz`

### Sweep Results

| Steps | Sequential (ms) | Cross-Step (ms) | Speedup | Rel L2 Drift |
|------:|----------------:|----------------:|--------:|-------------:|
| 8     | 321.276 | 320.754 | 1.002x | 0.002330 |
| 16    | 551.576 | 480.119 | 1.149x | 0.005366 |
| 32    | 813.108 | 814.243 | 0.999x | 0.012066 |
| 64    | 1453.792 | 1452.847 | 1.001x | 0.027100 |

Interpretation:

- The only meaningful speedup so far appears at `16` steps.
- At `8`, `32`, and `64` steps, current cross-step is essentially tied with sequential.
- Drift grows with step count.
- This weakens the idea that current cross-step is a robust systems optimization.

### Profiler Run at 32 Steps

Sequential profiler observations:

- `Model_Inference_Step`: `31` calls
- `EBM/NN`: `32` calls
- `Sampling_Loop`: `1` call
- benchmark loop latency: `819.524 ms`

Cross-step profiler observations:

- `Model_Inference_Step`: `61` calls
- `Model_Inference_Step_ColdStart`: `1` call
- `EBM/NN`: `63` calls
- `Sampling_Loop`: `2` calls
- benchmark loop latency: `825.252 ms`
- drift at `32` steps: `rel_l2 = 0.012066`

Important note:

- The `cross-step` profiler run includes `--compare-baseline`, so it executes both the cross-step path and an internal sequential reference in the same process.
- That means the raw profiler event counts are not directly usable as proof of overlap.
- The profiler traces were saved under:
  - `EqM/log/profiler/god2_2804303.1776139381581629181.pt.trace.json`
  - `EqM/log/profiler/god2_2804485.1776139410929821894.pt.trace.json`

### Current Conclusion

With a real checkpoint:

- Current cross-step **can** produce a speedup, but the effect is not stable across step counts.
- The approximation error is non-zero and increases with more steps.
- We still do **not** have evidence that the speedup comes from actual GPU overlap rather than altered dependency behavior or short-run effects.

### Revised Recommended Next Steps

1. Run a clean profiler comparison **without** `--compare-baseline` in the profiled cross-step run.
2. Inspect the trace viewer directly to check for actual concurrent execution / multiple stream usage.
3. If no overlap is visible, treat the current method as an approximation baseline only.
4. Then decide whether to implement a true stream/event-based overlap path to match the paper.

## Update: True Stream-Mode Prototype

Implemented a new explicit mode split in `EqM/sample_gd.py`:

- `cross-step-mode=none`
  - sequential baseline
- `cross-step-mode=approx`
  - current stale-update approximation (old `--cross-step` behavior)
- `cross-step-mode=stream`
  - new multistream prototype

Backward compatibility:

- `--cross-step` now maps to `--cross-step-mode approx`

### Stream-Mode Result at 16 Steps

Using the same `EqM-B/2` checkpoint and settings:

- Sequential: `501.752 ms`
- Approx mode: `503.645 ms`
- Stream mode: `507.097 ms`

Drift:

- Stream mode vs sequential at 16 steps: `rel_l2 = 0.0`

Interpretation:

- Stream mode is **slightly slower than sequential in this 16-step sweep rerun**
- Stream mode is **slower than the approximation mode**
- Stream mode kept the latent output identical to sequential in this tested setting

### Stream-Mode Profiler Evidence

Profiler trace:

- `EqM/log/profiler/god2_2807746.1776139874986892775.pt.trace.json`

Observed CUDA streams in the trace:

- `stream 7`
- `stream 20`

Kernel counts by stream:

- `stream 7`: `681`
- `stream 20`: `4144`

This is the first concrete evidence that a mode in the code now creates **actual multistream GPU execution**.

### Updated Takeaway

There are now two distinct cross-step stories:

1. **Approx mode**
   - larger speedup in the best observed case
   - non-zero drift that grows with step count
   - no multistream evidence

2. **Stream mode**
   - real multistream execution is visible in profiler traces
   - smaller speedup than approx mode so far
   - zero drift in the tested 16-step run

This separation is much cleaner for the paper:

- `approx` can be presented as an algorithmic approximation baseline
- `stream` can be presented as the systems-overlap prototype

## Update: Full Step Sweep After Mode Split

Used the new explicit three-mode implementation:

- `none`
- `approx`
- `stream`

Settings:

- checkpoint: `EqM/checkpoints/EqM-B-2.pt`
- samples: `4`
- batch size: `4`
- timing only: `--skip-save --skip-npz`
- step counts: `8, 16, 24, 32, 48, 64, 96, 128`

### Comparison Table

| Steps | None ms | Approx ms | Approx speedup | Approx rel L2 | Stream ms | Stream speedup | Stream rel L2 |
|------:|--------:|----------:|---------------:|--------------:|----------:|---------------:|--------------:|
| 8 | 328.295 | 332.581 | 0.987x | 0.002330 | 338.772 | 0.969x | 0.000000 |
| 16 | 501.752 | 503.645 | 0.996x | 0.005366 | 507.097 | 0.989x | 0.000000 |
| 24 | 658.659 | 663.401 | 0.993x | 0.008217 | 672.144 | 0.980x | 0.000000 |
| 32 | 823.026 | 830.414 | 0.991x | 0.012066 | 820.517 | 1.003x | 0.000000 |
| 48 | 1146.874 | 1153.050 | 0.995x | 0.019045 | 1134.277 | 1.011x | 0.000000 |
| 64 | 1457.152 | 1476.258 | 0.987x | 0.027100 | 1470.403 | 0.991x | 0.000000 |
| 96 | 2115.502 | 2117.529 | 0.999x | 0.046665 | 2117.058 | 0.999x | 0.000000 |
| 128 | 2760.708 | 2766.022 | 0.998x | 0.062599 | 2776.613 | 0.994x | 0.000000 |

### Revised Takeaway

The full sweep changes the conclusion:

- `approx` no longer shows any meaningful speedup in the new three-mode implementation.
- `approx` consistently introduces non-zero drift, and the drift grows with step count.
- `stream` preserves zero drift in all tested settings.
- `stream` shows real multistream execution in the profiler trace, but only tiny performance differences versus baseline.
- Best observed `stream` result in this sweep is around:
  - `1.003x` at 32 steps
  - `1.011x` at 48 steps

This means:

- `approx` is still a valid approximation baseline, but not a compelling speedup story right now.
- `stream` is the cleaner systems story, but current overlap is not yet producing strong acceleration.
- The next optimization work should focus on improving the `stream` implementation rather than collecting more `approx` results.

## Update: Why Stream-Mode Speedup Is So Small

### Code-Level Root Cause

The current `stream` loop in `EqM/sample_gd.py` creates real multistream activity, but it does **not** overlap two heavy stages for very long:

- it launches next-step model compute on `compute_stream`
- then almost immediately returns to the default stream and waits on `ready_event`
- there is very little independent default-stream work between launch and wait

Relevant loop structure in `EqM/sample_gd.py`:

- launch async compute: lines `411-418`
- switch state on default stream: lines `420-424`
- immediate wait on async result: line `426`
- then consume the result: lines `427-434`

That means the implementation is multistream, but still close to serialized. There is not enough useful update/bookkeeping work to hide the next-step model pass.

### Explicit EBM Check: `--ebm none` vs `--ebm dot`

Used the same trained checkpoint and single-GPU setup:

- model: `EqM-B/2`
- checkpoint: `EqM/checkpoints/EqM-B-2.pt`
- samples: `4`
- batch size: `4`
- timing only: `--skip-save --skip-npz`
- step counts: `16`, `32`
- compared `cross-step-mode none` vs `cross-step-mode stream`

| EBM | Steps | None ms | Stream ms | Stream speedup | Stream rel L2 |
|----:|------:|--------:|----------:|---------------:|--------------:|
| none | 16 | 495.478 | 497.922 | 0.995x | 0.000000 |
| none | 32 | 810.050 | 819.170 | 0.989x | 0.000000 |
| dot | 16 | 556.621 | 544.116 | 1.023x | 0.000000 |
| dot | 32 | 902.447 | 892.864 | 1.011x | 0.000000 |

Interpretation:

- Explicit EBM (`dot`) is a heavier workload than `none`.
- It improves `stream` mode only slightly:
  - about `1.023x` at 16 steps
  - about `1.011x` at 32 steps
- This is still far below the paper's near-`2x` framing.

### Profiled Stream Runs at 32 Steps

Profile artifacts:

- `none`: `EqM/log/profiler/god2_2816355.1776141586652983060.pt.trace.json`
- `dot`: `EqM/log/profiler/god2_2816506.1776141614453847028.pt.trace.json`

Both traces show:

- two CUDA streams: `7` and `20`
- substantial synchronization:
  - `cudaStreamWaitEvent`: `32`
  - `cudaEventSynchronize`: `33`
  - `cudaStreamSynchronize`: `69`

Kernel counts by stream:

- `none`: `stream 7 = 10006`, `stream 20 = 8880`
- `dot`: `stream 7 = 15071`, `stream 20 = 13620`

Profiler summaries:

- `none` stream-mode profiled loop at 32 steps: `834.831 ms`
- `dot` stream-mode profiled loop at 32 steps: `927.411 ms`

The important conclusion is that explicit EBM makes the run heavier, but does **not** change the basic synchronization pattern. The current implementation still spends too much time waiting, so the second stream does not translate into large end-to-end overlap.

## Current Conclusion

The speedup is far below expectation for two main reasons:

1. The current `stream` implementation waits too soon after launching async work, so overlap is shallow.
2. This EqM loop does not expose a pair of balanced heavy stages that can be pipelined close to perfectly.

So the present result is:

- real multistream execution: **yes**
- meaningful overlap depth: **not yet**
- near-`2x` speedup on this implementation: **not realistic**

## Recommended Next Optimization Plan

1. Restructure `stream` mode so more work happens before the wait on `ready_event`.
2. Separate exact scheduling from approximate scheduling instead of mixing them.
3. If the paper wants near-`2x`, target a path where forward and backward are both substantial and can truly overlap.
4. Stop using the current `stream` result as evidence of strong acceleration until the synchronization pattern improves.

## Update: Paper-Style Approximate Stream Path

Implemented a new paper-aligned split-stage path in `EqM`:

- `EqM/models.py`
  - added split helpers for:
    - `forward_energy(...)`
    - `forward_with_cfg_energy(...)`
    - `backward_input_grad(...)`
  - refactored monolithic `forward(...)` to reuse the split EBM pieces
- `EqM/sample_gd.py`
  - added `cross-step-mode=stream_approx`
  - renamed the old exact multistream prototype to `stream_exact`
  - kept `stream` as a backward-compatible alias for `stream_exact`

Important functional fix:

- explicit EBM sampling now runs with gradients enabled
- previously, the top-level sampling loop wrapped everything in `torch.no_grad()`, which was not aligned with a real input-gradient EBM path

### `stream_approx` Semantics

- warmup:
  - exact `step 0`
  - exact `step 1` gradient computation
- steady state:
  - input for step `t+1` is updated with the gradient from step `t-1`
  - forward of step `t+1` can overlap backward of step `t`

This is the closest implementation in the repo so far to the paper's “two-steps-earlier gradient” description.

### First Smoke Result

Settings:

- checkpoint: `EqM/checkpoints/EqM-B-2.pt`
- model: `EqM-B/2`
- `--ebm dot`
- single GPU on RTX 3090
- `num-fid-samples=2`
- `global-batch-size=2`
- `num-sampling-steps=8`

Results:

- sequential baseline: `409.771 ms`
- `stream_approx`: `414.215 ms`
- drift vs sequential:
  - `rel_l2 = 0.036006`

Interpretation:

- the new path is now visibly **approximate**, which is expected and paper-aligned
- but this first tiny smoke run does **not** show a speedup yet
- the main value of this change is that the code structure now matches the paper's intended F/B decoupling much better than the old exact stream prototype

## Update: Fixed `stream_approx` Scheduler

The first `stream_approx` implementation still failed to overlap the intended work because it assigned forward and backward to different streams. That was incompatible with PyTorch eager autograd behavior: backward CUDA ops followed the stream ownership of the forward-created graph, so the dedicated backward stream stayed nearly empty.

Replaced `stream_approx` with an **alternating-step stream scheduler**:

- each sampling step owns one compute stream for both forward and backward
- adjacent steps alternate between two streams
- update still uses the paper-style delayed gradient

### Profiled Mechanism Result

Profile artifact:

- `EqM/log/profiler/god2_2821649.1776144092921401539.pt.trace.json`

Kernel distribution after the fix:

- `stream 20`: `12496` kernels, `385428.874 us` busy
- `stream 24`: `11715` kernels, `360510.478 us` busy
- `stream 7`: `432` kernels, `59942.386 us` busy

This is qualitatively different from the previous broken version:

- both compute streams now carry substantial heavy kernel work
- the designated compute streams are no longer collapsed into one heavy stream plus one nearly-empty stream

Profiler annotations:

- `CrossStep_Fwd`
  - `tid 20`: `16` calls
  - `tid 24`: `15` calls
- `CrossStep_Bwd`
  - `tid 20`: `16` calls
  - `tid 24`: `15` calls

Interpretation:

- this is the first version that matches the paper's intended **per-step stream ownership** much better
- forward and backward of each step now stay on the same stream
- adjacent steps are distributed across alternating streams, which is what PyTorch autograd needs for overlap

### Performance Result at 32 Steps

Settings:

- model: `EqM-B/2`
- checkpoint: `EqM/checkpoints/EqM-B-2.pt`
- `--ebm dot`
- single GPU on RTX 3090
- `num-fid-samples=2`
- `global-batch-size=2`
- `num-sampling-steps=32`

Benchmark pair:

- sequential baseline: `992.301 ms`
- fixed `stream_approx`: `854.118 ms`
- speedup: about `1.162x`
- drift vs sequential:
  - `rel_l2 = 0.106247`

Interpretation:

- the fixed scheduler now produces a **real speedup**
- the method is also clearly **approximate**, with non-trivial drift at this setting
- this is much closer to the paper's intended tradeoff than the previous exact or broken approximate implementations

## Update: Benchmark Synchronization Was Not the Main Bottleneck

The benchmark path originally computed per-step timings inside the sampling loop, which called `end_event.synchronize()` on every step. This was fixed so step timings are now finalized only after the loop completes.

### 32-Step Result After Removing Per-Step Timing Synchronization

Settings stayed the same:

- model: `EqM-B/2`
- checkpoint: `EqM/checkpoints/EqM-B-2.pt`
- `--ebm dot`
- single GPU on RTX 3090
- `num-fid-samples=2`
- `global-batch-size=2`
- `num-sampling-steps=32`

Updated benchmark pair:

- sequential baseline: `980.731 ms`
- `stream_approx`: `856.069 ms`
- speedup: about `1.146x`
- drift vs sequential:
  - `rel_l2 = 0.159867`

Interpretation:

- removing the per-step benchmark synchronization cleaned up the measurement path
- but it did **not** unlock a materially larger speedup
- so the current limit is primarily in the runtime / GPU execution pattern, not in the timing instrumentation

## Root Cause: Heavy Work Is Split Across Streams, But Hardly Overlaps

Using the fixed `stream_approx` trace:

- `stream 20` busy time: `385.429 ms`
- `stream 24` busy time: `360.510 ms`
- union of compute-stream busy intervals: `745.620 ms`
- actual overlap between the two compute streams: only `319 us`
- overlap fraction of compute-stream union: about `0.043%`

This means:

- both streams now carry substantial heavy work
- but the GPU is still scheduling them in an almost fully alternating pattern rather than allowing deep concurrency

In other words:

- **stream placement problem**: mostly fixed
- **GPU kernel co-residency / resource-contention problem**: still dominant

The dominant kernels on both streams are the same large GEMM-heavy transformer kernels, plus many elementwise kernels, suggesting the two streams are competing for the same hardware resources and are not co-residing effectively.

## Theoretical Bound For This Workload

For the `EqM-B/2`, `--ebm dot`, `32`-step, batch-2 workload on RTX 3090:

- sequential baseline: `980.731 ms`
- compute-stream busy times:
  - `stream 20`: `385.429 ms`
  - `stream 24`: `360.510 ms`
- additional `stream 7` busy time: `59.942 ms`

Two useful bounds:

1. Practical / conservative bound:
   - assume little additional overlap is possible
   - floor is roughly total measured GPU busy time
   - upper-bound speedup is around `1.2x`

2. Optimistic / paper-style bound:
   - assume compute streams overlap nearly perfectly
   - optimistic upper-bound speedup is around `2.2x` to `2.5x`

Current achieved speedup of `~1.15x` is already much closer to the conservative bound than to the optimistic one.

## Current Best Assessment

- The paper-style method is now implemented more faithfully than before.
- The current RTX 3090 result shows a real but limited speedup (`~1.15x`).
- The main remaining barrier is not missing streams or benchmark overhead.
- The main remaining barrier is that the heavy kernels on the two compute streams do not overlap meaningfully on this GPU / workload shape.

## Resume Notes For Another Machine

If resuming on a different machine, start from:

- `cross_step_observations.md`
- `EqM/models.py`
- `EqM/sample_gd.py`

Current status to carry forward:

- `stream_approx` uses alternating per-step compute streams
- explicit EBM sampling runs with gradients enabled
- latest representative result on RTX 3090, `EqM-B/2`, `--ebm dot`, `32` steps, batch `2`:
  - sequential: `980.731 ms`
  - `stream_approx`: `856.069 ms`
  - speedup: `~1.15x`
  - drift: `rel_l2 ~0.1599`
- heavy work is distributed across both compute streams, but actual overlap remains tiny
- working hypothesis: a larger GPU like H100/H200 may improve concurrency headroom, but the current workload may still be far from the optimistic `~2.2x` bound

## Update: Canonical Mode Rename And Current Validation

The public naming in `EqM/sample_gd.py` has now been cleaned up so the CLI matches the intended paper-facing story:

- `none`
  - sequential baseline
- `stale_update`
  - old lagged/stale-update approximation baseline
- `multistream_exact`
  - exact multistream prototype
- `cross_step`
  - paper-style approximate cross-step pipeline

Backward-compatible aliases still exist, but they normalize to the new canonical names:

- `approx` -> `stale_update`
- `stream` -> `multistream_exact`
- `stream_exact` -> `multistream_exact`
- `stream_approx` -> `cross_step`
- `--cross-step` -> `--cross-step-mode cross_step`

### Validation Run Used For Current Ground Truth

Settings:

- model: `EqM-B/2`
- checkpoint: `EqM/checkpoints/EqM-B-2.pt`
- `--ebm dot`
- `--sampler gd`
- single GPU
- `num-fid-samples=2`
- `global-batch-size=2`
- `num-sampling-steps=16`
- timing only:
  - `--benchmark --compare-baseline --save-cross-step-trace --skip-save --skip-npz`

Output folders:

- `EqM/validate_none_current/`
- `EqM/validate_stale_update_current/`
- `EqM/validate_multistream_exact_current/`
- `EqM/validate_cross_step_current/`
- `EqM/validate_cross_step_alias_current/`

### Current 16-Step Comparison

| Mode | Loop ms | Rel L2 vs none | Lag distribution |
|-----:|--------:|---------------:|-----------------:|
| `none` | `608.970` | n/a | `lag=0`: `15/15` |
| `stale_update` | `621.101` | `0.012821` | `lag=0`: `2/15`, `lag=1`: `13/15` |
| `multistream_exact` | `602.165` | `0.000000` | `lag=0`: `15/15` |
| `cross_step` | `707.166` | `0.028766` | `lag=0`: `1/15`, `lag=1`: `14/15` |

### What The New Trace Confirms

The new `cross_step_trace.csv` output makes the dependency behavior explicit:

- `none`
  - every update consumes the same-step gradient
  - example:
    - `update_step=4`, `gradient_source_step=4`, `lag_steps=0`
- `multistream_exact`
  - still exact despite multistream execution
  - example:
    - `update_step=4`, `gradient_source_step=4`, `lag_steps=0`
- `stale_update`
  - keeps the old lagged-update baseline behavior
  - after warmup, updates consume the previous step's output/gradient
- `cross_step`
  - the public paper-facing mode is now visibly approximate
  - after warmup, updates consume a one-step delayed gradient
  - example:
    - `update_step=4`, `gradient_source_step=3`, `lag_steps=1`

### Alias Check

Running the public flag:

- `--cross-step`

produced:

- `benchmark_timings.csv` with `cross_step_mode = cross_step`
- `cross_step_trace.csv` with `mode = cross_step`

So the public CLI now resolves to the paper-facing mode rather than the old stale-update baseline.

## Current Conclusion

The code, CLI, and benchmark outputs are now aligned in a much cleaner way:

- `stale_update` is the approximation baseline
- `multistream_exact` is the exact systems baseline
- `cross_step` is the public paper-style approximate mode

However, this validation also shows that the current `cross_step` implementation is still only **partially** aligned with the strongest wording in the paper:

- it is clearly approximate
- it clearly uses delayed gradients
- but the measured lag is effectively **one-step delayed** in the current implementation, not an explicit two-step delayed dependency as some paper wording suggests

So the next technical step, if paper-code strictness is the goal, is **not another rename**. It is a scheduler refactor that makes the exact intended dependency distance and fwd/bwd overlap structure explicit.

## Update: Forward-Dependency Trace Shows The Paper Method Is Already Implemented

After instrumenting `EqM/sample_gd.py` with separate **forward** and **update** dependency fields, the key semantics became much clearer:

- the paper's statement is about the **forward input dependency**
- not about the sample-update lag

The new `cross_step_trace.csv` now records:

- `forward_step`
- `forward_gradient_source_step`
- `forward_lag_steps`
- `backward_step`
- `update_step`
- `update_gradient_source_step`
- `update_lag_steps`
- `stream_slot`

### Correct Interpretation

For sequential / exact execution:

- `forward_step=t` consumes the sample state produced by gradient `g_{t-1}`
- so forward lag is `1` in steady state

For the paper-style `cross_step` pipeline:

- `forward_step=t` consumes the sample state produced by gradient `g_{t-2}`
- so forward lag is `2` in steady state

The update path remains a separate concept:

- sequential / exact:
  - `update_step=t` uses `g_t`
- current `cross_step`:
  - `update_step=t` uses `g_{t-1}`

That means the earlier trace, which only logged update lag, was not sufficient to verify the paper claim.

### Raw Smoke Trace Confirmation

Using:

- `EqM-B/2`
- `EqM/checkpoints/EqM-B-2.pt`
- `--ebm dot`
- `--sampler gd`
- `num-sampling-steps=8`

the current `cross_step_trace.csv` shows:

- `forward_step=1`, `forward_gradient_source_step=0`, `forward_lag_steps=1`
- `forward_step=2`, `forward_gradient_source_step=0`, `forward_lag_steps=2`
- `forward_step=3`, `forward_gradient_source_step=1`, `forward_lag_steps=2`
- `forward_step=4`, `forward_gradient_source_step=2`, `forward_lag_steps=2`

So after warmup, the implementation is already following:

- `fwd_t <- g_{t-2}`

which is the paper's stated dependency rule.

## Update: Focused Paper Benchmark Sweep

Added benchmark driver:

- `EqM/run_paper_cross_step_bench.sh`

Sweep settings:

- model: `EqM-B/2`
- checkpoint: `EqM/checkpoints/EqM-B-2.pt`
- `--ebm dot`
- `--sampler gd`
- modes:
  - `none`
  - `multistream_exact`
  - `cross_step`
- step counts:
  - `8`, `16`, `32`, `64`
- timing-only options:
  - `--benchmark --save-cross-step-trace --skip-save --skip-npz`
- for non-`none` modes:
  - `--compare-baseline`

Output folders:

- `EqM/bench_none_paper_s8/`
- `EqM/bench_none_paper_s16/`
- `EqM/bench_none_paper_s32/`
- `EqM/bench_none_paper_s64/`
- `EqM/bench_multistream_exact_paper_s8/`
- `EqM/bench_multistream_exact_paper_s16/`
- `EqM/bench_multistream_exact_paper_s32/`
- `EqM/bench_multistream_exact_paper_s64/`
- `EqM/bench_cross_step_paper_s8/`
- `EqM/bench_cross_step_paper_s16/`
- `EqM/bench_cross_step_paper_s32/`
- `EqM/bench_cross_step_paper_s64/`

### Sweep Results

| Steps | None ms | Exact ms | Exact speedup | Exact rel L2 | Cross-Step ms | Cross-Step speedup | Cross-Step rel L2 | Cross-Step fwd lag |
|------:|--------:|---------:|--------------:|-------------:|--------------:|-------------------:|------------------:|-------------------:|
| 8 | 401.154 | 403.670 | 0.994x | 0.000000 | 382.476 | 1.049x | 0.013492 | 1-2 |
| 16 | 611.437 | 596.492 | 1.025x | 0.000000 | 539.767 | 1.133x | 0.029408 | 1-2 |
| 32 | 992.086 | 997.416 | 0.995x | 0.000000 | 850.204 | 1.167x | 0.158533 | 1-2 |
| 64 | 1768.240 | 1776.269 | 0.995x | 0.000000 | 1489.255 | 1.187x | 0.717804 | 1-2 |

### Lag Distributions At 32 Steps

`none`:

- forward lag:
  - `-1`: `1`
  - `1`: `30`
- update lag:
  - `0`: `31`

`multistream_exact`:

- forward lag:
  - `-1`: `1`
  - `1`: `30`
- update lag:
  - `0`: `31`

`cross_step`:

- forward lag:
  - `-1`: `1`
  - `1`: `1`
  - `2`: `29`
- update lag:
  - `0`: `1`
  - `1`: `30`

Interpretation:

- warmup behavior accounts for the small number of `1`-lag forward rows in `cross_step`
- the steady state is overwhelmingly:
  - forward lag `2`
  - update lag `1`

That is the expected pattern for the paper method as implemented in this EqM codebase.

## Revised Current Conclusion

The deeper instrumentation changes the conclusion materially:

- the current canonical `cross_step` path is already implementing the paper-style **forward** dependency pattern in steady state
- the earlier claim that it was only one-step delayed was an artifact of tracing **update** lag instead of **forward** lag
- the method now has benchmark evidence of real speedup on the current checkpoint:
  - about `1.05x` at `8` steps
  - about `1.13x` at `16` steps
  - about `1.17x` at `32` steps
  - about `1.19x` at `64` steps

The real caveat is no longer semantic mismatch. It is the quality/speed tradeoff:

- speedup improves with more steps
- but drift also grows rapidly with more steps

So the new target should be:

1. treat the current `cross_step` scheduler as the paper-style implementation,
2. benchmark and present it using **forward lag** as the correctness signal,
3. focus the next optimization work on improving the accuracy/speed tradeoff rather than chasing a scheduler semantic fix.

## Update: Why The Speedup Is Still Low

To investigate the current speedup ceiling more rigorously, added:

- `EqM/analyze_profiler_trace.py`

This script analyzes a `torch.profiler` trace and reports:

- stage-level annotation totals
- synchronization counts
- stream busy time
- top-2 stream overlap
- dominant kernel durations
- a simple stage-imbalance upper bound for `cross_step`

### Clean Profile Traces Used

All runs used:

- `EqM-B/2`
- `EqM/checkpoints/EqM-B-2.pt`
- `--ebm dot`
- `--sampler gd`
- `num-fid-samples=2`
- `global-batch-size=2`
- `num-sampling-steps=32`

Traces:

- sequential baseline:
  - `EqM/log/profiler/god2_2887120.1776204463136667774.pt.trace.json`
- exact multistream:
  - `EqM/log/profiler/god2_2887723.1776204927266591439.pt.trace.json`
- paper-style `cross_step`:
  - `EqM/log/profiler/god2_2887271.1776204511728743956.pt.trace.json`

## Finding 1: Stage Imbalance Limits Theoretical Speedup

From the clean `cross_step` trace:

- `CrossStep_Fwd`: `1440.362 ms`
- `CrossStep_Bwd`: `459.160 ms`

This yields a simple pipeline upper bound:

- `(F + B) / max(F, B) ~= 1.319x`

Interpretation:

- the current EqM workload is **not** a balanced `F ~= B` pipeline
- so near-`2x` speedup is not realistic on this path even with perfect overlap
- the measured benchmark results:
  - `1.049x` at `8` steps
  - `1.133x` at `16` steps
  - `1.167x` at `32` steps
  - `1.187x` at `64` steps
  are already a substantial fraction of the workload-specific ceiling

## Finding 2: Actual Stream Overlap Is Almost Zero

From the clean `cross_step` trace:

- stream `20` busy time: `381.573 ms`
- stream `24` busy time: `358.076 ms`
- union of top-2 compute streams: `739.645 ms`
- actual overlap: `0.003776 ms`
- overlap fraction: `0.00000510`

Interpretation:

- the scheduler does place work on two compute streams
- but the heavy kernels on those streams are almost perfectly **alternating**, not co-residing
- the speedup therefore comes mainly from dependency relaxation and partial pipeline effects, not from deep concurrent execution

This is the strongest systems-level explanation for the low speedup.

## Finding 3: The Dominant Kernels Are The Same On Both Streams

Across `none`, `multistream_exact`, and `cross_step`, the top kernels are nearly identical:

- large CUTLASS GEMMs
- `aten::mm`
- `aten::addmm`
- `aten::bmm`
- a few large copy / elementwise kernels

This means the two `cross_step` compute streams are competing with each other using the same resource-heavy transformer kernels, rather than pairing compute-heavy work with a qualitatively different stage that overlaps well.

Practical implication:

- the current low speedup is better explained by **resource contention / poor kernel co-residency**
- not by missing streams
- and not by the paper method being implemented incorrectly

## Comparison Against Baselines

Sequential (`none`):

- one dominant compute stream: `stream 7`
- total GPU busy time on that stream: `800.185 ms`

Exact multistream (`multistream_exact`):

- dominant compute stream still effectively collapses to `stream 20`
- `stream 7` only carries smaller leftover work
- top-2 overlap is effectively zero

Paper-style `cross_step`:

- heavy work is split across `stream 20` and `stream 24`
- but measured top-2 overlap is still effectively zero

So:

- `multistream_exact` proves that “having another stream” is not enough
- `cross_step` is the only mode that gets meaningful speedup
- but that speedup is constrained by imbalance and by near-zero compute-stream co-residency

## Current Best Explanation

The current `cross_step` speedup is low because of a combination of:

1. **stage imbalance**
   - forward is much heavier than backward
   - hard upper bound is only about `1.32x`
2. **near-zero real overlap**
   - the two compute streams are busy, but almost never simultaneously
3. **same-kernel resource contention**
   - both streams run the same large GEMM-heavy transformer kernels
   - the GPU schedules them almost fully serially / alternately

That means the current result is not surprising:

- the semantic implementation is already paper-aligned
- the system ceiling of this workload is simply much lower than the draft paper's near-`2x` framing would suggest

## Next Optimization Direction

If we want more speedup from this EqM path, the next step is **not** another semantic scheduler fix.

The next step should be one of:

1. reduce the forward/backward imbalance
2. change the overlap granularity so kernels from adjacent steps can co-reside better
3. restructure the work so the two streams do not launch the same largest GEMM kernels at the same time

Without changing one of those conditions, the current `cross_step` path is unlikely to move far beyond the `~1.1x` to `~1.2x` range on this GPU/workload.

## Update: CFG Ablation Sweep (cfg_scale=1.0)

Hypothesis under test: classifier-free guidance doubles the forward batch (`forward_with_cfg_energy` does `torch.cat([x, x])`), so it should be the dominant cause of F/B imbalance. Turning CFG off should rebalance F and B, which would raise the pipeline ceiling and should improve Cross-Step speedup.

Driver: `EqM/run_nocfg_bench.sh`
Settings: same as `run_paper_cross_step_bench.sh` plus `--cfg-scale 1.0`.
Modes: `none`, `cross_step`. Steps: 16, 32, 64. Batch 2, `--ebm dot`, `EqM-B/2`, RTX 3090.

### Timing Sweep

| Steps | none cfg=4 ms | none cfg=1 ms | cross_step cfg=4 ms | cross_step cfg=1 ms | speedup cfg=4 | speedup cfg=1 |
|------:|--------------:|--------------:|--------------------:|--------------------:|--------------:|--------------:|
| 16    | 611.437       | 438.077       | 539.767             | 440.353             | 1.133x        | 0.995x        |
| 32    | 992.086       | 696.393       | 850.204             | 707.705             | 1.167x        | 0.984x        |
| 64    | 1768.240      | 1252.885      | 1489.255            | 1239.463            | 1.187x        | 1.011x        |

Drift at cfg=1 is lower than at cfg=4 (rel L2 at s=32 goes from `0.159` to `0.055`), as expected from smaller gradient magnitudes, but speedup evaporated.

### Profiler at cfg=1, s=32, cross_step

Trace: `EqM/log/profiler/god2_2894964.1776211532543751832.pt.trace.json`

Stage-level annotations:

- `CrossStep_Fwd`: `746.310 ms`
- `CrossStep_Bwd`: `461.092 ms`
- `(F+B)/max(F,B)` ceiling: `1.618x`

Comparison with cfg=4 trace:

| Quantity            | cfg=4    | cfg=1    |
|---------------------|---------:|---------:|
| `CrossStep_Fwd`     | 1440.362 | 746.310  |
| `CrossStep_Bwd`     | 459.160  | 461.092  |
| F/B ratio           | 3.14     | 1.62     |
| Pipeline ceiling    | 1.319x   | 1.618x   |
| Top-2 stream overlap| ~0       | ~0       |
| Achieved speedup    | 1.167x   | 0.984x   |
| % of ceiling reached| ~88%     | ~60%     |

### Interpretation

The CFG hypothesis is **half confirmed and half refuted**.

Confirmed:

- CFG is the dominant driver of the F/B imbalance.
- Turning it off cuts `CrossStep_Fwd` almost exactly in half (1440 -> 746) while leaving `CrossStep_Bwd` essentially unchanged (459 -> 461).
- Pipeline ceiling therefore rises from `1.32x` to `1.62x`.

Refuted:

- Raising the ceiling did not raise the realized speedup. Instead it dropped to roughly parity.
- Top-2 stream overlap is still ~0, same as cfg=4. Nothing new is actually co-executing.

### Corrected Mental Model

The realized Cross-Step speedup on this workload does not come from F/B rebalancing or from true kernel-level overlap. It comes from **filling launch gaps and sync bubbles** between steps:

- At cfg=4, per-step sequential cost is ~31 ms, leaving more absolute idle time for the two-stream pipeline to hide.
- At cfg=1, per-step sequential cost drops to ~22 ms. The absolute bubble shrinks, but the fixed overhead of the Cross-Step machinery (stream creation, event record/wait, Python bookkeeping, alternating-step scheduling) does not shrink proportionally, so it consumes the remaining gap.

Consequently:

- cfg=4 is actually the more favorable Cross-Step regime on this GPU, despite having the lower pipeline ceiling.
- A higher ceiling (cfg=1) does not translate into more speedup when the underlying mechanism is bubble filling rather than kernel co-residency.

### Revised Next Direction

The earlier three-item list (reduce F/B imbalance, change overlap granularity, avoid same-kernel contention) should be narrowed:

- Item 1 (reduce F/B imbalance) is now downgraded. The profiler shows the ceiling moves but the realized speedup does not follow.
- Item 2 and Item 3 become the only realistic paths to beat the current `~1.2x` ceiling on a 3090.
- Any further CFG-related restructuring (e.g., splitting cond and uncond into two adjacent pipeline stages) should be evaluated against cfg=4 baseline, since that is where Cross-Step currently wins. Turning CFG off is not a useful knob for improving Cross-Step on this workload.

## Update: Cross-Step Ports to ebm-imp and ebm-cmp (random weights)

Ported the EqM `sample_gd.py` Cross-Step pipeline to two CNN-based EBM workloads to test whether a different model family (ResNet128 vs ViT, CNN conv vs attention, no CFG) would escape the `~1.2x` speedup ceiling observed on EqM.

Harness: `ebm-imp/cross_step_demo.py` and `ebm-cmp/cross_step_demo.py`. Same pipeline shape as EqM (two streams, forward lag=2, update lag=1, warmup step 0). Random spec-norm weights — valid for timing, drift is small but non-zero (gradients are non-trivial). Driven by `run_cross_step_bench.sh` at batch=16, steps=16/32/64/128.

### Timings (seq vs cross_step, ms)

| steps | imp seq | imp cs | imp speedup | cmp seq | cmp cs | cmp speedup |
|------:|--------:|-------:|------------:|--------:|-------:|------------:|
| 16    | ~       | ~      | ~1.10x      | 344.0   | 285.5  | 1.21x       |
| 32    | ~       | ~      | ~1.11x      | 632.8   | 549.1  | 1.15x       |
| 64    | ~       | ~      | ~1.10x      | 1227.6  | 1072.0 | 1.15x       |
| 128   | ~       | ~      | ~1.10x      | 2425.6  | 2120.8 | 1.14x       |

### Profile at s=32 (cmp, record_annotations on)

- `CrossStep_Fwd`: 604.0 ms (64 occurrences = 32 steps x 2 streams)
- `CrossStep_Bwd`: 302.4 ms
- F/B ratio: 2.0 -> pipeline ceiling 1.50x
- Top-2 stream overlap fraction: 0.334 (real co-residency, unlike EqM's ~0)
- Dominant kernels: implicit_gemm_tf32 fprop, Winograd, cutlass dgrad, NHWC<->NCHW layout kernels
- `cudaStreamWaitEvent`: 32 waits, 0.069 ms total -> sync cost negligible

### Comparison to imp (s=32 profile from earlier run)

- imp F/B ratio: ~5.35, ceiling ~1.19x, overlap ~28%, achieved ~1.11x
- cmp F/B ratio: 2.0, ceiling 1.50x, overlap 33%, achieved 1.15x
- cmp has a much better F/B balance than imp (smaller conv stack -> smaller bwd graph relative to fwd), yet realized speedup only inches up from 1.11x to 1.15x.

### Interpretation

Ports to two CNN workloads reproduce the EqM finding: **realized speedup on RTX 3090 sits at 1.1x-1.2x regardless of F/B ratio, overlap fraction, or workload family**.

- cmp has `2x` higher F/B balance (ceiling 1.50x vs imp's 1.19x) and `1.2x` more kernel overlap (33% vs 28%) than imp, but closes only 30% of the extra ceiling room (1.15x vs 1.11x).
- This is the same pattern as the EqM CFG ablation: raising the ceiling does not raise realized speedup.
- Conclusion consistent with earlier note: on this GPU the Cross-Step speedup is dominated by **bubble filling** (relaxing step-to-step dependencies so the scheduler can interleave launches), not by kernel co-residency or F/B rebalancing.
- Weight-deep-clone hypothesis in imp was refuted: removing `weights.clone()` in `ebm-imp/models_pt.py:47` left speedup unchanged. The `direct_copy_kernel` time came from NHWC<->NCHW layout conversions inside the forward, not the clone.

### Bottom line

Across three model families (ViT+CFG, ResNet128 with shallow-copy weights, ResNet128 with dict-of-weights), the paper-claimed `~2x` speedup does not materialize on a 3090. Absolute ceiling given the 33%-overlap, 1.5x-F/B regime here is ~1.15x. To approach the paper's number would require either:
1. An H100/A100-class GPU where same-kernel co-residency on two streams is not throttled.
2. A workload where F and B share almost no kernel types (e.g., deliberately different mat shapes or activation kernels per stream) to force the scheduler to co-issue.
3. Sub-step granularity fusion (merge fwd/bwd into a single fused CUDA graph per pair of steps) rather than stream-level alternation.

Further Cross-Step tuning on this hardware is a poor investment; path (3) is the most promising engineering direction if pursued.
