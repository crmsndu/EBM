"""Cross-Step sampling port for ebm-imp ResNet128 EBM.

Minimal harness that mirrors EqM/sample_gd.py's Cross-Step pipeline on the
ebm-imp Langevin-style sampler. Runs with random weights — gives valid
speedup / overlap measurements. Drift vs sequential is only meaningful when
weights produce non-trivial gradients (check with `--compare-baseline`).
"""

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.profiler import profile, record_function, ProfilerActivity

import models_pt
import utils_pt
from utils_pt import FLAGS


def build_model_and_weights(device, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    FLAGS.spec_norm = True
    FLAGS.cclass = True
    FLAGS.use_attention = False
    model = models_pt.ResNet128(num_filters=64, num_channels=3, train=False)
    weights = model.construct_weights(scope='')
    for grp in weights.values():
        for k, t in list(grp.items()):
            if isinstance(t, torch.Tensor):
                grp[k] = t.to(device).detach().requires_grad_(False)
    return model, weights


def init_sample(batch_size, device, seed):
    rng = np.random.default_rng(seed)
    lx = rng.permutation(1000)[:batch_size]
    labels = torch.from_numpy(np.eye(1000, dtype=np.float32)[lx]).to(device)
    x = torch.from_numpy(
        rng.uniform(0, 1, size=(batch_size, 128, 128, 3)).astype(np.float32)
    ).to(device)
    x = x + torch.randn_like(x) * 0.005
    return x, labels


def _run_fwd_bwd(model, x_detached, weights, labels):
    """One fwd+bwd. Returns (grad, x_with_req_grad)."""
    x = x_detached.clone().detach().requires_grad_(True)
    energy = model.forward(x, weights, label=labels, reuse=True,
                           stop_at_grad=False, stop_batch=True)
    grad = torch.autograd.grad(energy.sum(), x)[0]
    return grad


def sample_sequential(model, weights, labels, x_init, num_steps, lr, device,
                      record_annotations=False):
    """Exact sequential Langevin-style sampler. Returns final x."""
    x = x_init
    # Step 0 (warmup, exact, matches original demo's pre-loop block)
    if record_annotations:
        with record_function("Seq_Step"):
            with record_function("Seq_Fwd"):
                x_req = x.clone().detach().requires_grad_(True)
                energy = model.forward(x_req, weights, label=labels, reuse=True,
                                       stop_at_grad=False, stop_batch=True)
            with record_function("Seq_Bwd"):
                grad = torch.autograd.grad(energy.sum(), x_req)[0]
    else:
        grad = _run_fwd_bwd(model, x, weights, labels)
    x = (x - lr * grad).clamp(0.0, 1.0).detach()

    for _ in range(num_steps):
        if record_annotations:
            with record_function("Seq_Step"):
                with record_function("Seq_Fwd"):
                    x_req = x.clone().detach().requires_grad_(True)
                    energy = model.forward(x_req, weights, label=labels, reuse=True,
                                           stop_at_grad=False, stop_batch=True)
                with record_function("Seq_Bwd"):
                    grad = torch.autograd.grad(energy.sum(), x_req)[0]
        else:
            grad = _run_fwd_bwd(model, x, weights, labels)
        x = (x - lr * grad).clamp(0.0, 1.0).detach()
    return x


def sample_cross_step(model, weights, labels, x_init, num_steps, lr, device,
                      trace_rows=None, record_annotations=False):
    """Paper-style Cross-Step: alternating streams, forward lag=2, update lag=1."""
    streams = [torch.cuda.Stream(device=device) for _ in range(2)]
    default_stream = torch.cuda.current_stream(device=device)

    def launch_async(x_detached, step_idx):
        stream = streams[step_idx % 2]
        done = torch.cuda.Event()
        with torch.cuda.stream(stream):
            if record_annotations:
                with record_function("CrossStep_Fwd"):
                    x_req = x_detached.clone().detach().requires_grad_(True)
                    energy = model.forward(x_req, weights, label=labels, reuse=True,
                                           stop_at_grad=False, stop_batch=True)
                with record_function("CrossStep_Bwd"):
                    grad = torch.autograd.grad(energy.sum(), x_req)[0]
            else:
                x_req = x_detached.clone().detach().requires_grad_(True)
                energy = model.forward(x_req, weights, label=labels, reuse=True,
                                       stop_at_grad=False, stop_batch=True)
                grad = torch.autograd.grad(energy.sum(), x_req)[0]
            done.record(stream)
        return {"step": step_idx, "grad": grad, "done": done,
                "stream_slot": step_idx % 2}

    # Warmup step 0: exact.
    step0 = launch_async(x_init, 0)
    default_stream.wait_event(step0["done"])
    grad_warm = step0["grad"]
    if trace_rows is not None:
        trace_rows.append({"mode": "cross_step", "forward_step": 0,
                           "forward_grad_source": -1, "forward_lag": -1,
                           "update_step": 0, "update_grad_source": 0,
                           "update_lag": 0, "stream_slot": step0["stream_slot"]})
    x_curr = (x_init - lr * grad_warm).clamp(0.0, 1.0).detach()
    lag_grad = grad_warm
    lag_grad_step = 0

    if num_steps == 0:
        return x_curr

    # Launch step 1 async (will produce grad_1, used for step 2's update).
    pending = launch_async(x_curr, 1)
    if trace_rows is not None:
        trace_rows.append({"mode": "cross_step", "forward_step": 1,
                           "forward_grad_source": 0, "forward_lag": 1,
                           "update_step": None, "update_grad_source": None,
                           "update_lag": None, "stream_slot": pending["stream_slot"]})

    for step in range(1, num_steps):
        # Build next x using currently-held lag_grad (= g_{step-1}).
        next_x = (x_curr - lr * lag_grad).clamp(0.0, 1.0).detach()

        if trace_rows is not None:
            trace_rows.append({"mode": "cross_step", "forward_step": None,
                               "forward_grad_source": None, "forward_lag": None,
                               "update_step": step, "update_grad_source": lag_grad_step,
                               "update_lag": step - lag_grad_step,
                               "stream_slot": pending["stream_slot"]})

        # Launch the next-next forward on the alternate stream (step+1).
        next_pending = None
        if step < num_steps - 1:
            next_pending = launch_async(next_x, step + 1)
            if trace_rows is not None:
                trace_rows.append({"mode": "cross_step", "forward_step": step + 1,
                                   "forward_grad_source": step - 1,
                                   "forward_lag": 2,
                                   "update_step": None, "update_grad_source": None,
                                   "update_lag": None,
                                   "stream_slot": next_pending["stream_slot"]})

        # Wait on pending to consume its grad for the upcoming update.
        default_stream.wait_event(pending["done"])
        lag_grad = pending["grad"]
        lag_grad_step = pending["step"]
        x_curr = next_x
        pending = next_pending

    # Final update using the last produced lag grad.
    x_curr = (x_curr - lr * lag_grad).clamp(0.0, 1.0).detach()
    if trace_rows is not None:
        trace_rows.append({"mode": "cross_step", "forward_step": None,
                           "forward_grad_source": None, "forward_lag": None,
                           "update_step": num_steps, "update_grad_source": lag_grad_step,
                           "update_lag": num_steps - lag_grad_step,
                           "stream_slot": -1})
    return x_curr


def _rel_l2(a, b):
    diff = (a - b).flatten()
    denom = b.flatten().norm().clamp_min(1e-12)
    return (diff.norm() / denom).item()


def run(args):
    device = torch.device('cuda')
    out_dir = Path(args.folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, weights = build_model_and_weights(device, args.seed)
    x_init, labels = init_sample(args.batch_size, device, args.seed)

    # Warmup GPU: one small run to stabilize timings (weights deep-clone cost
    # amortizes a bit, cudnn algo selection settles).
    with torch.no_grad():
        _ = model.forward(x_init.clone().detach().requires_grad_(True),
                          weights, label=labels, reuse=True,
                          stop_at_grad=False, stop_batch=True)
    torch.cuda.synchronize()

    profiler_ctx = None
    if args.profile:
        profiler_ctx = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
            with_stack=False,
            on_trace_ready=torch.profiler.tensorboard_trace_handler(str(out_dir / 'profiler')),
        )

    trace_rows = [] if args.save_trace else None
    loop_ms = None
    x_final = None

    def _do_main():
        nonlocal loop_ms, x_final
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        if args.cross_step_mode == 'none':
            x_final = sample_sequential(model, weights, labels, x_init,
                                        args.num_steps, args.step_lr, device,
                                        record_annotations=args.profile)
        elif args.cross_step_mode == 'cross_step':
            x_final = sample_cross_step(model, weights, labels, x_init,
                                        args.num_steps, args.step_lr, device,
                                        trace_rows=trace_rows,
                                        record_annotations=args.profile)
        else:
            raise ValueError(f"unknown cross_step_mode {args.cross_step_mode}")
        end.record()
        torch.cuda.synchronize()
        loop_ms = start.elapsed_time(end)

    if profiler_ctx is not None:
        with profiler_ctx:
            _do_main()
    else:
        _do_main()

    print(f"[benchmark] mode={args.cross_step_mode} steps={args.num_steps} "
          f"batch={args.batch_size} loop_ms={loop_ms:.3f}")

    if args.benchmark:
        with open(out_dir / 'benchmark_timings.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['mode', 'num_steps', 'batch_size', 'loop_ms'])
            w.writerow([args.cross_step_mode, args.num_steps, args.batch_size,
                        f"{loop_ms:.6f}"])

    if args.save_trace and trace_rows is not None:
        with open(out_dir / 'cross_step_trace.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(trace_rows[0].keys()))
            w.writeheader()
            w.writerows(trace_rows)

    if args.compare_baseline and args.cross_step_mode != 'none':
        # Re-run sequential with identical init for drift comparison.
        x_init_ref, labels_ref = init_sample(args.batch_size, device, args.seed)
        torch.cuda.synchronize()
        x_ref = sample_sequential(model, weights, labels_ref, x_init_ref,
                                  args.num_steps, args.step_lr, device,
                                  record_annotations=False)
        torch.cuda.synchronize()
        drift = _rel_l2(x_final, x_ref)
        print(f"[benchmark] drift rel_l2={drift:.6f}")
        with open(out_dir / 'cross_step_drift.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['rel_l2', 'max_abs', 'mean_abs'])
            w.writerow([f"{drift:.8f}",
                        (x_final - x_ref).abs().max().item(),
                        (x_final - x_ref).abs().mean().item()])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-steps', type=int, default=32,
                        help='Sampling steps after the initial warmup step.')
    parser.add_argument('--step-lr', type=float, default=180.0)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cross-step-mode', choices=['none', 'cross_step'],
                        default='none')
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--compare-baseline', action='store_true')
    parser.add_argument('--save-trace', action='store_true')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--folder', type=str, default='bench_imp_tmp')
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()
