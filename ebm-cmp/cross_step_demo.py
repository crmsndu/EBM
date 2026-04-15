"""Cross-Step sampling port for ebm-cmp ResNet128 EBM.

Mirrors the ebm-imp cross_step_demo harness. Runs with random weights —
speedup/overlap numbers are valid; drift is meaningful because random
spec-norm weights still produce non-trivial gradients.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.profiler import profile, record_function, ProfilerActivity

from models_pt import ResNet128


def _randomize_any_tensors(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            _randomize_any_tensors(v)
        return
    if isinstance(obj, (list, tuple)):
        for v in obj:
            _randomize_any_tensors(v)
        return
    t = obj.data if isinstance(obj, torch.nn.Parameter) else (obj if torch.is_tensor(obj) else None)
    if t is None or not t.is_floating_point():
        return
    with torch.no_grad():
        if t.ndim >= 2:
            torch.nn.init.kaiming_normal_(t)
        else:
            t.normal_(mean=0.0, std=0.02)


def _move_any(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device).detach().requires_grad_(False)
    if isinstance(obj, dict):
        return {k: _move_any(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_move_any(v, device) for v in obj)
    return obj


def build(device, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ResNet128(num_channels=3, num_filters=64)
    weights = model.construct_weights('context_0')
    _randomize_any_tensors(weights)
    weights = _move_any(weights, device)
    return model, weights


def init_sample(batch, device, seed):
    rng = np.random.default_rng(seed)
    ls = rng.permutation(1000)[:batch]
    labels = torch.from_numpy(np.eye(1000, dtype=np.float32)[ls]).to(device)
    x = torch.from_numpy(rng.uniform(0, 1, size=(batch, 128, 128, 3)).astype(np.float32)).to(device)
    return x, labels


def _to_nchw(x):
    if x.shape[-1] == 3:
        return x.permute(0, 3, 1, 2).contiguous()
    return x


def _run_fwd_bwd(model, x_detached, weights, labels):
    x = x_detached.clone().detach().requires_grad_(True)
    x_nchw = _to_nchw(x)
    energy = model.forward(x_nchw, weights, label=labels, reuse=True,
                           stop_at_grad=False, stop_batch=True)
    grad = torch.autograd.grad(energy.sum(), x)[0]
    return grad


def sample_sequential(model, weights, labels, x_init, num_steps, lr, device,
                      record_annotations=False):
    x = x_init
    for i in range(num_steps + 1):  # +1 for warmup-style first step (to match imp)
        if record_annotations:
            with record_function("Seq_Step"):
                with record_function("Seq_Fwd"):
                    x_req = x.clone().detach().requires_grad_(True)
                    x_nchw = _to_nchw(x_req)
                    energy = model.forward(x_nchw, weights, label=labels, reuse=True,
                                           stop_at_grad=False, stop_batch=True)
                with record_function("Seq_Bwd"):
                    grad = torch.autograd.grad(energy.sum(), x_req)[0]
        else:
            grad = _run_fwd_bwd(model, x, weights, labels)
        x = (x - lr * grad).clamp(0.0, 1.0).detach()
    return x


def sample_cross_step(model, weights, labels, x_init, num_steps, lr, device,
                      trace_rows=None, record_annotations=False):
    streams = [torch.cuda.Stream(device=device) for _ in range(2)]
    default_stream = torch.cuda.current_stream(device=device)

    def launch_async(x_detached, step_idx):
        stream = streams[step_idx % 2]
        done = torch.cuda.Event()
        with torch.cuda.stream(stream):
            if record_annotations:
                with record_function("CrossStep_Fwd"):
                    x_req = x_detached.clone().detach().requires_grad_(True)
                    x_nchw = _to_nchw(x_req)
                    energy = model.forward(x_nchw, weights, label=labels, reuse=True,
                                           stop_at_grad=False, stop_batch=True)
                with record_function("CrossStep_Bwd"):
                    grad = torch.autograd.grad(energy.sum(), x_req)[0]
            else:
                x_req = x_detached.clone().detach().requires_grad_(True)
                x_nchw = _to_nchw(x_req)
                energy = model.forward(x_nchw, weights, label=labels, reuse=True,
                                       stop_at_grad=False, stop_batch=True)
                grad = torch.autograd.grad(energy.sum(), x_req)[0]
            done.record(stream)
        return {"step": step_idx, "grad": grad, "done": done, "stream_slot": step_idx % 2}

    step0 = launch_async(x_init, 0)
    default_stream.wait_event(step0["done"])
    grad_warm = step0["grad"]
    if trace_rows is not None:
        trace_rows.append({"forward_step": 0, "forward_lag": -1,
                           "update_step": 0, "update_lag": 0,
                           "stream_slot": step0["stream_slot"]})
    x_curr = (x_init - lr * grad_warm).clamp(0.0, 1.0).detach()
    lag_grad, lag_grad_step = grad_warm, 0

    if num_steps == 0:
        return x_curr

    pending = launch_async(x_curr, 1)
    if trace_rows is not None:
        trace_rows.append({"forward_step": 1, "forward_lag": 1,
                           "update_step": None, "update_lag": None,
                           "stream_slot": pending["stream_slot"]})

    for step in range(1, num_steps):
        next_x = (x_curr - lr * lag_grad).clamp(0.0, 1.0).detach()
        if trace_rows is not None:
            trace_rows.append({"forward_step": None, "forward_lag": None,
                               "update_step": step, "update_lag": step - lag_grad_step,
                               "stream_slot": pending["stream_slot"]})
        next_pending = None
        if step < num_steps - 1:
            next_pending = launch_async(next_x, step + 1)
            if trace_rows is not None:
                trace_rows.append({"forward_step": step + 1, "forward_lag": 2,
                                   "update_step": None, "update_lag": None,
                                   "stream_slot": next_pending["stream_slot"]})
        default_stream.wait_event(pending["done"])
        lag_grad = pending["grad"]
        lag_grad_step = pending["step"]
        x_curr = next_x
        pending = next_pending

    x_curr = (x_curr - lr * lag_grad).clamp(0.0, 1.0).detach()
    if trace_rows is not None:
        trace_rows.append({"forward_step": None, "forward_lag": None,
                           "update_step": num_steps, "update_lag": num_steps - lag_grad_step,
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

    model, weights = build(device, args.seed)
    x_init, labels = init_sample(args.batch_size, device, args.seed)

    with torch.no_grad():
        _ = model.forward(_to_nchw(x_init.clone().detach().requires_grad_(True)),
                          weights, label=labels, reuse=True,
                          stop_at_grad=False, stop_batch=True)
    torch.cuda.synchronize()

    trace_rows = [] if args.save_trace else None
    loop_ms, x_final = None, None

    def _do_main():
        nonlocal loop_ms, x_final
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        if args.cross_step_mode == 'none':
            x_final = sample_sequential(model, weights, labels, x_init,
                                        args.num_steps, args.step_lr, device,
                                        record_annotations=args.profile)
        else:
            x_final = sample_cross_step(model, weights, labels, x_init,
                                        args.num_steps, args.step_lr, device,
                                        trace_rows=trace_rows,
                                        record_annotations=args.profile)
        end.record()
        torch.cuda.synchronize()
        loop_ms = start.elapsed_time(end)

    if args.profile:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     record_shapes=False, with_stack=False,
                     on_trace_ready=torch.profiler.tensorboard_trace_handler(str(out_dir / 'profiler'))):
            _do_main()
    else:
        _do_main()

    print(f"[benchmark] mode={args.cross_step_mode} steps={args.num_steps} "
          f"batch={args.batch_size} loop_ms={loop_ms:.3f}")

    if args.benchmark:
        with open(out_dir / 'benchmark_timings.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['mode', 'num_steps', 'batch_size', 'loop_ms'])
            w.writerow([args.cross_step_mode, args.num_steps, args.batch_size, f"{loop_ms:.6f}"])

    if trace_rows is not None:
        with open(out_dir / 'cross_step_trace.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(trace_rows[0].keys()))
            w.writeheader()
            w.writerows(trace_rows)

    if args.compare_baseline and args.cross_step_mode != 'none':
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
    p = argparse.ArgumentParser()
    p.add_argument('--num-steps', type=int, default=32)
    p.add_argument('--step-lr', type=float, default=170.0)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cross-step-mode', choices=['none', 'cross_step'], default='none')
    p.add_argument('--benchmark', action='store_true')
    p.add_argument('--compare-baseline', action='store_true')
    p.add_argument('--save-trace', action='store_true')
    p.add_argument('--profile', action='store_true')
    p.add_argument('--folder', type=str, default='bench_cmp_tmp')
    run(p.parse_args())


if __name__ == '__main__':
    main()
