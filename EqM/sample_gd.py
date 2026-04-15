# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
A minimal sampling script for EqM using PyTorch DDP.
Modified to include PyTorch Profiler for Algorithmic Intensity analysis.
"""
import math
import torch
# the first flag below was False when we tested this script but True makes A100 training a lot faster:
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.datasets import ImageFolder
from torchvision import transforms
import numpy as np
from collections import OrderedDict
from PIL import Image
from copy import deepcopy
from glob import glob
from time import time
import argparse
import logging
import os
from tqdm import tqdm
from models import EqM_models
from download import find_model
from transport import create_transport, Sampler
from diffusers.models import AutoencoderKL
from train_utils import parse_transport_args
import wandb_utils
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import torchvision.transforms.functional as TF
from torchvision.transforms.functional import to_pil_image
from pathlib import Path
import torch.nn.functional as F
import torch.nn as nn
from contextlib import nullcontext
import csv
import statistics

# ==========================================
# [Added] Import Profiler Components
# ==========================================
from torch.profiler import profile, record_function, ProfilerActivity

# ==========================================
# [Added] Import Memory Profiling Components
# ==========================================
import psutil
import gc


def get_gpu_memory_info(device):
    """Get GPU memory statistics in MB."""
    if not torch.cuda.is_available():
        return {}

    return {
        'allocated_mb': torch.cuda.memory_allocated(device) / 1024 / 1024,
        'reserved_mb': torch.cuda.memory_reserved(device) / 1024 / 1024,
        'max_allocated_mb': torch.cuda.max_memory_allocated(device) / 1024 / 1024,
        'max_reserved_mb': torch.cuda.max_memory_reserved(device) / 1024 / 1024,
    }


def get_cpu_memory_info():
    """Get CPU memory statistics in MB."""
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    return {
        'rss_mb': mem_info.rss / 1024 / 1024,  # Resident Set Size
        'vms_mb': mem_info.vms / 1024 / 1024,  # Virtual Memory Size
    }


def print_memory_stats(label, device, include_cpu=True):
    """Print memory statistics with a label."""
    gpu_mem = get_gpu_memory_info(device)
    print(f"\n[Memory @ {label}]")
    print(f"  GPU Allocated: {gpu_mem['allocated_mb']:.2f} MB")
    print(f"  GPU Reserved:  {gpu_mem['reserved_mb']:.2f} MB")
    print(f"  GPU Max Allocated: {gpu_mem['max_allocated_mb']:.2f} MB")
    print(f"  GPU Max Reserved:  {gpu_mem['max_reserved_mb']:.2f} MB")

    if include_cpu:
        cpu_mem = get_cpu_memory_info()
        print(f"  CPU RSS: {cpu_mem['rss_mb']:.2f} MB")
        print(f"  CPU VMS: {cpu_mem['vms_mb']:.2f} MB")

    return gpu_mem, get_cpu_memory_info() if include_cpu else {}


class MemoryTracker:
    """Track memory usage over time for profiling."""

    def __init__(self, device, enabled=True):
        self.device = device
        self.enabled = enabled
        self.snapshots = []
        self.step_memory = []  # Track per-step memory

    def reset_peak_stats(self):
        """Reset peak memory statistics."""
        if self.enabled and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

    def snapshot(self, label):
        """Take a memory snapshot."""
        if not self.enabled:
            return

        gpu_mem = get_gpu_memory_info(self.device)
        cpu_mem = get_cpu_memory_info()
        self.snapshots.append({
            'label': label,
            'gpu': gpu_mem,
            'cpu': cpu_mem,
            'timestamp': time()
        })

    def track_step(self, step):
        """Track memory for a sampling step."""
        if not self.enabled:
            return

        gpu_allocated = torch.cuda.memory_allocated(self.device) / 1024 / 1024
        self.step_memory.append((step, gpu_allocated))

    def print_summary(self):
        """Print memory profiling summary."""
        if not self.enabled or not self.snapshots:
            return

        print("\n" + "=" * 60)
        print(" MEMORY PROFILING SUMMARY ")
        print("=" * 60)

        # Print snapshots
        print("\n--- Memory Snapshots ---")
        print(f"{'Label':<30} {'GPU Alloc (MB)':<15} {'GPU Res (MB)':<15} {'CPU RSS (MB)':<15}")
        print("-" * 75)
        for snap in self.snapshots:
            print(f"{snap['label']:<30} {snap['gpu']['allocated_mb']:<15.2f} {snap['gpu']['reserved_mb']:<15.2f} {snap['cpu']['rss_mb']:<15.2f}")

        # Print peak memory
        if self.snapshots:
            max_gpu_alloc = max(s['gpu']['allocated_mb'] for s in self.snapshots)
            max_gpu_res = max(s['gpu']['reserved_mb'] for s in self.snapshots)
            max_cpu_rss = max(s['cpu']['rss_mb'] for s in self.snapshots)

            print("\n--- Peak Memory Usage ---")
            print(f"  Peak GPU Allocated: {max_gpu_alloc:.2f} MB")
            print(f"  Peak GPU Reserved:  {max_gpu_res:.2f} MB")
            print(f"  Peak CPU RSS:       {max_cpu_rss:.2f} MB")

        # Print step-wise stats if available
        if self.step_memory:
            step_mem_values = [m[1] for m in self.step_memory]
            print("\n--- Per-Step GPU Memory (Sampling Loop) ---")
            print(f"  Min:  {min(step_mem_values):.2f} MB")
            print(f"  Max:  {max(step_mem_values):.2f} MB")
            print(f"  Mean: {sum(step_mem_values)/len(step_mem_values):.2f} MB")

        # Final peak stats from CUDA
        if torch.cuda.is_available():
            print("\n--- CUDA Peak Stats (Session) ---")
            print(f"  Max Memory Allocated: {torch.cuda.max_memory_allocated(self.device) / 1024 / 1024:.2f} MB")
            print(f"  Max Memory Reserved:  {torch.cuda.max_memory_reserved(self.device) / 1024 / 1024:.2f} MB")

def create_npz_from_sample_folder(sample_dir, num):
    """
    Builds a single .npz file from a folder of .png samples.
    Only the first ``num`` samples are read so profiling runs can stay small.
    """
    samples = []
    # Only process files that exist
    files = sorted(glob(f"{sample_dir}/*.png"))[:num]
    for fpath in tqdm(files, desc="Building .npz file from samples"):
        sample_pil = Image.open(fpath)
        sample_np = np.asarray(sample_pil).astype(np.uint8)
        samples.append(sample_np)
    if len(samples) > 0:
        samples = np.stack(samples)
        assert samples.shape == (len(samples), samples.shape[1], samples.shape[2], 3)
        npz_path = f"{sample_dir}.npz"
        np.savez(npz_path, arr_0=samples)
        print(f"Saved .npz file to {npz_path} [shape={samples.shape}].")
        return npz_path
    else:
        print("No samples found to create npz.")
        return None

def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag


def quantize_model(model, quant_type):
    """Replace all nn.Linear layers with quantized versions.

    Supported quant_type values:
      - 'nf4': bitsandbytes 4-bit NormalFloat
      - 'fp4': bitsandbytes 4-bit FloatingPoint
      - 'int8': bitsandbytes 8-bit LLM.int8()
      - 'fp8': simulate FP8 weight-only via torch.float8_e4m3fn cast
    """
    import bitsandbytes as bnb
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            in_f, out_f = module.in_features, module.out_features
            has_bias = module.bias is not None

            if quant_type in ('nf4', 'fp4'):
                quant_linear = bnb.nn.Linear4bit(
                    in_f, out_f, bias=has_bias,
                    quant_type=quant_type
                )
                quant_linear.weight = bnb.nn.Params4bit(
                    module.weight.data, requires_grad=False, quant_type=quant_type
                ).cuda()
                if has_bias:
                    quant_linear.bias = module.bias
                setattr(model, name, quant_linear)

            elif quant_type == 'int8':
                quant_linear = bnb.nn.Linear8bitLt(
                    in_f, out_f, bias=has_bias, has_fp16_weights=False
                )
                quant_linear.weight = bnb.nn.Int8Params(
                    module.weight.data, requires_grad=False, has_fp16_weights=False
                ).cuda()
                if has_bias:
                    quant_linear.bias = module.bias
                setattr(model, name, quant_linear)

            elif quant_type == 'fp8':
                # Simulate FP8 weight-only quantization by casting weights
                # to float8_e4m3fn and back, losing precision in the process.
                orig_dtype = module.weight.data.dtype
                w_fp8 = module.weight.data.to(torch.float8_e4m3fn)
                module.weight.data = w_fp8.to(orig_dtype)
                # Module stays as nn.Linear — no structural change needed.
            else:
                raise ValueError(f"Unknown quant_type: {quant_type}")
        else:
            quantize_model(module, quant_type)
    return model


def cleanup():
    """
    End DDP training.
    """
    if dist.is_initialized():
        dist.destroy_process_group()


def _cuda_event(device):
    if torch.cuda.is_available():
        return torch.cuda.Event(enable_timing=True)
    return None


def _elapsed_ms(start_event, end_event):
    if start_event is None or end_event is None:
        return 0.0
    end_event.synchronize()
    return float(start_event.elapsed_time(end_event))


def _append_timing_pair(step_event_pairs, start_event, end_event):
    if start_event is None or end_event is None:
        return
    step_event_pairs.append((start_event, end_event))


def _finalize_timing_pairs(step_event_pairs):
    if not step_event_pairs:
        return []
    step_event_pairs[-1][1].synchronize()
    return [float(start.elapsed_time(end)) for start, end in step_event_pairs]


def _run_model_step(model_fn, args, xt, t, y, m):
    if args.sampler == 'gd':
        out = model_fn(xt, t, y, args.cfg_scale)
    else:
        x_ = xt + args.stepsize * m * args.mu
        out = model_fn(x_, t, y, args.cfg_scale)
    if not torch.is_tensor(out):
        out = out[0]
    return out


def _sampler_input(args, xt, m):
    if args.sampler == 'gd':
        return xt
    return xt + args.stepsize * m * args.mu


def _run_model_forward_stage(model_energy_fn, args, xt, t, y, m):
    x_in = _sampler_input(args, xt, m)
    energy_state = model_energy_fn(x_in, t, y)
    energy_state["sampler_input"] = x_in
    return energy_state


def _run_model_backward_stage(model_backward_fn, energy_state):
    return model_backward_fn(energy_state)


def _trace_dependency_row(
    mode,
    *,
    forward_step,
    forward_gradient_source_step,
    backward_step,
    update_step,
    update_gradient_source_step,
    stream_slot,
):
    def _lag(step_idx, source_idx):
        if step_idx is None or source_idx is None or source_idx < 0:
            return -1
        return step_idx - source_idx

    return {
        "mode": mode,
        "forward_step": -1 if forward_step is None else forward_step,
        "forward_gradient_source_step": -1 if forward_gradient_source_step is None else forward_gradient_source_step,
        "forward_lag_steps": _lag(forward_step, forward_gradient_source_step),
        "backward_step": -1 if backward_step is None else backward_step,
        "update_step": -1 if update_step is None else update_step,
        "update_gradient_source_step": -1 if update_gradient_source_step is None else update_gradient_source_step,
        "update_lag_steps": _lag(update_step, update_gradient_source_step),
        "stream_slot": -1 if stream_slot is None else stream_slot,
    }


def sample_latents(
    xt,
    t,
    y,
    model_fn,
    args,
    model_energy_fn=None,
    model_backward_fn=None,
    *,
    quant_model_fns=None,
    quant_metrics=None,
    compare_quant=False,
    mem_tracker=None,
    total=0,
    benchmark_enabled=False,
    trace_enabled=False,
):
    m = torch.zeros_like(xt)
    step_event_pairs = []
    dependency_trace = []
    loop_start = _cuda_event(xt.device)
    loop_end = _cuda_event(xt.device)

    if loop_start is not None:
        loop_start.record()

    with record_function("Sampling_Loop"):
        if args.cross_step_mode == "stale_update":
            current_sample_grad_source_step = -1
            with record_function("Model_Inference_Step_ColdStart"):
                step_start = _cuda_event(xt.device) if benchmark_enabled else None
                step_end = _cuda_event(xt.device) if benchmark_enabled else None
                if step_start is not None:
                    step_start.record()
                out = _run_model_step(model_fn, args, xt, t, y, m)
                if step_end is not None:
                    step_end.record()

            if benchmark_enabled:
                _append_timing_pair(step_event_pairs, step_start, step_end)

            if compare_quant and total == 0:
                for qt, qfn in quant_model_fns.items():
                    with record_function(f"Quant_Comparison_ColdStart_{qt}"):
                        if args.sampler == 'gd':
                            out_q = qfn(xt, t, y, args.cfg_scale)
                        else:
                            x_ = xt + args.stepsize * m * args.mu
                            out_q = qfn(x_, t, y, args.cfg_scale)
                        if not torch.is_tensor(out_q):
                            out_q = out_q[0]
                        norm_l2 = (torch.norm(out_q - out) / torch.norm(out)).item()
                        quant_metrics[qt].append((0, norm_l2))

            if args.sampler == 'ngd':
                m = out

            xt = xt + out * args.stepsize
            t += args.stepsize
            current_sample_grad_source_step = 0
            if trace_enabled:
                dependency_trace.append(_trace_dependency_row(
                    args.cross_step_mode,
                    forward_step=0,
                    forward_gradient_source_step=-1,
                    backward_step=0,
                    update_step=0,
                    update_gradient_source_step=0,
                    stream_slot=0,
                ))

            for step in range(args.num_sampling_steps - 2):
                out_prev = out
                model_step_idx = step + 1
                step_start = _cuda_event(xt.device) if benchmark_enabled else None
                step_end = _cuda_event(xt.device) if benchmark_enabled else None
                with record_function("Model_Inference_Step"):
                    if step_start is not None:
                        step_start.record()
                    out = _run_model_step(model_fn, args, xt, t, y, m)
                    if step_end is not None:
                        step_end.record()

                if benchmark_enabled:
                    _append_timing_pair(step_event_pairs, step_start, step_end)

                if compare_quant and total == 0:
                    for qt, qfn in quant_model_fns.items():
                        with record_function(f"Quant_Comparison_Step_{qt}"):
                            if args.sampler == 'gd':
                                out_q = qfn(xt, t, y, args.cfg_scale)
                            else:
                                x_ = xt + args.stepsize * m * args.mu
                                out_q = qfn(x_, t, y, args.cfg_scale)
                            if not torch.is_tensor(out_q):
                                out_q = out_q[0]
                            norm_l2 = (torch.norm(out_q - out) / torch.norm(out)).item()
                            quant_metrics[qt].append((step + 1, norm_l2))

                update_out = out if step == 0 else out_prev
                update_source_step = model_step_idx if step == 0 else model_step_idx - 1
                forward_source_step = current_sample_grad_source_step
                if args.sampler == 'ngd':
                    m = update_out
                xt = xt + update_out * args.stepsize
                t += args.stepsize
                current_sample_grad_source_step = update_source_step
                if trace_enabled:
                    dependency_trace.append(_trace_dependency_row(
                        args.cross_step_mode,
                        forward_step=model_step_idx,
                        forward_gradient_source_step=forward_source_step,
                        backward_step=model_step_idx,
                        update_step=model_step_idx,
                        update_gradient_source_step=update_source_step,
                        stream_slot=0,
                    ))

                if total == 0 and step % 50 == 0 and mem_tracker is not None:
                    mem_tracker.track_step(step)
        elif args.cross_step_mode == "multistream_exact":
            compute_stream = torch.cuda.Stream(device=xt.device)
            inputs_ready_event = torch.cuda.Event()
            outputs_ready_event = torch.cuda.Event()
            default_stream = torch.cuda.current_stream()
            current_sample_grad_source_step = -1

            with record_function("Model_Inference_Step_ColdStart"):
                step_start = _cuda_event(xt.device) if benchmark_enabled else None
                step_end = _cuda_event(xt.device) if benchmark_enabled else None
                if step_start is not None:
                    step_start.record()
                out = _run_model_step(model_fn, args, xt, t, y, m)
                if step_end is not None:
                    step_end.record()

            if benchmark_enabled:
                _append_timing_pair(step_event_pairs, step_start, step_end)

            if args.sampler == 'ngd':
                m = out

            next_xt = xt + out * args.stepsize
            next_t = t + args.stepsize
            update_out = out
            next_sample_grad_source_step = 0
            if trace_enabled:
                dependency_trace.append(_trace_dependency_row(
                    args.cross_step_mode,
                    forward_step=0,
                    forward_gradient_source_step=-1,
                    backward_step=0,
                    update_step=0,
                    update_gradient_source_step=0,
                    stream_slot=0,
                ))

            for step in range(args.num_sampling_steps - 2):
                model_step_idx = step + 1
                with record_function("CrossStep_Prepare_Next_Inputs"):
                    xt_for_compute = next_xt
                    t_for_compute = next_t
                    m_for_compute = m
                    forward_source_step = next_sample_grad_source_step
                    inputs_ready_event.record(default_stream)

                step_start = _cuda_event(xt.device) if benchmark_enabled else None
                step_end = _cuda_event(xt.device) if benchmark_enabled else None
                with record_function("Model_Inference_Step_Stream"):
                    with torch.cuda.stream(compute_stream):
                        compute_stream.wait_event(inputs_ready_event)
                        if step_start is not None:
                            step_start.record(compute_stream)
                        next_out_async = _run_model_step(model_fn, args, xt_for_compute, t_for_compute, y, m_for_compute)
                        if step_end is not None:
                            step_end.record(compute_stream)
                        outputs_ready_event.record(compute_stream)

                with record_function("CrossStep_Default_Stream_Work"):
                    xt = next_xt
                    t = next_t
                    if args.sampler == 'ngd':
                        m = update_out

                    if total == 0 and step % 50 == 0 and mem_tracker is not None:
                        mem_tracker.track_step(step)

                with record_function("CrossStep_Wait_For_Output"):
                    default_stream.wait_event(outputs_ready_event)

                with record_function("CrossStep_Consume_Output"):
                    out = next_out_async

                if benchmark_enabled:
                    _append_timing_pair(step_event_pairs, step_start, step_end)

                update_out = out
                next_xt = xt + update_out * args.stepsize
                next_t = t + args.stepsize
                next_sample_grad_source_step = model_step_idx
                if trace_enabled:
                    dependency_trace.append(_trace_dependency_row(
                        args.cross_step_mode,
                        forward_step=model_step_idx,
                        forward_gradient_source_step=forward_source_step,
                        backward_step=model_step_idx,
                        update_step=model_step_idx,
                        update_gradient_source_step=model_step_idx,
                        stream_slot=0,
                    ))

            xt = next_xt
            t = next_t
        elif args.cross_step_mode == "cross_step":
            if args.ebm != "dot":
                raise ValueError("cross-step-mode=cross_step currently requires --ebm dot")
            if args.sampler != "gd":
                raise ValueError("cross-step-mode=cross_step currently requires --sampler gd")
            if model_energy_fn is None or model_backward_fn is None:
                raise ValueError("cross_step requires split forward/backward model functions")

            num_updates = max(args.num_sampling_steps - 1, 0)
            if num_updates == 0:
                pass
            else:
                compute_streams = [
                    torch.cuda.Stream(device=xt.device),
                    torch.cuda.Stream(device=xt.device),
                ]
                default_stream = torch.cuda.current_stream()

                def launch_step_async(x_in, t_in, step_idx, input_grad_source_step):
                    stream = compute_streams[step_idx % len(compute_streams)]
                    done_event = torch.cuda.Event()
                    step_start = _cuda_event(xt.device) if benchmark_enabled else None
                    step_end = _cuda_event(xt.device) if benchmark_enabled else None
                    with torch.cuda.stream(stream):
                        if step_start is not None:
                            step_start.record(stream)
                        with record_function("CrossStep_Fwd"):
                            energy_state = _run_model_forward_stage(model_energy_fn, args, x_in, t_in, y, m)
                        with record_function("CrossStep_Bwd"):
                            grad = _run_model_backward_stage(model_backward_fn, energy_state)
                        if step_end is not None:
                            step_end.record(stream)
                        done_event.record(stream)
                    return {
                        "step_idx": step_idx,
                        "input_grad_source_step": input_grad_source_step,
                        "grad": grad,
                        "done_event": done_event,
                        "step_start": step_start,
                        "step_end": step_end,
                        "stream_slot": step_idx % len(compute_streams),
                    }

                # Warmup step 0: exact.
                step0 = launch_step_async(xt, t, 0, -1)
                with record_function("CrossStep_Wait"):
                    default_stream.wait_event(step0["done_event"])
                grad0 = step0["grad"]
                _append_timing_pair(step_event_pairs, step0["step_start"], step0["step_end"])
                xt = xt + grad0 * args.stepsize
                t = t + args.stepsize
                current_sample_grad_source_step = 0
                if trace_enabled:
                    dependency_trace.append(_trace_dependency_row(
                        args.cross_step_mode,
                        forward_step=0,
                        forward_gradient_source_step=-1,
                        backward_step=0,
                        update_step=0,
                        update_gradient_source_step=0,
                        stream_slot=step0["stream_slot"],
                    ))

                if num_updates == 1:
                    pass
                else:
                    pending_step = launch_step_async(xt, t, 1, current_sample_grad_source_step)
                    lag_grad = grad0
                    lag_grad_step = 0
                    curr_xt = xt
                    curr_t = t

                    for step in range(1, num_updates):
                        with record_function("CrossStep_Update"):
                            used_grad_step = lag_grad_step
                            next_xt = curr_xt + lag_grad * args.stepsize
                            next_t = curr_t + args.stepsize
                            next_sample_grad_source_step = used_grad_step

                        next_pending_step = None
                        if step < num_updates - 1:
                            next_pending_step = launch_step_async(next_xt, next_t, step + 1, next_sample_grad_source_step)

                        with record_function("CrossStep_Wait"):
                            default_stream.wait_event(pending_step["done_event"])

                        _append_timing_pair(step_event_pairs, pending_step["step_start"], pending_step["step_end"])
                        lag_grad = pending_step["grad"]
                        lag_grad_step = pending_step["step_idx"]
                        xt = next_xt
                        t = next_t
                        curr_xt = next_xt
                        curr_t = next_t
                        current_sample_grad_source_step = next_sample_grad_source_step
                        if trace_enabled:
                            dependency_trace.append(_trace_dependency_row(
                                args.cross_step_mode,
                                forward_step=pending_step["step_idx"],
                                forward_gradient_source_step=pending_step["input_grad_source_step"],
                                backward_step=pending_step["step_idx"],
                                update_step=step,
                                update_gradient_source_step=used_grad_step,
                                stream_slot=pending_step["stream_slot"],
                            ))

                        if total == 0 and step % 50 == 0 and mem_tracker is not None:
                            mem_tracker.track_step(step)

                        pending_step = next_pending_step
        else:
            current_sample_grad_source_step = -1
            for step in range(args.num_sampling_steps - 1):
                step_start = _cuda_event(xt.device) if benchmark_enabled else None
                step_end = _cuda_event(xt.device) if benchmark_enabled else None
                with record_function("Model_Inference_Step"):
                    if step_start is not None:
                        step_start.record()
                    out = _run_model_step(model_fn, args, xt, t, y, m)
                    if step_end is not None:
                        step_end.record()

                if benchmark_enabled:
                    _append_timing_pair(step_event_pairs, step_start, step_end)

                if compare_quant and total == 0:
                    for qt, qfn in quant_model_fns.items():
                        with record_function(f"Quant_Comparison_Step_{qt}"):
                            if args.sampler == 'gd':
                                out_q = qfn(xt, t, y, args.cfg_scale)
                            else:
                                x_ = xt + args.stepsize * m * args.mu
                                out_q = qfn(x_, t, y, args.cfg_scale)
                            if not torch.is_tensor(out_q):
                                out_q = out_q[0]
                            norm_l2 = (torch.norm(out_q - out) / torch.norm(out)).item()
                            quant_metrics[qt].append((step, norm_l2))

                if args.sampler == 'ngd':
                    m = out
                xt = xt + out * args.stepsize
                t += args.stepsize
                update_source_step = step
                if trace_enabled:
                    dependency_trace.append(_trace_dependency_row(
                        args.cross_step_mode,
                        forward_step=step,
                        forward_gradient_source_step=current_sample_grad_source_step,
                        backward_step=step,
                        update_step=step,
                        update_gradient_source_step=update_source_step,
                        stream_slot=0,
                    ))
                current_sample_grad_source_step = update_source_step

                if total == 0 and step % 50 == 0 and mem_tracker is not None:
                    mem_tracker.track_step(step)

    if loop_end is not None:
        loop_end.record()

    return xt, {
        "step_timings_ms": _finalize_timing_pairs(step_event_pairs),
        "sampling_loop_ms": _elapsed_ms(loop_start, loop_end),
        "dependency_trace": dependency_trace,
    }


def main(args):
    """
    Trains a new EqM model.
    """
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    n_gpus = torch.cuda.device_count()
    # disable flash for energy training
    if args.ebm != 'none':
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    
    # Setup DDP:
    dist.init_process_group("nccl")
    assert args.global_batch_size % dist.get_world_size() == 0, f"Batch size must be divisible by world size."
    rank = dist.get_rank()
    device = int(os.environ["LOCAL_RANK"])
    print(f"Found {n_gpus} GPUs, trying to use device index {device}")
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")
    local_batch_size = int(args.global_batch_size // dist.get_world_size())
    
    # Create model:
    assert args.image_size % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
    latent_size = args.image_size // 8
    model = EqM_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes,
        uncond=args.uncond,
        ebm=args.ebm
    ).to(device)

    # Note that parameter initialization is done within the EqM constructor
    ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training

    if args.ckpt is not None:
        ckpt_path = args.ckpt
        # Handle cases where find_model might fail if path is direct
        try:
            state_dict = find_model(ckpt_path)
        except:
            state_dict = torch.load(ckpt_path, map_location='cpu')
            
        if 'model' in state_dict.keys():
            model.load_state_dict(state_dict["model"])
            ema.load_state_dict(state_dict["ema"])
        else:
            model.load_state_dict(state_dict)
            ema.load_state_dict(state_dict)

        ema = ema.to(device)
        model = model.to(device)
    requires_grad(ema, False)

    # Quantization comparison setup
    quant_models = {}  # quant_type -> quantized ema model
    if args.compare_quant:
        for qt in args.compare_quant:
            ema_q = deepcopy(ema)
            ema_q = quantize_model(ema_q, qt)
            ema_q.eval()
            requires_grad(ema_q, False)
            quant_models[qt] = ema_q
            print(f"[compare-quant] Created {qt} quantized model for comparison")

    model = DDP(model, device_ids=[device])
    
    # Load VAE (ensure we don't need auth token issues, assuming pre-downloaded or public)
    try:
        vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)
    except Exception as e:
        print(f"Warning: Could not load VAE from HuggingFace ({e}). Make sure you have access or cache.")
        return

    print(f"EqM Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Memory snapshot after VAE load
    if args.memory_profile and rank == 0:
        torch.cuda.synchronize()
        # Will be captured by tracker initialized later, so we print directly
        gpu_mem = get_gpu_memory_info(device)
        print(f"[Memory @ After VAE Load] GPU Allocated: {gpu_mem['allocated_mb']:.2f} MB, Reserved: {gpu_mem['reserved_mb']:.2f} MB")

    # ==========================================
    # [Added] Initialize Memory Tracker
    # ==========================================
    mem_tracker = MemoryTracker(device, enabled=(args.memory_profile and rank == 0))
    mem_tracker.reset_peak_stats()
    mem_tracker.snapshot("After Model Load")

    # Prepare models for training:
    model.train()  # important! This enables embedding dropout for classifier-free guidance
    # if args.ebm == 'none':
    ema.eval()  # EMA model should always be in eval mode

    # Variables for monitoring/logging purposes:
    # train_steps = 0 # Unused in sampling
    # log_steps = 0   # Unused in sampling
    # running_loss = 0 # Unused in sampling
    # start_time = time() # Unused in sampling

    # Labels to condition the model with (feel free to change):
    ys = torch.randint(1000, size=(local_batch_size,), device=device)
    use_cfg = args.cfg_scale > 1.0
    # Create sampling noise:
    n = ys.size(0)
    zs = torch.randn(n, 4, latent_size, latent_size, device=device)

    # Setup classifier-free guidance:
    if use_cfg:
        zs = torch.cat([zs, zs], 0)
        y_null = torch.tensor([1000] * n, device=device)
        ys = torch.cat([ys, y_null], 0)
        sample_model_kwargs = dict(y=ys, cfg_scale=args.cfg_scale)
        model_fn = lambda x, t, y, cfg_scale: ema.forward_with_cfg(x, t, y, cfg_scale)
        model_energy_fn = lambda x, t, y: ema.forward_with_cfg_energy(x, t, y, args.cfg_scale)
        model_backward_fn = lambda energy_state: ema.backward_input_grad(energy_state, cfg_scale=args.cfg_scale)
    else:
        sample_model_kwargs = dict(y=ys)
        model_fn = lambda x, t, y, cfg_scale: ema.forward(x, t, y)
        model_energy_fn = ema.forward_energy
        model_backward_fn = ema.backward_input_grad

    quant_model_fns = {}  # quant_type -> model_fn
    quant_metrics = {}    # quant_type -> list of (step, normalized_l2)
    if args.compare_quant:
        for qt, ema_q in quant_models.items():
            if use_cfg:
                quant_model_fns[qt] = lambda x, t, y, cfg_scale, ema_q=ema_q: ema_q.forward_with_cfg(x, t, y, cfg_scale)
            else:
                quant_model_fns[qt] = lambda x, t, y, cfg_scale, ema_q=ema_q: ema_q.forward(x, t, y)
            quant_metrics[qt] = []

    if rank == 0:
        os.makedirs(args.folder, exist_ok=True)

    benchmark_rows = []
    drift_rows = []
    dependency_trace_rows = []
        
    # To make things evenly-divisible, we'll sample a bit more than we need and then discard the extra samples:
    total_samples = int(math.ceil(args.num_fid_samples / args.global_batch_size) * args.global_batch_size)
    if rank == 0:
        print(f"Total number of images that will be sampled: {total_samples}")
    assert total_samples % dist.get_world_size() == 0, "total_samples must be divisible by world_size"
    
    # Main Sampling Loop
    iterations = int(total_samples // args.global_batch_size)
    pbar = range(iterations)
    pbar = tqdm(pbar) if rank == 0 else pbar
    total = 0
    
    # ==========================================
    # [Added] Configure Profiler
    # ==========================================
    # Only profile on rank 0 to keep output clean.
    # We use 'with_flops=True' to calculate algorithmic intensity components.
    profiler_ctx = nullcontext()
    if args.profile and rank == 0:
        print(">>> Profiling enabled. This will record FLOPS and CUDA time.")
        profiler_ctx = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True,
            with_flops=True,
            with_stack=True,
            # schedule=torch.profiler.schedule(wait=0, warmup=0, active=1), # Optional: only profile 1st iter
            on_trace_ready=torch.profiler.tensorboard_trace_handler('./log/profiler')
        )

    with profiler_ctx as prof:
        for iteration_idx in pbar:
            sampling_grad_ctx = torch.enable_grad() if args.ebm != 'none' else torch.no_grad()
            with sampling_grad_ctx:
                z = torch.randn(n, 4, latent_size, latent_size, device=device)
                y = torch.randint(0, args.num_classes, (n,), device=device)
                t = torch.ones((n,), device=device)
                
                if use_cfg:
                    z = torch.cat([z, z], 0)
                    y_null = torch.tensor([1000] * n, device=device)
                    y = torch.cat([y, y_null], 0)
                    t = torch.cat([t, t], 0)
                
                xt = z
                t_input = t.clone()
                y_input = y.clone()

                # Memory snapshot before sampling loop (first iteration only)
                if total == 0:
                    mem_tracker.snapshot("Before Sampling Loop")

                xt, timing_info = sample_latents(
                    xt,
                    t_input.clone(),
                    y_input.clone(),
                    model_fn,
                    args,
                    model_energy_fn=model_energy_fn,
                    model_backward_fn=model_backward_fn,
                    quant_model_fns=quant_model_fns,
                    quant_metrics=quant_metrics,
                    compare_quant=bool(args.compare_quant),
                    mem_tracker=mem_tracker,
                    total=total,
                    benchmark_enabled=args.benchmark,
                    trace_enabled=(args.benchmark or args.save_cross_step_trace),
                )
                if rank == 0 and timing_info["dependency_trace"]:
                    for row in timing_info["dependency_trace"]:
                        dependency_trace_rows.append({
                            "iteration": iteration_idx,
                            **row,
                        })

                if args.compare_baseline and args.cross_step_mode != "none":
                    seq_args = argparse.Namespace(**vars(args))
                    seq_args.cross_step_mode = "none"
                    seq_args.cross_step = False
                    xt_ref, _ = sample_latents(
                        z.clone(),
                        t_input.clone(),
                        y_input.clone(),
                        model_fn,
                        seq_args,
                        model_energy_fn=model_energy_fn,
                        model_backward_fn=model_backward_fn,
                        compare_quant=False,
                        mem_tracker=None,
                        total=total,
                        benchmark_enabled=False,
                    )
                    xt_compare = xt
                    if use_cfg:
                        xt_compare, _ = xt_compare.chunk(2, dim=0)
                        xt_ref, _ = xt_ref.chunk(2, dim=0)
                    diff = xt_compare - xt_ref
                    denom = torch.norm(xt_ref).item()
                    rel_l2 = torch.norm(diff).item() / denom if denom > 0 else 0.0
                    drift_rows.append({
                        "iteration": len(drift_rows),
                        "rel_l2": rel_l2,
                        "max_abs": torch.max(torch.abs(diff)).item(),
                        "mean_abs": torch.mean(torch.abs(diff)).item(),
                    })

                if use_cfg:
                    xt, _ = xt.chunk(2, dim=0)

                if args.benchmark:
                    step_timings_ms = timing_info["step_timings_ms"]
                    warmup_ms = step_timings_ms[0] if step_timings_ms else 0.0
                    steady_state = step_timings_ms[1:] if len(step_timings_ms) > 1 else []
                    benchmark_rows.append({
                        "iteration": len(benchmark_rows),
                        "cross_step_mode": args.cross_step_mode,
                        "sampling_loop_ms": timing_info["sampling_loop_ms"],
                        "step_count": len(step_timings_ms),
                        "warmup_step_ms": warmup_ms,
                        "mean_step_ms": statistics.mean(step_timings_ms) if step_timings_ms else 0.0,
                        "median_step_ms": statistics.median(step_timings_ms) if step_timings_ms else 0.0,
                        "steady_state_mean_ms": statistics.mean(steady_state) if steady_state else warmup_ms,
                        "steady_state_median_ms": statistics.median(steady_state) if steady_state else warmup_ms,
                    })
                
                # Memory snapshot after sampling loop (first iteration only)
                if total == 0:
                    mem_tracker.snapshot("After Sampling Loop")

            # Decode VAE
            with torch.no_grad():
                with record_function("VAE_Decode"):
                    samples = vae.decode(xt / 0.18215).sample
                    samples = torch.clamp(127.5 * samples + 128.0, 0, 255).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()

            # Memory snapshot after VAE decode (first iteration only)
            if total == 0:
                mem_tracker.snapshot("After VAE Decode")

            if not args.skip_save:
                for i, sample in enumerate(samples):
                    index = i * dist.get_world_size() + rank + total
                    Image.fromarray(sample).save(f"{args.folder}/{index:06d}.png")
            
            total += args.global_batch_size
            dist.barrier()
            
            # If profiling, we can step the schedule if used, or just break after one iter to save time
            if args.profile and rank == 0:
                # break # Uncomment if you only want to profile the first batch
                pass

    # ==========================================
    # [Added] Print Profiling Statistics
    # ==========================================
    if args.profile and rank == 0:
        print("\n" + "="*60)
        print(" PROFILING RESULTS ")
        print("="*60)
        
        # 1. Print Top CUDA Kernels by Time
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))
        
        # 2. Calculate Total FLOPS
        events = prof.key_averages()
        total_flops = sum([e.flops for e in events])
        
        # 3. Intensity Calculation (Approximate)
        # Note: Profiler gives FLOPs accurately. Memory Traffic is harder.
        # We use Total CUDA Time to estimate "effective" intensity or just print FLOPS.
        print(f"\nTotal Floating Point Operations (FLOPS): {total_flops:.4e}")
        
        if total_flops == 0:
            print("WARNING: Total FLOPS is 0. Make sure you have a GPU available and PyTorch is built with CUDA support.")
        else:
            print(f"This represents the computational load for generating {args.global_batch_size} images over {args.num_sampling_steps} steps.")
            print("To get precise Algorithmic Intensity (FLOPS / Bytes), divide this FLOP count by the total DRAM bytes read/written")
            print("measured via 'ncu' (Nsight Compute) or estimated theoretically (Model Size * Steps + Activation IO).")

    # ==========================================
    # [Added] Print Memory Profiling Summary
    # ==========================================
    mem_tracker.snapshot("End of Sampling")
    mem_tracker.print_summary()

    # Quantization comparison results
    if args.compare_quant and rank == 0 and quant_metrics:
        # Build step list from first quant type (all share same steps)
        first_qt = args.compare_quant[0]
        steps = [m[0] for m in quant_metrics[first_qt]]

        # Save CSV with one column per quant type
        csv_path = f"{args.folder}/quant_comparison.csv"
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            header = ['step'] + [f'normalized_l2_{qt}' for qt in args.compare_quant]
            writer.writerow(header)
            for i, s in enumerate(steps):
                row = [s] + [f"{quant_metrics[qt][i][1]:.6f}" for qt in args.compare_quant]
                writer.writerow(row)
        print(f"[compare-quant] Saved per-step metrics to {csv_path}")

        # Generate plot with one line per quant type
        plt.figure(figsize=(10, 5))
        for qt in args.compare_quant:
            nl2_vals = [m[1] for m in quant_metrics[qt]]
            plt.plot(steps, nl2_vals, linewidth=0.8, label=qt.upper())
        plt.xlabel('Step')
        plt.ylabel('Normalized L2 Shift')
        plt.title('Quantization vs Full Precision')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plot_path = f"{args.folder}/quant_comparison.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"[compare-quant] Saved plot to {plot_path}")

        # Print summary stats per quant type
        print(f"\n[compare-quant] Summary Statistics:")
        for qt in args.compare_quant:
            nl2_vals = [m[1] for m in quant_metrics[qt]]
            nl2_tensor = torch.tensor(nl2_vals)
            print(f"  {qt.upper():>5s} — Min: {nl2_tensor.min().item():.6f}  "
                  f"Max: {nl2_tensor.max().item():.6f}  "
                  f"Mean: {nl2_tensor.mean().item():.6f}  "
                  f"Std: {nl2_tensor.std().item():.6f}")

    if rank == 0 and args.benchmark and benchmark_rows:
        benchmark_csv = f"{args.folder}/benchmark_timings.csv"
        with open(benchmark_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(benchmark_rows[0].keys()))
            writer.writeheader()
            writer.writerows(benchmark_rows)
        loop_times = [row["sampling_loop_ms"] for row in benchmark_rows]
        print("\n[benchmark] Sampling Loop Summary")
        print(f"  Iterations: {len(benchmark_rows)}")
        print(f"  Mean loop ms: {statistics.mean(loop_times):.3f}")
        print(f"  Median loop ms: {statistics.median(loop_times):.3f}")
        print(f"  Min/Max loop ms: {min(loop_times):.3f} / {max(loop_times):.3f}")
        print(f"  Saved timing CSV to {benchmark_csv}")

    if rank == 0 and drift_rows:
        drift_csv = f"{args.folder}/cross_step_drift.csv"
        with open(drift_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(drift_rows[0].keys()))
            writer.writeheader()
            writer.writerows(drift_rows)
        rel_l2_vals = [row["rel_l2"] for row in drift_rows]
        print("\n[benchmark] Cross-Step Drift Summary")
        print(f"  Mean rel L2: {statistics.mean(rel_l2_vals):.6f}")
        print(f"  Median rel L2: {statistics.median(rel_l2_vals):.6f}")
        print(f"  Saved drift CSV to {drift_csv}")

    if rank == 0 and dependency_trace_rows:
        trace_csv = f"{args.folder}/cross_step_trace.csv"
        with open(trace_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dependency_trace_rows[0].keys()))
            writer.writeheader()
            writer.writerows(dependency_trace_rows)
        forward_lag_vals = [int(row["forward_lag_steps"]) for row in dependency_trace_rows if int(row["forward_lag_steps"]) >= 0]
        update_lag_vals = [int(row["update_lag_steps"]) for row in dependency_trace_rows if int(row["update_lag_steps"]) >= 0]
        print("\n[benchmark] Cross-Step Dependency Trace")
        print(f"  Rows: {len(dependency_trace_rows)}")
        if forward_lag_vals:
            print(f"  Forward lag min/max: {min(forward_lag_vals)} / {max(forward_lag_vals)}")
        if update_lag_vals:
            print(f"  Update lag min/max: {min(update_lag_vals)} / {max(update_lag_vals)}")
        print(f"  Saved dependency trace CSV to {trace_csv}")

    if rank == 0 and not args.skip_npz:
        print(f"Creating .npz file with {args.num_fid_samples} samples")
        create_npz_from_sample_folder(args.folder, args.num_fid_samples)
        print("Done!")
    cleanup()


if __name__ == "__main__":
    # Default args here will sample EqM-XL/2 with the hyperparameters we used in our paper (except training iters).
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=list(EqM_models.keys()), default="EqM-XL/2")
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--global-batch-size", type=int, default=16)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")  # Choice doesn't affect training
    parser.add_argument("--cfg-scale", type=float, default=4.0)
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Optional path to a custom EqM checkpoint")
    parser.add_argument("--stepsize", type=float, default=0.0017,
                        help="step size eta")
    parser.add_argument("--num-sampling-steps", type=int, default=250)
    parser.add_argument("--folder", type=str, default='samples')
    parser.add_argument("--sampler", type=str, default='gd', choices=['gd', 'ngd'])
    parser.add_argument("--mu", type=float, default=0.3,
                        help="NAG-GD hyperparameter mu")
    parser.add_argument("--num-fid-samples", type=int, default=16)
    parser.add_argument("--uncond", type=bool, default=True,
                        help="disable/enable noise conditioning")
    parser.add_argument("--ebm", type=str, choices=["none", "l2", "dot", "mean"], default="none",
                        help="energy formulation")

    # [Added] Profiling Argument
    parser.add_argument("--profile", action='store_true', help="Enable PyTorch Profiler for FLOPs calculation")

    # [Added] Cross-step execution modes
    parser.add_argument("--cross-step", action='store_true',
                        help="Alias for the paper-style pipeline mode: --cross-step-mode cross_step")
    parser.add_argument("--cross-step-mode", type=str, default="none",
                        choices=[
                            "none",
                            "stale_update",
                            "multistream_exact",
                            "cross_step",
                            "approx",
                            "stream",
                            "stream_exact",
                            "stream_approx",
                        ],
                        help="Cross-step mode: none=sequential baseline, stale_update=old lagged-update baseline, multistream_exact=exact multistream prototype, cross_step=paper-style approximate F/B pipeline")

    # [Added] Memory Profiling Argument
    parser.add_argument("--memory-profile", action='store_true',
                        help="Enable memory profiling for CPU and GPU")

    # [Added] Quantization Comparison
    parser.add_argument("--compare-quant", nargs='+',
                        choices=['nf4', 'fp4', 'int8', 'fp8'], default=None,
                        help="Quantization types to compare against full precision (e.g. --compare-quant nf4 fp4 int8 fp8)")
    parser.add_argument("--benchmark", action='store_true',
                        help="Record CUDA-event timing for the sampling loop and save benchmark CSVs")
    parser.add_argument("--save-cross-step-trace", action='store_true',
                        help="Save a per-step dependency trace showing which earlier gradient each update consumed")
    parser.add_argument("--compare-baseline", action='store_true',
                        help="When used with --cross-step, also run a sequential reference on the same inputs and save drift metrics")
    parser.add_argument("--skip-save", action='store_true',
                        help="Skip writing PNG samples to disk; useful for timing-only benchmark runs")
    parser.add_argument("--skip-npz", action='store_true',
                        help="Skip building the output .npz archive; useful for timing-only benchmark runs")

    parse_transport_args(parser)
    args = parser.parse_args()
    if args.cross_step and args.cross_step_mode == "none":
        args.cross_step_mode = "cross_step"
    legacy_mode_aliases = {
        "approx": "stale_update",
        "stream": "multistream_exact",
        "stream_exact": "multistream_exact",
        "stream_approx": "cross_step",
    }
    args.cross_step_mode = legacy_mode_aliases.get(args.cross_step_mode, args.cross_step_mode)
    main(args)
