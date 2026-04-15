#!/usr/bin/env python3

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


ANNOTATION_NAMES = {
    "CrossStep_Fwd",
    "CrossStep_Bwd",
    "EBM/NN",
    "EBM/Gradient Calculation",
    "Model_Inference_Step",
    "Sampling_Loop",
    "CrossStep_Wait",
    "VAE_Decode",
}

SYNC_NAMES = {
    "cudaStreamWaitEvent",
    "cudaEventSynchronize",
    "cudaStreamSynchronize",
    "CrossStep_Wait",
}


def merge_intervals(intervals):
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged


def total_interval_us(intervals):
    return sum(end - start for start, end in intervals)


def overlap_us(a_intervals, b_intervals):
    i = j = 0
    overlap = 0.0
    while i < len(a_intervals) and j < len(b_intervals):
        a0, a1 = a_intervals[i]
        b0, b1 = b_intervals[j]
        overlap += max(0.0, min(a1, b1) - max(a0, b0))
        if a1 < b1:
            i += 1
        else:
            j += 1
    return overlap


def load_trace(path):
    with Path(path).open() as f:
        return json.load(f)


def analyze_trace(path):
    data = load_trace(path)
    events = data.get("traceEvents", [])

    annotations = Counter()
    annotation_durs = defaultdict(float)
    kernel_counts = Counter()
    kernel_durs = defaultdict(float)
    stream_intervals = defaultdict(list)
    stream_kernel_names = Counter()
    sync_counts = Counter()
    sync_durs = defaultdict(float)
    kernel_name_durs = defaultdict(float)
    kernel_name_counts = Counter()

    for e in events:
        if e.get("ph") != "X":
            continue
        name = e.get("name", "")
        dur = float(e.get("dur", 0.0))
        args = e.get("args", {})
        stream = args.get("stream")
        cat = e.get("cat", "")

        if name in ANNOTATION_NAMES:
            annotations[name] += 1
            annotation_durs[name] += dur

        if name in SYNC_NAMES:
            sync_counts[name] += 1
            sync_durs[name] += dur

        if stream is not None:
            kernel_counts[stream] += 1
            kernel_durs[stream] += dur
            stream_kernel_names[(stream, name)] += 1
            if cat == "kernel":
                start = float(e["ts"])
                stream_intervals[stream].append((start, start + dur))
                kernel_name_counts[name] += 1
                kernel_name_durs[name] += dur

    merged_stream_intervals = {
        stream: merge_intervals(intervals)
        for stream, intervals in stream_intervals.items()
    }
    stream_busy = {
        stream: total_interval_us(intervals)
        for stream, intervals in merged_stream_intervals.items()
    }
    top_streams = sorted(stream_busy.items(), key=lambda kv: kv[1], reverse=True)

    overlap = None
    if len(top_streams) >= 2:
        s0, _ = top_streams[0]
        s1, _ = top_streams[1]
        overlap_val = overlap_us(merged_stream_intervals[s0], merged_stream_intervals[s1])
        union_val = total_interval_us(merge_intervals(merged_stream_intervals[s0] + merged_stream_intervals[s1]))
        overlap = {
            "stream_a": s0,
            "stream_b": s1,
            "busy_a_us": stream_busy[s0],
            "busy_b_us": stream_busy[s1],
            "overlap_us": overlap_val,
            "union_us": union_val,
            "overlap_fraction": (overlap_val / union_val) if union_val else 0.0,
        }

    cross_fwd = annotation_durs.get("CrossStep_Fwd", 0.0)
    cross_bwd = annotation_durs.get("CrossStep_Bwd", 0.0)
    stage_bound = None
    if cross_fwd > 0 and cross_bwd > 0:
        stage_bound = (cross_fwd + cross_bwd) / max(cross_fwd, cross_bwd)

    return {
        "path": str(path),
        "annotations": annotations,
        "annotation_durs_us": dict(annotation_durs),
        "sync_counts": sync_counts,
        "sync_durs_us": dict(sync_durs),
        "stream_busy_us": stream_busy,
        "top_streams": top_streams,
        "overlap": overlap,
        "kernel_top_by_dur_us": sorted(kernel_name_durs.items(), key=lambda kv: kv[1], reverse=True)[:15],
        "kernel_top_by_count": kernel_name_counts.most_common(15),
        "stage_upper_bound": stage_bound,
    }


def print_report(label, report):
    print(f"\n## {label}")
    print(report["path"])

    print("\nAnnotations:")
    for name in sorted(report["annotations"]):
        count = report["annotations"][name]
        dur_ms = report["annotation_durs_us"].get(name, 0.0) / 1000.0
        print(f"  {name}: count={count} total_ms={dur_ms:.3f}")

    if report["stage_upper_bound"] is not None:
        print(f"\nStage-Imbalance Bound:")
        print(f"  (F+B)/max(F,B) upper bound ~= {report['stage_upper_bound']:.3f}x")

    print("\nSynchronization:")
    for name in sorted(report["sync_counts"]):
        count = report["sync_counts"][name]
        dur_ms = report["sync_durs_us"].get(name, 0.0) / 1000.0
        print(f"  {name}: count={count} total_ms={dur_ms:.3f}")

    print("\nTop Streams By Busy Time:")
    for stream, busy_us in report["top_streams"][:5]:
        print(f"  stream {stream}: busy_ms={busy_us/1000.0:.3f}")

    if report["overlap"] is not None:
        ov = report["overlap"]
        print("\nTop-2 Stream Overlap:")
        print(f"  streams=({ov['stream_a']}, {ov['stream_b']})")
        print(f"  busy_ms=({ov['busy_a_us']/1000.0:.3f}, {ov['busy_b_us']/1000.0:.3f})")
        print(f"  overlap_ms={ov['overlap_us']/1000.0:.6f}")
        print(f"  union_ms={ov['union_us']/1000.0:.3f}")
        print(f"  overlap_fraction={ov['overlap_fraction']:.8f}")

    print("\nTop Kernels By Total Duration:")
    for name, dur_us in report["kernel_top_by_dur_us"][:10]:
        print(f"  {name}: total_ms={dur_us/1000.0:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", nargs="+", help="Trace JSON files")
    parser.add_argument("--labels", nargs="*", default=None, help="Optional labels aligned with traces")
    args = parser.parse_args()

    labels = args.labels or [Path(t).stem for t in args.traces]
    if len(labels) != len(args.traces):
        raise ValueError("labels length must match traces length")

    for label, trace in zip(labels, args.traces):
        print_report(label, analyze_trace(trace))


if __name__ == "__main__":
    main()
