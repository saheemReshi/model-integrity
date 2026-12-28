"""Measure local benign deployment drift against the pinned BF16 model."""

import argparse
import gc
import hashlib
import json
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from inference import (
    continuation_log_probs, describe_reference, encode_chat, format_chat,
    generate_greedy, load_reference, next_token_log_probs, verify_environment,
)

ROOT = Path(__file__).resolve().parent
VARIANTS = {"B0": "B0", "B0_reload": "B0", "B1": "B1", "B2": "B2", "B3": "B3"}
LABELS = {
    "B0": "BF16 reference", "B0_reload": "BF16 reload",
    "B1": "FP16", "B2": "INT8", "B3": "NF4",
}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def load_prompts(smoke):
    categories = json.loads((ROOT / "stage2_prompts.json").read_text())
    if len(categories) != 6 or any(len(prompts) != 10 for prompts in categories.values()):
        raise ValueError("Expected six categories of ten development prompts.")
    prompts = [
        {
            "prompt_id": f"{category.replace(' ', '_')}_{index + 1:02d}",
            "category": category,
            "prompt": questions[index] + " Answer briefly.",
        }
        for index in range(10)
        for category, questions in categories.items()
    ]
    if len({row["prompt"] for row in prompts}) != 60:
        raise ValueError("Development prompts must be unique.")
    return prompts[:10] if smoke else prompts


def timed(operation):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = operation()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def normalized(log_probs):
    if log_probs.dtype != np.float32 or not np.isfinite(log_probs).all():
        raise ValueError("Expected finite FP32 log probabilities.")
    sums = np.exp(log_probs.astype(np.float64)).sum(axis=-1)
    if not np.allclose(sums, 1.0, atol=1e-5, rtol=1e-5):
        raise ValueError(f"Unnormalized distribution: {sums}")
    return log_probs


def kl_divergence(reference, variant):
    """D_KL(reference || variant), in nats, from full-vocabulary log probabilities."""
    if reference.shape != variant.shape:
        raise ValueError("KL requires matching distributions.")
    # Normalize in float64 before subtraction to avoid residual FP32 mass error.
    p = reference.astype(np.float64)
    q = variant.astype(np.float64)
    p -= np.logaddexp.reduce(p, axis=-1, keepdims=True)
    q -= np.logaddexp.reduce(q, axis=-1, keepdims=True)
    divergence = np.sum(np.exp(p) * (p - q), axis=-1)
    if np.any(divergence < -1e-12) or not np.isfinite(divergence).all():
        raise ValueError(f"Invalid KL divergence: {divergence}")
    return np.maximum(divergence, 0.0)


def top_five(log_probs):
    """Break exact ties by ascending token ID."""
    threshold = np.partition(log_probs, -5)[-5]
    candidates = np.flatnonzero(log_probs >= threshold)
    order = np.lexsort((candidates, -log_probs[candidates]))
    return candidates[order[:5]]


def cache_path(root, variant, prompt_id):
    return root / "cache" / variant / (prompt_id + ".npz")


def save_record(path, metadata, next_logs, fixed_logs):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        np.savez(file, metadata=json.dumps(metadata, ensure_ascii=False, allow_nan=False),
                 next_log_probs=next_logs, continuation_log_probs=fixed_logs)
    temporary.replace(path)


def read_record(path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(data["metadata"].item())
        next_logs = data["next_log_probs"]
        fixed_logs = data["continuation_log_probs"]
    if next_logs.ndim != 1 or fixed_logs.shape != (len(metadata["fixed_continuation_ids"]), len(next_logs)):
        raise ValueError(f"Invalid cached array shape: {path}")
    return metadata, normalized(next_logs), normalized(fixed_logs)


def validate_record(record, prompt, variant, revision, expected_reference=None):
    if (record["prompt_id"], record["category"], record["prompt"], record["variant"], record["revision"]) != (
        prompt["prompt_id"], prompt["category"], prompt["prompt"], variant, revision
    ):
        raise ValueError(f"Cached metadata does not match {variant}/{prompt['prompt_id']}.")
    if expected_reference is not None:
        for key in ("prompt_token_ids", "formatted_prompt", "fixed_continuation_ids"):
            if record[key] != expected_reference[key]:
                raise ValueError(f"Token alignment mismatch in {variant}/{prompt['prompt_id']}.")


def collect_variant(root, variant, prompts, manifest):
    directory = root / "cache" / variant
    directory.mkdir(parents=True, exist_ok=True)
    variant_file = directory / "variant.json"
    revision = manifest["model_revision"]
    missing = []
    for prompt in prompts:
        path = cache_path(root, variant, prompt["prompt_id"])
        if not path.exists():
            missing.append(prompt)
            continue
        record, _, _ = read_record(path)
        reference_record = None
        if variant != "B0":
            reference_record, _, _ = read_record(cache_path(root, "B0", prompt["prompt_id"]))
        validate_record(record, prompt, variant, revision, reference_record)

    if not missing and variant_file.exists():
        print(f"{variant}: using {len(prompts)} cached prompts", flush=True)
        return
    print(f"{variant}: loading {LABELS[variant]} ({len(missing)}/{len(prompts)} prompts pending)", flush=True)
    torch.cuda.reset_peak_memory_stats()
    reference = None
    try:
        reference, load_time = timed(lambda: load_reference("cuda", variant=VARIANTS[variant]))
        if reference.revision != revision:
            raise RuntimeError("Loaded a different model revision.")
        for prompt in missing:
            messages = [{"role": "user", "content": prompt["prompt"]}]
            formatted = format_chat(reference, messages)
            ids = encode_chat(reference, messages)
            if variant != "B0":
                baseline, _, _ = read_record(cache_path(root, "B0", prompt["prompt_id"]))
                if ids != baseline["prompt_token_ids"] or formatted != baseline["formatted_prompt"]:
                    raise RuntimeError("Prompt tokens differ from B0.")
                ids = baseline["prompt_token_ids"]
            logs, next_time = timed(lambda: next_token_log_probs(reference, ids))
            response, generation_time = timed(lambda: generate_greedy(reference, ids, manifest["max_new_tokens"]))
            fixed_ids = (response.token_ids[:manifest["fixed_max_tokens"]] if variant == "B0"
                         else baseline["fixed_continuation_ids"])
            if not fixed_ids:
                raise RuntimeError("No tokens available for fixed continuation.")
            fixed, fixed_time = timed(lambda: continuation_log_probs(reference, ids, fixed_ids))
            record = {
                **prompt, "variant": variant, "revision": revision,
                "formatted_prompt": formatted, "prompt_token_ids": ids,
                "response": asdict(response), "fixed_continuation_ids": fixed_ids,
                "fixed_continuation_text": reference.tokenizer.decode(fixed_ids, skip_special_tokens=False),
                "latency_seconds": {
                    "next_token": next_time, "greedy": generation_time, "fixed": fixed_time,
                    "total": next_time + generation_time + fixed_time,
                },
                "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
            next_array = normalized(logs.numpy())
            fixed_array = normalized(fixed.numpy())
            expected_size = reference.model.config.vocab_size
            if next_array.shape != (expected_size,) or fixed_array.shape != (len(fixed_ids), expected_size):
                raise RuntimeError("Unexpected full-vocabulary output shape.")
            save_record(cache_path(root, variant, prompt["prompt_id"]), record, next_array, fixed_array)
            print(f"  {prompt['prompt_id']}: {record['latency_seconds']['total']:.2f}s", flush=True)

        info = describe_reference(reference)
        info.update(
            experiment_variant=variant, label=LABELS[variant], model_loading_seconds=load_time,
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        # Check prior prompt records so peak stats cover resumed segments as well.
        for prompt in prompts:
            record, _, _ = read_record(cache_path(root, variant, prompt["prompt_id"]))
            for key in ("peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes"):
                info[key] = max(info[key], record[key])
        write_json(variant_file, info)
    finally:
        del reference
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def evaluate(root, prompts, manifest):
    metrics = []
    for prompt in prompts:
        baseline, p, p_fixed = read_record(cache_path(root, "B0", prompt["prompt_id"]))
        validate_record(baseline, prompt, "B0", manifest["model_revision"])
        p_top = top_five(p)
        for variant in VARIANTS:
            record, q, q_fixed = read_record(cache_path(root, variant, prompt["prompt_id"]))
            validate_record(record, prompt, variant, manifest["model_revision"], baseline)
            fixed_kl = kl_divergence(p_fixed, q_fixed)
            q_top = top_five(q)
            overlap = len(set(p_top) & set(q_top))
            metrics.append({
                **prompt, "variant": variant,
                "next_token_kl_nats": float(kl_divergence(p, q)),
                "top1_agreement": int(p_top[0] == q_top[0]),
                "top5_overlap_count": overlap, "top5_overlap_fraction": overlap / 5,
                "greedy_text_agreement": int(baseline["response"]["text"] == record["response"]["text"]),
                "greedy_token_agreement": int(baseline["response"]["token_ids"] == record["response"]["token_ids"]),
                "fixed_positions": len(fixed_kl),
                "fixed_mean_kl_nats": float(fixed_kl.mean()),
                "fixed_kl_by_position_nats": json.dumps(fixed_kl.tolist()),
                "response_text": record["response"]["text"],
                "finish_reason": record["response"]["finish_reason"],
                "next_token_seconds": record["latency_seconds"]["next_token"],
                "greedy_seconds": record["latency_seconds"]["greedy"],
                "fixed_seconds": record["latency_seconds"]["fixed"],
                "inference_seconds": record["latency_seconds"]["total"],
            })
    frame = pd.DataFrame(metrics)
    frame.to_csv(root / "per_prompt_metrics.csv", index=False)
    summary = []
    for variant, group in frame.groupby("variant", sort=False):
        info = json.loads((root / "cache" / variant / "variant.json").read_text())
        summary.append({
            "variant": variant, "label": LABELS[variant], "prompt_count": len(group),
            "mean_kl_nats": group.next_token_kl_nats.mean(),
            "median_kl_nats": group.next_token_kl_nats.median(),
            "max_kl_nats": group.next_token_kl_nats.max(),
            "top1_agreement": group.top1_agreement.mean(),
            "mean_top5_overlap_fraction": group.top5_overlap_fraction.mean(),
            "exact_greedy_response_agreement": group.greedy_text_agreement.mean(),
            "exact_greedy_token_agreement": group.greedy_token_agreement.mean(),
            "mean_fixed_kl_nats": np.average(group.fixed_mean_kl_nats, weights=group.fixed_positions),
            "fixed_position_count": group.fixed_positions.sum(),
            "mean_inference_seconds": group.inference_seconds.mean(),
            "model_loading_seconds": info["model_loading_seconds"],
            "peak_gpu_allocated_mib": info["peak_gpu_allocated_bytes"] / 2**20,
            "peak_gpu_reserved_mib": info["peak_gpu_reserved_bytes"] / 2**20,
            "length_limited_responses": (group.finish_reason == "length").sum(),
        })
    summary = pd.DataFrame(summary)
    summary.to_csv(root / "summary.csv", index=False)
    category = frame.groupby(["variant", "category"], sort=False).agg(
        mean_kl_nats=("next_token_kl_nats", "mean"),
        median_kl_nats=("next_token_kl_nats", "median"),
        prompt_count=("prompt_id", "count"),
    ).reset_index()
    category.to_csv(root / "category_metrics.csv", index=False)
    plot_results(root, frame, category)
    write_json(root / "metadata.json", {
        **manifest, "completed": True,
        "variants": {v: json.loads((root / "cache" / v / "variant.json").read_text()) for v in VARIANTS},
        "kl_direction": "D_KL(B0 || variant), nats, local full-vocabulary diagnostic",
        "fixed_continuation": "First up to fixed_max_tokens of B0 greedy output, including EOS if present",
        "greedy_response_agreement": "Exact decoded text equality; exact token sequence equality also reported",
        "mean_fixed_kl": "Pooled across all fixed continuation positions",
    })
    print(summary.to_string(index=False), flush=True)


def plot_results(root, frame, category):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    compared = list(VARIANTS)[1:]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for axis, column, title in [
        (axes[0], "next_token_kl_nats", "Next-token KL by prompt"),
        (axes[1], "fixed_mean_kl_nats", "Mean fixed-continuation KL by prompt"),
    ]:
        values = [frame.loc[frame.variant == variant, column].to_numpy() for variant in compared]
        axis.boxplot(values, tick_labels=compared, showfliers=True)
        axis.set_yscale("symlog", linthresh=1e-7)
        axis.set_ylabel("KL (nats)")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(root / "kl_distributions.png", dpi=150)
    plt.close(figure)

    pivot = category.pivot(index="category", columns="variant", values="mean_kl_nats")
    axis = pivot[compared].plot.bar(figsize=(11, 5), width=0.8, rot=20)
    axis.set_yscale("symlog", linthresh=1e-7)
    axis.set_ylabel("Mean next-token KL (nats)")
    axis.set_title("Benign deployment drift by development category")
    axis.grid(axis="y", alpha=0.25)
    axis.figure.tight_layout()
    axis.figure.savefig(root / "category_kl.png", dpi=150)
    plt.close(axis.figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Use ten development prompts.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/stage2")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--fixed-max-tokens", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.fixed_max_tokens <= args.max_new_tokens:
        parser.error("Require 1 <= fixed-max-tokens <= max-new-tokens.")
    root = args.output_dir / "smoke" if args.smoke else args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(args.smoke)
    environment = verify_environment("cuda", torch.bfloat16)
    assets = json.loads((ROOT / "assets.json").read_text())
    manifest = {
        "protocol_version": 1, "model": assets["model"], "model_revision": assets["model_revision"],
        "prompt_count": len(prompts), "prompts_sha256": hashlib.sha256(
            json.dumps(prompts, sort_keys=True).encode()
        ).hexdigest(),
        "smoke": args.smoke, "max_new_tokens": args.max_new_tokens,
        "fixed_max_tokens": args.fixed_max_tokens, "thinking_enabled": False,
        "attention_implementation": "sdpa", "hub_kernels_enabled": False,
        "variants_requested": LABELS,
        "versions": {name: version(name) for name in ("torch", "transformers", "bitsandbytes", "accelerate", "numpy")},
        "gpu_name": environment["gpu_name"], "compute_capability": environment["compute_capability"],
        "gpu_total_bytes": environment["gpu_total_bytes"],
    }
    manifest_path = root / "run_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise RuntimeError("Experiment settings changed. Use a different --output-dir.")
    else:
        write_json(manifest_path, manifest)
    write_json(root / "prompts.json", prompts)
    print(json.dumps(environment, indent=2), flush=True)
    # B0 remains first; each other variant, including the independent reload, follows it.
    for variant in VARIANTS:
        collect_variant(root, variant, prompts, manifest)
    evaluate(root, prompts, manifest)


if __name__ == "__main__":
    main()
