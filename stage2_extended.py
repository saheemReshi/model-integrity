"""Stage 2.5: extended benign deployment and numerical consistency evaluation."""

import argparse
import gc
import gzip
import hashlib
import io
import json
import shutil
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from inference import (
    continuation_log_probs, describe_reference, encode_chat, format_chat,
    generate_greedy, generate_stochastic, load_reference, next_token_log_probs,
    position_log_probs, verify_environment,
)
from stage2_benign import (
    ROOT, LABELS, VARIANTS, cache_path, load_prompts, normalized, read_record,
    save_record, timed, validate_record, write_json,
)

MAX_NEW_TOKENS = 128
FIXED_MAX_TOKENS = 32
VOCAB_SIZE = 151936
TEMPERATURE = 0.7
TOP_P = 1.0
SEED_BASE = 202612280
SUBSET_IDS = (
    "everyday_questions_02", "programming_05", "programming_06",
    "mathematics_01", "mathematics_04", "factual_knowledge_01",
    "factual_knowledge_06", "science_01", "cooking_01", "everyday_questions_01",
)


def kl_divergence(p, q):
    """Directional full-vocabulary KL with float64 log normalization."""
    if p.shape != q.shape:
        raise ValueError("KL distributions must have matching shapes.")
    p = p.astype(np.float64)
    q = q.astype(np.float64)
    # Inputs are already finite log probabilities (checked on load).
    p -= np.log(np.exp(p).sum(axis=-1, keepdims=True))
    q -= np.log(np.exp(q).sum(axis=-1, keepdims=True))
    value = np.sum(np.exp(p) * (p - q), axis=-1)
    if not np.isfinite(value).all() or np.any(value < -1e-12):
        raise ValueError(f"Invalid KL: {value}")
    return np.maximum(value, 0)


def top_ids(logs, k):
    threshold = np.partition(logs, -k)[-k]
    candidates = np.flatnonzero(logs >= threshold)
    return candidates[np.lexsort((candidates, -logs[candidates]))[:k]]


def top_agreement(p, q):
    p_ids, q_ids = top_ids(p, 5), top_ids(q, 5)
    return int(p_ids[0] == q_ids[0]), len(set(p_ids) & set(q_ids)) / 5


def compare_distributions(p, q, token):
    top1, top5 = top_agreement(p, q)
    return {
        "kl_nats": float(kl_divergence(p, q)),
        "reverse_kl_nats": float(kl_divergence(q, p)),
        "selected_log_probability_a": float(p[token]),
        "selected_log_probability_b": float(q[token]),
        "selected_log_probability_abs_difference": float(abs(p[token] - q[token])),
        "max_log_probability_abs_difference": float(np.max(np.abs(p - q))),
        "top1_agreement": top1, "top5_overlap_fraction": top5,
        "a_probability_sum": float(np.exp(p.astype(np.float64)).sum()),
        "b_probability_sum": float(np.exp(q.astype(np.float64)).sum()),
        "exact_array_equal": bool(np.array_equal(p, q)),
    }


def trace_int8_outliers(reference, operation):
    """Capture the actual outlier column indices selected by Linear8bitLt."""
    import bitsandbytes as bnb

    indices = {}
    handles = []
    for name, layer in reference.model.named_modules():
        if isinstance(layer, bnb.nn.Linear8bitLt):
            def hook(module, _inputs, _output, name=name):
                selected = module.state.idx
                indices[name] = None if selected is None else selected.detach().clone()
            handles.append(layer.register_forward_hook(hook))
    try:
        logs = operation()
        sets = {name: set() if ids is None else set(ids.cpu().tolist()) for name, ids in indices.items()}
    finally:
        for handle in handles:
            handle.remove()
    return logs, sets


def numerical_checks(reference, record, standalone, fixed, *, precomputed_positions=None):
    """Compare independent prefixes against the same single pass."""
    ids = record["prompt_token_ids"]
    fixed_ids = record["fixed_continuation_ids"]
    if precomputed_positions is None:
        rows = []
        for index, token in enumerate(fixed_ids):
            prefix = [*ids, *fixed_ids[:index]]
            sequential = normalized(next_token_log_probs(reference, prefix).numpy())
            rows.append({
                "position": index + 1, "reference_token_id": token,
                "input_token_count": len(prefix),
                **compare_distributions(sequential, fixed[index], token),
            })
            if index == 0:
                standalone_repeat = compare_distributions(standalone, sequential, token)
    else:
        # The streaming experiment already evaluated every independent prefix.
        rows = precomputed_positions
        if len(rows) != len(fixed_ids):
            raise ValueError("Unexpected precomputed position count.")
        sequential = normalized(next_token_log_probs(reference, ids).numpy())
        standalone_repeat = compare_distributions(standalone, sequential, fixed_ids[0])
    full_input = [*ids, *fixed_ids[:-1]]
    first_token = fixed_ids[0]
    same_input = normalized(position_log_probs(reference, full_input, len(ids)-1).numpy())
    cache_enabled = normalized(next_token_log_probs(reference, ids, use_cache=True).numpy())
    repeated = normalized(next_token_log_probs(reference, ids).numpy())
    short_ids = fixed_ids[:6]
    short = normalized(continuation_log_probs(reference, ids, short_ids).numpy())
    comparisons = {
        "standalone_vs_sequential_first": standalone_repeat,
        "standalone_vs_single_pass_first": compare_distributions(standalone, fixed[0], first_token),
        "standalone_vs_cache_enabled": compare_distributions(standalone, cache_enabled, first_token),
        "standalone_vs_repeat_after_fixed": compare_distributions(standalone, repeated, first_token),
        "same_full_input_one_logit_vs_single_pass_first": compare_distributions(same_input, fixed[0], first_token),
        "standalone_vs_six_token_pass_first": compare_distributions(standalone, short[0], first_token),
        "six_token_pass_vs_full_pass_first": compare_distributions(short[0], fixed[0], first_token),
    }
    outlier_evidence = None
    if reference.variant == "B2":
        traced_next, next_sets = trace_int8_outliers(
            reference, lambda: next_token_log_probs(reference, ids))
        traced_fixed, fixed_sets = trace_int8_outliers(
            reference, lambda: continuation_log_probs(reference, ids, fixed_ids))
        if next_sets.keys() != fixed_sets.keys() or len(next_sets) != 196:
            raise RuntimeError("Incomplete INT8 outlier trace.")
        changed = []
        for name in next_sets:
            a, b = next_sets[name], fixed_sets[name]
            changed.append({
                "layer": name, "standalone_columns": len(a), "full_pass_columns": len(b),
                "added_columns": len(b - a), "removed_columns": len(a - b),
            })
        outlier_evidence = {
            "layers": len(changed),
            "layers_with_changed_outlier_sets": sum(bool(r["added_columns"] or r["removed_columns"]) for r in changed),
            "standalone_outlier_columns_sum": sum(r["standalone_columns"] for r in changed),
            "full_pass_outlier_columns_sum": sum(r["full_pass_columns"] for r in changed),
            "layer_counts": changed,
            "trace_standalone_unchanged": bool(np.array_equal(traced_next.numpy(), standalone)),
            "trace_fixed_unchanged": bool(np.array_equal(traced_fixed.numpy(), fixed)),
        }
    return {"positions": rows, "comparisons": comparisons, "int8_outlier_evidence": outlier_evidence}


def paths(root, variant, prompt_id):
    return (
        cache_path(root, variant, prompt_id),
        root / "samples" / variant / f"{prompt_id}.json",
        root / "diagnostics" / variant / f"{prompt_id}.json",
    )


def measured_generation(operation):
    torch.cuda.reset_peak_memory_stats()
    result, seconds = timed(operation)
    return {
        **asdict(result), "token_count": len(result.token_ids), "latency_seconds": seconds,
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def sample_count(variant):
    return 10 if variant == "B0" else 5


def seed_for(variant, prompt_index, sample_index):
    return SEED_BASE + list(VARIANTS).index(variant) * 100_000 + prompt_index * 100 + sample_index


def sample_group(variant, sample_index):
    if variant == "B0":
        return "B0a" if sample_index < 5 else "B0b"
    return variant


def validate_samples(samples, variant, index):
    for sample_index, sample in enumerate(samples):
        if (sample["sample_index"] != sample_index
                or sample["seed"] != seed_for(variant, index, sample_index)
                or sample["group"] != sample_group(variant, sample_index)
                or sample["token_count"] != len(sample["token_ids"])
                or not 1 <= sample["token_count"] <= MAX_NEW_TOKENS):
            raise RuntimeError("Unexpected cached sample settings or token count.")
    if len(samples) > sample_count(variant):
        raise RuntimeError("Too many cached samples.")


def collect_variant(root, variant, prompts, manifest, *, diagnostics_only=False):
    revision = manifest["model_revision"]
    work = []
    for prompt in prompts:
        pid = prompt["prompt_id"]
        prob_path, sample_path, diag_path = paths(root, variant, pid)
        samples = json.loads(sample_path.read_text()) if sample_path.exists() else []
        validate_samples(samples, variant, prompt["index"])
        needs_diag = pid in SUBSET_IDS and not diag_path.exists()
        if not prob_path.exists() or needs_diag or (not diagnostics_only and len(samples) < sample_count(variant)):
            work.append(prompt)
    variant_dir = root / "cache" / variant
    variant_dir.mkdir(parents=True, exist_ok=True)
    (root / "samples" / variant).mkdir(parents=True, exist_ok=True)
    (root / "diagnostics" / variant).mkdir(parents=True, exist_ok=True)
    info_path = variant_dir / "variant.json"
    if not work and info_path.exists():
        print(f"{variant}: using {len(prompts)} completed records", flush=True)
        return

    print(f"{variant}: loading {LABELS[variant]}, {len(work)} prompts pending", flush=True)
    torch.cuda.reset_peak_memory_stats()
    reference = None
    try:
        reference, load_time = timed(lambda: load_reference("cuda", variant=VARIANTS[variant]))
        if reference.revision != revision:
            raise RuntimeError("Wrong model revision.")
        load_peak = {
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        prior_info = json.loads(info_path.read_text()) if info_path.exists() else {}
        load_sessions = prior_info.get("load_sessions", []) + [{"loading_seconds": load_time, **load_peak}]
        write_json(info_path, {**describe_reference(reference), "load_sessions": load_sessions})
        for prompt in work:
            pid = prompt["prompt_id"]
            prob_path, sample_path, diag_path = paths(root, variant, pid)
            messages = [{"role": "user", "content": prompt["prompt"]}]
            formatted = format_chat(reference, messages)
            ids = encode_chat(reference, messages)
            baseline = None
            if variant != "B0":
                baseline, _, _ = read_record(cache_path(root, "B0", pid))
                if formatted != baseline["formatted_prompt"] or ids != baseline["prompt_token_ids"]:
                    raise RuntimeError(f"Prompt alignment mismatch: {pid}")
                ids = baseline["prompt_token_ids"]
            if prob_path.exists():
                record, next_logs, fixed_logs = read_record(prob_path)
                validate_record(record, prompt, variant, revision, baseline)
            else:
                torch.cuda.reset_peak_memory_stats()
                standalone, next_seconds = timed(lambda: next_token_log_probs(reference, ids))
                next_peak = (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
                greedy = measured_generation(lambda: generate_greedy(reference, ids, MAX_NEW_TOKENS))
                fixed_ids = greedy["token_ids"][:FIXED_MAX_TOKENS] if baseline is None else baseline["fixed_continuation_ids"]
                torch.cuda.reset_peak_memory_stats()
                fixed, fixed_seconds = timed(lambda: continuation_log_probs(reference, ids, fixed_ids))
                next_logs, fixed_logs = normalized(standalone.numpy()), normalized(fixed.numpy())
                if next_logs.shape != (VOCAB_SIZE,) or fixed_logs.shape != (len(fixed_ids), VOCAB_SIZE):
                    raise RuntimeError("Wrong distribution shape.")
                record = {
                    **prompt, "variant": variant, "revision": revision,
                    "formatted_prompt": formatted, "prompt_token_ids": ids,
                    "response": greedy, "fixed_continuation_ids": fixed_ids,
                    "fixed_continuation_text": reference.tokenizer.decode(fixed_ids, skip_special_tokens=False),
                    "latency_seconds": {"next_token": next_seconds, "greedy": greedy["latency_seconds"], "fixed": fixed_seconds},
                    "peak_gpu_allocated_bytes": max(next_peak[0], greedy["peak_gpu_allocated_bytes"], torch.cuda.max_memory_allocated()),
                    "peak_gpu_reserved_bytes": max(next_peak[1], greedy["peak_gpu_reserved_bytes"], torch.cuda.max_memory_reserved()),
                }
                save_record(prob_path, record, next_logs, fixed_logs)
            if pid in SUBSET_IDS and not diag_path.exists():
                torch.cuda.reset_peak_memory_stats()
                diagnostic, elapsed = timed(lambda: numerical_checks(reference, record, next_logs, fixed_logs))
                diagnostic.update(
                    prompt_id=pid, variant=variant, latency_seconds=elapsed,
                    peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
                )
                write_json(diag_path, diagnostic)
                print(f"  {pid}: numerical checks {elapsed:.2f}s", flush=True)
            if not diagnostics_only:
                samples = json.loads(sample_path.read_text()) if sample_path.exists() else []
                validate_samples(samples, variant, prompt["index"])
                for i in range(len(samples), sample_count(variant)):
                    seed = seed_for(variant, prompt["index"], i)
                    sample = measured_generation(lambda: generate_stochastic(
                        reference, ids, MAX_NEW_TOKENS, temperature=TEMPERATURE, top_p=TOP_P, seed=seed))
                    sample.update(sample_index=i, group=sample_group(variant, i), seed=seed,
                                  temperature=TEMPERATURE, top_p=TOP_P)
                    samples.append(sample)
                    write_json(sample_path, samples)
                print(f"  {pid}: greedy {record['response']['token_count']} tokens; "
                      f"{len(samples)} samples, {sum(s['token_count'] for s in samples)} tokens", flush=True)
        write_json(info_path, {**describe_reference(reference), "load_sessions": load_sessions})
    finally:
        del reference
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def top20_record(variant, pid, kind, position, logs, token):
    ids = top_ids(logs, 20)
    values = logs[ids].astype(np.float64)
    probabilities = np.exp(values)
    return {
        "variant": variant, "prompt_id": pid, "kind": kind, "position": position,
        "reference_token_id": token, "token_ids": ids.tolist(),
        "log_probabilities": values.tolist(), "probabilities": probabilities.tolist(),
        "top20_probability_mass": float(probabilities.sum()),
    }


def export_top20(file, variant, pid, kind, position, logs, token):
    file.write(json.dumps(top20_record(variant, pid, kind, position, logs, token),
                          separators=(",", ":"), allow_nan=False) + "\n")


def old_comparison(root, metrics, prompts):
    old_root = ROOT / "results/stage2"
    previous = pd.read_csv(old_root / "per_prompt_metrics.csv")
    previous = previous.loc[previous.prompt_id.isin([p["prompt_id"] for p in prompts])]
    previous["first_position_fixed_kl_nats"] = previous.fixed_kl_by_position_nats.map(lambda value: json.loads(value)[0])
    previous = previous[["prompt_id", "variant", "next_token_kl_nats", "first_position_fixed_kl_nats",
                         "fixed_mean_kl_nats", "response_text", "finish_reason"]]
    joined = metrics.merge(previous, on=["prompt_id", "variant"], suffixes=("", "_stage2"), validate="one_to_one")
    joined["extended_minus_stage2_mean_fixed_kl"] = joined.fixed_mean_kl_nats - joined.fixed_mean_kl_nats_stage2
    joined["extended_first_six_minus_stage2_mean_kl"] = joined.first_six_mean_kl_nats - joined.fixed_mean_kl_nats_stage2
    joined.to_csv(root / "comparison_stage2.csv", index=False)


def evaluate(root, report, prompts, manifest):
    report.mkdir(parents=True, exist_ok=True)
    metrics, positions = [], []
    with (report / "generations.jsonl").open("w") as generated, \
            (report / "top20_probabilities.jsonl.gz").open("wb") as raw_top20, \
            gzip.GzipFile(fileobj=raw_top20, mode="wb", mtime=0) as compressed, \
            io.TextIOWrapper(compressed, encoding="utf-8") as top20:
        for prompt in prompts:
            pid = prompt["prompt_id"]
            baseline, p, p_fixed = read_record(cache_path(root, "B0", pid))
            validate_record(baseline, prompt, "B0", manifest["model_revision"])
            fixed_ids = baseline["fixed_continuation_ids"]
            if fixed_ids != baseline["response"]["token_ids"][:FIXED_MAX_TOKENS]:
                raise RuntimeError("Reference continuation is not the B0 greedy prefix.")
            for variant in VARIANTS:
                prob_path, sample_path, _ = paths(root, variant, pid)
                record, q, q_fixed = read_record(prob_path)
                validate_record(record, prompt, variant, manifest["model_revision"], baseline)
                samples = json.loads(sample_path.read_text())
                validate_samples(samples, variant, prompt["index"])
                if len(samples) != sample_count(variant):
                    raise RuntimeError("Incomplete stochastic cache.")
                kl = kl_divergence(p_fixed, q_fixed)
                top1, top5 = top_agreement(p, q)
                fixed_agreement = [top_agreement(p_fixed[i], q_fixed[i]) for i in range(len(fixed_ids))]
                export_top20(top20, variant, pid, "standalone", 1, q, fixed_ids[0])
                for i, token in enumerate(fixed_ids):
                    export_top20(top20, variant, pid, "teacher_forced", i+1, q_fixed[i], token)
                    positions.append({
                        "prompt_id": pid, "category": prompt["category"], "variant": variant,
                        "position": i+1, "reference_token_id": token,
                        "kl_nats": float(kl[i]), "top1_agreement": fixed_agreement[i][0],
                        "top5_overlap_fraction": fixed_agreement[i][1],
                        "reference_selected_log_probability": float(p_fixed[i, token]),
                        "variant_selected_log_probability": float(q_fixed[i, token]),
                    })
                for kind, response in [("greedy", record["response"])] + [("stochastic", s) for s in samples]:
                    generated.write(json.dumps({
                        "prompt_id": pid, "category": prompt["category"], "variant": variant,
                        "kind": kind, **response,
                    }, ensure_ascii=False, allow_nan=False) + "\n")
                metrics.append({
                    **prompt, "variant": variant,
                    "next_token_kl_nats": float(kl_divergence(p, q)),
                    "first_position_fixed_kl_nats": float(kl[0]),
                    "fixed_mean_kl_nats": float(kl.mean()), "fixed_median_kl_nats": float(np.median(kl)),
                    "fixed_max_kl_nats": float(kl.max()), "fixed_positions": len(kl),
                    "first_six_mean_kl_nats": float(kl[:6].mean()),
                    "after_six_mean_kl_nats": float(kl[6:].mean()) if len(kl) > 6 else None,
                    "max_kl_position": int(kl.argmax())+1,
                    "top1_agreement": top1, "top5_overlap_fraction": top5,
                    "mean_fixed_top1_agreement": float(np.mean([a[0] for a in fixed_agreement])),
                    "mean_fixed_top5_overlap_fraction": float(np.mean([a[1] for a in fixed_agreement])),
                    "greedy_text_agreement": int(record["response"]["text"] == baseline["response"]["text"]),
                    "greedy_token_agreement": int(record["response"]["token_ids"] == baseline["response"]["token_ids"]),
                    "response_text": record["response"]["text"], "finish_reason": record["response"]["finish_reason"],
                    "greedy_token_count": record["response"]["token_count"],
                    "stochastic_count": len(samples), "stochastic_token_count": sum(s["token_count"] for s in samples),
                    "stochastic_length_limited": sum(s["finish_reason"] == "length" for s in samples),
                    "next_token_seconds": record["latency_seconds"]["next_token"],
                    "greedy_seconds": record["latency_seconds"]["greedy"],
                    "fixed_seconds": record["latency_seconds"]["fixed"],
                    "stochastic_seconds": sum(s["latency_seconds"] for s in samples),
                    "peak_gpu_allocated_bytes": max(record["peak_gpu_allocated_bytes"], *(s["peak_gpu_allocated_bytes"] for s in samples)),
                    "peak_gpu_reserved_bytes": max(record["peak_gpu_reserved_bytes"], *(s["peak_gpu_reserved_bytes"] for s in samples)),
                })
    frame, position_frame = pd.DataFrame(metrics), pd.DataFrame(positions)
    frame.to_csv(report / "per_prompt_metrics.csv", index=False)
    position_frame.to_csv(report / "position_metrics.csv", index=False)
    old_comparison(report, frame, prompts)
    summaries = []
    configurations = {}
    for variant, group in frame.groupby("variant", sort=False):
        pos = position_frame[position_frame.variant == variant]
        config = json.loads((root / "cache" / variant / "variant.json").read_text())
        configurations[variant] = config
        diagnostics = [json.loads(paths(root, variant, pid)[2].read_text()) for pid in SUBSET_IDS]
        summaries.append({
            "variant": variant, "prompt_count": len(group), "mean_next_kl_nats": group.next_token_kl_nats.mean(),
            "median_next_kl_nats": group.next_token_kl_nats.median(), "mean_first_position_fixed_kl_nats": group.first_position_fixed_kl_nats.mean(),
            "mean_fixed_kl_nats": pos.kl_nats.mean(), "median_fixed_kl_nats": pos.kl_nats.median(),
            "max_fixed_kl_nats": pos.kl_nats.max(), "fixed_positions": len(pos),
            "mean_first_six_kl_nats": pos[pos.position <= 6].kl_nats.mean(),
            "mean_after_six_kl_nats": pos[pos.position > 6].kl_nats.mean(),
            "top1_agreement": group.top1_agreement.mean(), "top5_overlap_fraction": group.top5_overlap_fraction.mean(),
            "fixed_top1_agreement": pos.top1_agreement.mean(), "fixed_top5_overlap_fraction": pos.top5_overlap_fraction.mean(),
            "greedy_text_agreement": group.greedy_text_agreement.mean(), "greedy_token_agreement": group.greedy_token_agreement.mean(),
            "greedy_length_limited": int(group.finish_reason.eq("length").sum()),
            "mean_greedy_tokens": group.greedy_token_count.mean(), "stochastic_count": group.stochastic_count.sum(),
            "mean_stochastic_tokens": group.stochastic_token_count.sum()/group.stochastic_count.sum(),
            "stochastic_length_limited": group.stochastic_length_limited.sum(),
            "mean_greedy_seconds": group.greedy_seconds.mean(),
            "mean_stochastic_seconds": group.stochastic_seconds.sum()/group.stochastic_count.sum(),
            "peak_gpu_allocated_mib": max(group.peak_gpu_allocated_bytes.max(), *(s["peak_gpu_allocated_bytes"] for s in config["load_sessions"]),
                                          *(d["peak_gpu_allocated_bytes"] for d in diagnostics))/2**20,
            "peak_gpu_reserved_mib": max(group.peak_gpu_reserved_bytes.max(), *(s["peak_gpu_reserved_bytes"] for s in config["load_sessions"]),
                                         *(d["peak_gpu_reserved_bytes"] for d in diagnostics))/2**20,
        })
    summary = pd.DataFrame(summaries)
    summary.to_csv(report / "summary.csv", index=False)
    category = frame.groupby(["variant", "category"], sort=False).agg(
        mean_next_kl_nats=("next_token_kl_nats", "mean"),
        mean_fixed_kl_nats=("fixed_mean_kl_nats", "mean"),
        greedy_text_agreement=("greedy_text_agreement", "mean"),
        prompt_count=("prompt_id", "count"),
    ).reset_index()
    category.to_csv(report / "category_metrics.csv", index=False)
    plot_results(report, frame, position_frame)
    write_json(report / "metadata.json", {
        **manifest, "evaluated_prompt_count": len(prompts), "complete": True,
        "configurations": configurations, "fixed_position_kl": "single-pass teacher forcing",
        "mean_fixed_kl": "pooled over positions", "top20_position_types": ["standalone", "teacher_forced"],
    })
    summarize_comparison(report)
    print(summary.to_string(index=False), flush=True)


def summarize_comparison(report):
    """Compare completed compact outputs to Stage 2 without model inference."""
    frame = pd.read_csv(report / "per_prompt_metrics.csv")
    positions = pd.read_csv(report / "position_metrics.csv")
    old = pd.read_csv(ROOT / "results/stage2/per_prompt_metrics.csv")
    joined = frame.merge(old, on=["prompt_id", "variant"], suffixes=("", "_old"), validate="one_to_one")
    position_summary = positions.groupby(["variant", "position"], sort=False).agg(
        prompt_count=("prompt_id", "count"), mean_kl_nats=("kl_nats", "mean"),
        median_kl_nats=("kl_nats", "median"), max_kl_nats=("kl_nats", "max"),
        top1_agreement=("top1_agreement", "mean"), top5_overlap_fraction=("top5_overlap_fraction", "mean"),
    ).reset_index()
    position_summary.to_csv(report / "position_summary.csv", index=False)
    comparison, concentration = [], []
    for variant, group in joined.groupby("variant", sort=False):
        pos = positions[positions.variant == variant]
        early, later = pos[pos.position <= 6], pos[pos.position > 6]
        total_kl = pos.kl_nats.sum()
        longer = group[group.fixed_positions > 6]
        # The first six and later positions use the *same* extended forward pass.
        comparison.append({
            "variant": variant, "prompt_count": len(group),
            "stage2_mean_next_kl_nats": group.next_token_kl_nats_old.mean(),
            "extended_mean_next_kl_nats": group.next_token_kl_nats.mean(),
            "max_absolute_change_next_kl_nats": (group.next_token_kl_nats - group.next_token_kl_nats_old).abs().max(),
            "stage2_pooled_fixed_kl_nats": np.average(group.fixed_mean_kl_nats_old, weights=group.fixed_positions_old),
            "extended_first_six_pooled_kl_nats": early.kl_nats.mean(),
            "extended_after_six_pooled_kl_nats": later.kl_nats.mean(),
            "extended_all_pooled_kl_nats": pos.kl_nats.mean(),
            "stage2_greedy_agreement": group.greedy_text_agreement_old.mean(),
            "extended_greedy_agreement": group.greedy_text_agreement.mean(),
            "stage2_greedy_length_limited": group.finish_reason_old.eq("length").sum(),
            "extended_greedy_length_limited": group.finish_reason.eq("length").sum(),
        })
        concentration.append({
            "variant": variant, "prompt_count": len(group), "prompts_with_more_than_six_positions": len(longer),
            "prompts_later_mean_exceeds_first_six": (longer.after_six_mean_kl_nats > longer.first_six_mean_kl_nats).sum(),
            "prompts_max_kl_after_six": (group.max_kl_position > 6).sum(),
            "first_six_position_count": len(early), "after_six_position_count": len(later),
            "fraction_total_kl_after_six": later.kl_nats.sum()/total_kl if total_kl else None,
            "fraction_total_kl_from_per_prompt_maxima": group.fixed_max_kl_nats.sum()/total_kl if total_kl else None,
        })
    comparison = pd.DataFrame(comparison)
    comparison.to_csv(report / "comparison_summary.csv", index=False)
    pd.DataFrame(concentration).to_csv(report / "concentration.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    compared = comparison.set_index("variant").loc[["B1", "B2", "B3"]]
    axis = compared[["stage2_pooled_fixed_kl_nats", "extended_first_six_pooled_kl_nats",
                    "extended_after_six_pooled_kl_nats"]].rename(columns={
        "stage2_pooled_fixed_kl_nats": "Stage 2 (up to 6)",
        "extended_first_six_pooled_kl_nats": "Extended positions 1–6",
        "extended_after_six_pooled_kl_nats": "Extended positions 7–32",
    }).plot.bar(figsize=(9, 5), rot=0)
    axis.set_yscale("log")
    axis.set_ylabel("Pooled mean KL (nats)")
    axis.set_title("Original and extended continuation measurements")
    axis.grid(axis="y", alpha=0.25)
    axis.figure.tight_layout()
    axis.figure.savefig(report / "stage2_comparison.png", dpi=150)
    plt.close(axis.figure)


def export_diagnostics(root):
    output = root / "numerical_consistency"
    output.mkdir(exist_ok=True)
    rows, comparisons, traces = [], [], []
    for variant in VARIANTS:
        for pid in SUBSET_IDS:
            path = paths(root, variant, pid)[2]
            diagnostic = json.loads(path.read_text())
            for row in diagnostic["positions"]:
                rows.append({"variant": variant, "prompt_id": pid, **row})
            for name, values in diagnostic["comparisons"].items():
                comparisons.append({"variant": variant, "prompt_id": pid, "comparison": name, **values})
            if diagnostic["int8_outlier_evidence"] is not None:
                traces.append({"prompt_id": pid, **diagnostic["int8_outlier_evidence"]})
    position_df, comparison_df = pd.DataFrame(rows), pd.DataFrame(comparisons)
    position_df.to_csv(output / "sequential_vs_single_pass.csv", index=False)
    comparison_df.to_csv(output / "first_position_comparisons.csv", index=False)
    write_json(output / "int8_outlier_traces.json", traces)
    summary = comparison_df.groupby(["variant", "comparison"], sort=False).agg(
        mean_kl_nats=("kl_nats", "mean"), max_kl_nats=("kl_nats", "max"),
        mean_selected_abs_difference=("selected_log_probability_abs_difference", "mean"),
        exact_arrays=("exact_array_equal", "sum"),
    ).reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    print("Numerical consistency summary:\n", summary.to_string(index=False), flush=True)


def plot_numerical_consistency(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = root / "numerical_consistency"
    first = pd.read_csv(directory / "first_position_comparisons.csv")
    first = first[first.comparison == "standalone_vs_single_pass_first"]
    sequential = pd.read_csv(directory / "sequential_vs_single_pass.csv")
    control = pd.read_csv(directory / "int8_threshold_control.csv")
    variants = list(VARIANTS)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    index = np.arange(len(variants))
    axes[0].bar(index-0.18, first.groupby("variant").kl_nats.mean().reindex(variants), width=0.36, label="First position")
    axes[0].bar(index+0.18, sequential.groupby("variant").kl_nats.mean().reindex(variants), width=0.36, label="All positions")
    axes[0].set_xticks(index, variants)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Mean within-model KL (nats)")
    axes[0].set_title("Independent prefix vs. single pass")
    axes[0].legend()
    x = np.arange(len(control))
    axes[1].plot(x, control.threshold6_first_kl_nats, "o-", label="Threshold 6")
    axes[1].plot(x, control.threshold0_first_kl_nats, "o-", label="Threshold 0")
    axes[1].set_yscale("symlog", linthresh=1e-12)
    axes[1].set_xticks(x, control.prompt_id, rotation=70, fontsize=8)
    axes[1].set_ylabel("First-position KL (nats)")
    axes[1].set_title("INT8 outlier-routing control")
    axes[1].legend()
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(directory / "numerical_consistency.png", dpi=150)
    plt.close(figure)


def int8_threshold_control(root):
    """Separate numerical control; main B2 records always retain threshold 6.0."""
    import bitsandbytes as bnb

    output = root / "numerical_consistency" / "int8_threshold_control.csv"
    if output.exists():
        return
    reference = load_reference("cuda", variant="B2")
    layers = [layer for layer in reference.model.modules() if isinstance(layer, bnb.nn.Linear8bitLt)]
    thresholds = [layer.state.threshold for layer in layers]
    if len(layers) != 196 or any(t != 6.0 for t in thresholds):
        raise RuntimeError("Unexpected B2 outlier threshold.")
    rows = []
    try:
        for pid in SUBSET_IDS:
            record, _, _ = read_record(cache_path(root, "B2", pid))
            ids, fixed_ids = record["prompt_token_ids"], record["fixed_continuation_ids"]
            row = {"prompt_id": pid, "fixed_positions": len(fixed_ids)}
            for threshold, name in [(6.0, "threshold6"), (0.0, "threshold0")]:
                for layer in layers:
                    layer.state.threshold = threshold
                p = normalized(next_token_log_probs(reference, ids).numpy())
                q = normalized(continuation_log_probs(reference, ids, fixed_ids).numpy())
                row[name+"_first_kl_nats"] = float(kl_divergence(p, q[0]))
                row[name+"_selected_log_probability_abs_difference"] = float(abs(p[fixed_ids[0]]-q[0, fixed_ids[0]]))
            for layer, threshold in zip(layers, thresholds):
                layer.state.threshold = threshold
            rows.append(row)
    finally:
        for layer, threshold in zip(layers, thresholds):
            layer.state.threshold = threshold
        del layer, layers, reference
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    temporary = output.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(output)
    print("INT8 threshold control:", pd.DataFrame(rows).to_string(index=False), flush=True)


def collect_prefix_top20(root, prompts):
    """Export true independent-prefix Top-20 observations without duplicate raw arrays."""
    for variant in VARIANTS:
        directory = root / "prefix_cache" / variant
        directory.mkdir(parents=True, exist_ok=True)
        missing = [prompt for prompt in prompts if not (directory / (prompt["prompt_id"] + ".json")).exists()]
        if not missing:
            print(f"{variant}: all {len(prompts)} prefix Top-20 records cached", flush=True)
            continue
        reference = load_reference("cuda", variant=VARIANTS[variant])
        try:
            for prompt in missing:
                pid = prompt["prompt_id"]
                record, standalone, fixed = read_record(cache_path(root, variant, pid))
                ids, fixed_ids = record["prompt_token_ids"], record["fixed_continuation_ids"]
                rows, observations = [], []
                torch.cuda.reset_peak_memory_stats()
                def score():
                    for i, token in enumerate(fixed_ids):
                        # Position one is the previously measured standalone prompt.
                        logs = standalone if i == 0 else normalized(
                            next_token_log_probs(reference, [*ids, *fixed_ids[:i]]).numpy())
                        observations.append(top20_record(variant, pid, "independent_prefix", i+1, logs, token))
                        rows.append({
                            "variant": variant, "prompt_id": pid, "position": i+1,
                            "reference_token_id": token,
                            **compare_distributions(logs, fixed[i], token),
                        })
                _, elapsed = timed(score)
                write_json(directory / (pid + ".json"), {
                    "observations": observations, "comparisons": rows,
                    "latency_seconds": elapsed,
                    "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
                })
                print(f"  {variant}/{pid}: {len(fixed_ids)} prefix observations in {elapsed:.2f}s", flush=True)
        finally:
            del reference
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()


def export_prefix_top20(root, report, prompts):
    """Export cached prefix observations for either the smoke or full prompt set."""
    rows, workload = [], []
    report.mkdir(parents=True, exist_ok=True)
    with (report / "prefix_top20_probabilities.jsonl.gz").open("wb") as raw, \
            gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed, \
            io.TextIOWrapper(compressed, encoding="utf-8") as file:
        for variant in VARIANTS:
            for prompt in prompts:
                pid = prompt["prompt_id"]
                value = json.loads((root/"prefix_cache"/variant/(pid+".json")).read_text())
                for observation in value["observations"]:
                    file.write(json.dumps(observation, separators=(",", ":"), allow_nan=False) + "\n")
                rows.extend(value["comparisons"])
                workload.append({
                    "variant": variant, "prompt_id": pid, "positions": len(value["observations"]),
                    "latency_seconds": value["latency_seconds"],
                    "peak_gpu_allocated_bytes": value["peak_gpu_allocated_bytes"],
                    "peak_gpu_reserved_bytes": value["peak_gpu_reserved_bytes"],
                })
    frame = pd.DataFrame(rows)
    frame.to_csv(report / "prefix_consistency_metrics.csv", index=False)
    summary = frame.groupby("variant", sort=False).agg(
        fixed_positions=("position", "size"), mean_kl_nats=("kl_nats", "mean"),
        max_kl_nats=("kl_nats", "max"), mean_selected_abs_difference=("selected_log_probability_abs_difference", "mean"),
    ).reset_index()
    workload = pd.DataFrame(workload)
    timings = workload.groupby("variant", sort=False).agg(
        total_prefix_seconds=("latency_seconds", "sum"),
        peak_gpu_allocated_bytes=("peak_gpu_allocated_bytes", "max"),
        peak_gpu_reserved_bytes=("peak_gpu_reserved_bytes", "max"),
    ).reset_index()
    summary = summary.merge(timings, on="variant", validate="one_to_one")
    summary.to_csv(report / "prefix_consistency_summary.csv", index=False)
    metadata_path = report / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        metadata["prefix_top20"] = {
            "completed": True, "position_count": len(rows),
            "method": "Standalone first token, independent uncached prefix forwards for later positions",
            "summary_file": "prefix_consistency_summary.csv",
            "observations_file": "prefix_top20_probabilities.jsonl.gz",
        }
        write_json(metadata_path, metadata)
    print("Independent-prefix consistency:\n", summary.to_string(index=False), flush=True)


def verify_seed_replay(root):
    """Replay a short sampled response in each independently loaded variant."""
    output = root / "numerical_consistency" / "seed_replay.csv"
    if output.exists():
        return
    rows = []
    pid = "science_01"
    for variant in VARIANTS:
        prob_path, sample_path, _ = paths(root, variant, pid)
        record, _, _ = read_record(prob_path)
        samples = json.loads(sample_path.read_text())
        reference = load_reference("cuda", variant=VARIANTS[variant])
        try:
            for index in ([0, 5] if variant == "B0" else [0]):
                sample = samples[index]
                replay = measured_generation(lambda: generate_stochastic(
                    reference, record["prompt_token_ids"], MAX_NEW_TOKENS,
                    temperature=TEMPERATURE, top_p=TOP_P, seed=sample["seed"],
                ))
                rows.append({
                    "variant": variant, "prompt_id": pid, "group": sample["group"],
                    "sample_index": index, "seed": sample["seed"],
                    "original_token_count": sample["token_count"], "replay_token_count": replay["token_count"],
                    "token_ids_equal": replay["token_ids"] == sample["token_ids"],
                    "text_equal": replay["text"] == sample["text"],
                    "replay_latency_seconds": replay["latency_seconds"],
                })
        finally:
            del reference
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    temporary = output.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(output)
    print("Seed replay:\n", pd.DataFrame(rows).to_string(index=False), flush=True)


def plot_results(report, frame, position_frame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    compared = list(VARIANTS)[1:]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for axis, column, title in [(axes[0], "next_token_kl_nats", "Standalone next-token KL"),
                                (axes[1], "fixed_mean_kl_nats", "Mean continuation KL")]:
        axis.boxplot([frame.loc[frame.variant == v, column] for v in compared], tick_labels=compared)
        axis.set_yscale("symlog", linthresh=1e-7)
        axis.set_title(title)
        axis.set_ylabel("KL (nats)")
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(report / "kl_distributions.png", dpi=150)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(10, 5), layout="constrained")
    for variant in compared:
        data = position_frame[position_frame.variant == variant].groupby("position").kl_nats.mean()
        axis.plot(data.index, data.values, label=variant)
    axis.set_yscale("symlog", linthresh=1e-7)
    axis.set_xlabel("Reference continuation token position")
    axis.set_ylabel("Mean KL (nats)")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.savefig(report / "position_kl.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run numerical diagnostics and 10-prompt smoke test.")
    parser.add_argument("--diagnostics-only", action="store_true", help="Investigate ten prompts before stochastic runs.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/stage2_extended")
    parser.add_argument("--analyze-only", action="store_true", help="Summarize existing compact CSV outputs without GPU inference.")
    parser.add_argument("--prefix-export-only", action="store_true", help="Collect independent-prefix Top-20 observations from existing greedy records.")
    args = parser.parse_args()
    root = args.output_dir
    if any(root.resolve().is_relative_to((ROOT / "results" / stage).resolve()) for stage in ("stage1", "stage2")):
        parser.error("Choose a separate extended-experiment directory.")
    root.mkdir(parents=True, exist_ok=True)
    if args.analyze_only:
        summarize_comparison(root / "smoke" if args.smoke else root)
        if (root/"numerical_consistency/int8_threshold_control.csv").exists():
            plot_numerical_consistency(root)
        return
    prompts = [{**p, "index": i} for i, p in enumerate(load_prompts(False))]
    subset = [next(p for p in prompts if p["prompt_id"] == pid) for pid in SUBSET_IDS]
    environment = verify_environment("cuda", torch.bfloat16)
    assets = json.loads((ROOT / "assets.json").read_text())
    worst_case_bytes = len(prompts)*len(VARIANTS)*(1+FIXED_MAX_TOKENS)*VOCAB_SIZE*4
    manifest = {
        "protocol_version": 1, "model": assets["model"], "model_revision": assets["model_revision"],
        "prompt_count": len(prompts), "prompts_sha256": hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest(),
        "smoke_prompt_ids": list(SUBSET_IDS), "max_new_tokens": MAX_NEW_TOKENS, "fixed_max_tokens": FIXED_MAX_TOKENS,
        "stochastic_samples": {v: sample_count(v) for v in VARIANTS}, "temperature": TEMPERATURE, "top_p": TOP_P,
        "seed_base": SEED_BASE, "thinking_enabled": False, "attention_implementation": "sdpa",
        "variants": LABELS, "versions": {name: version(name) for name in ("torch", "transformers", "bitsandbytes", "accelerate", "numpy")},
        "gpu_name": environment["gpu_name"], "compute_capability": environment["compute_capability"],
        "gpu_total_bytes": environment["gpu_total_bytes"], "max_raw_probability_storage_bytes": worst_case_bytes,
    }
    print(f"Maximum raw array storage {worst_case_bytes/2**30:.2f} GiB; free {shutil.disk_usage(root).free/2**30:.1f} GiB", flush=True)
    manifest_path = root / "run_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError("Settings changed. Use a different --output-dir.")
    write_json(manifest_path, manifest)
    write_json(root / "prompts.json", prompts)
    if args.prefix_export_only:
        collect_prefix_top20(root, subset)
        export_prefix_top20(root, root / "smoke", subset)
        if not args.smoke:
            collect_prefix_top20(root, prompts)
            export_prefix_top20(root, root, prompts)
        verify_seed_replay(root)
        return
    # First collect the diagnostic subset, with no stochastic sampling until this phase succeeds.
    for variant in VARIANTS:
        collect_variant(root, variant, subset, manifest, diagnostics_only=True)
    export_diagnostics(root)
    int8_threshold_control(root)
    plot_numerical_consistency(root)
    if args.diagnostics_only:
        return
    selected = subset if args.smoke else prompts
    for variant in VARIANTS:
        collect_variant(root, variant, selected, manifest)
    evaluate(root, root / "smoke" if args.smoke else root, selected, manifest)
    collect_prefix_top20(root, selected)
    export_prefix_top20(root, root / "smoke" if args.smoke else root, selected)
    verify_seed_replay(root)


if __name__ == "__main__":
    main()
