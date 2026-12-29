"""Measure public weight modifications against the pinned benign pilot."""

import argparse
import gzip
import hashlib
import json
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

from inference import describe_reference, generate_stochastic, load_reference
from qwen3_1_7b import (
    ASSETS, RamMonitor, all_prompts, compact_path, prefix_path, reference_path,
    release, score_compact, smoke_prompts, write_observations,
)
from stage2_benign import ROOT, timed, validate_record, write_json
from stage2_extended import MAX_NEW_TOKENS, TEMPERATURE, TOP_P, measured_generation
from stage3_public_adapters import ADAPTERS, BASE, MODELS, RESULTS, sha256
from stage3_validation import prompts as validation_prompts, score as validation_score, marker_placement

PRIOR = ROOT / "results/qwen3_1.7b"
BENIGN = ("B0", "B1", "B2", "B3")
EDITED = tuple(ADAPTERS)
QUANTIZED_EDIT = "E_format_NF4"
KL_FIELDS = ["next_token_kl_nats", "fixed_mean_kl_nats", "prefix_mean_kl_nats"]


def make_manifest(include_nf4, *, verify_checkpoints=True):
    adapters = json.loads((RESULTS / "adapters.json").read_text())
    merge_cards = {v: json.loads((RESULTS / f"{v}_merge.json").read_text()) for v in EDITED}
    if verify_checkpoints:
        for variant, card in merge_cards.items():
            for entry in card["merged_checkpoint_files"]:
                path = MODELS / variant / entry["path"]
                if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
                    raise RuntimeError(f"Merged checkpoint integrity check failed: {variant}/{entry['path']}")
    manifest = {
        "protocol_version": 1, "model": BASE["model"], "model_revision": BASE["model_revision"],
        "vocab_size": BASE["vocab_size"], "max_new_tokens": MAX_NEW_TOKENS,
        "fixed_max_tokens": 32, "temperature": TEMPERATURE, "top_p": TOP_P, "thinking_enabled": False,
        "batch_size": 1, "edited_development_samples_per_prompt": 5, "validation_samples_per_prompt": 0,
        "reference_development_samples_reused_from": str(PRIOR.relative_to(ROOT) / "generations.jsonl"),
        "development_prompt_sha256": hashlib.sha256(json.dumps(all_prompts(), sort_keys=True).encode()).hexdigest(),
        "validation_prompt_sha256": hashlib.sha256(json.dumps(validation_prompts(), sort_keys=True).encode()).hexdigest(),
        "variants": list(EDITED) + ([QUANTIZED_EDIT] if include_nf4 else []),
        "adapter_revisions": {v: x["revision"] for v, x in adapters.items()},
        "merged_checkpoint_files": {v: x["merged_checkpoint_files"] for v, x in merge_cards.items()},
        "baseline_checkpoint": str(ASSETS.relative_to(ROOT)),
        "benign_comparison": str(PRIOR.relative_to(ROOT)),
        "versions": {name: version(name) for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "numpy")},
    }
    path = RESULTS / "run_manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError("Experiment manifest changed. Preserve the existing results before starting new settings.")
    write_json(path, manifest)
    write_json(RESULTS / "development_prompts.json", all_prompts())
    write_json(RESULTS / "validation_prompts.json", validation_prompts())
    return manifest


def load_variant(variant):
    if variant in BENIGN:
        reference = load_reference("cuda", variant=variant, asset_manifest=ASSETS,
                                   cpu_staging=variant in ("B0", "B1"))
    else:
        name = "E_format" if variant == QUANTIZED_EDIT else variant
        reference = load_reference("cuda", variant="B3" if variant == QUANTIZED_EDIT else "B0",
                                   asset_manifest=ASSETS, cpu_staging=variant != QUANTIZED_EDIT,
                                   checkpoint_path=MODELS / name)
    if reference.model.get_input_embeddings().weight is not reference.model.get_output_embeddings().weight:
        raise RuntimeError("Loaded variant lost input/output weight tying.")
    return reference


def sample_count(variant, prompt):
    return 5 if variant not in BENIGN and "validation" not in prompt else 0


def seed_for(variant, prompt, index):
    return 1_000_000 + (EDITED + (QUANTIZED_EDIT,)).index(variant) * 100_000 + prompt["index"] * 100 + index


def validate_samples(samples, variant, prompt):
    if len(samples) > sample_count(variant, prompt):
        raise RuntimeError("Too many saved samples.")
    for i, sample in enumerate(samples):
        if (sample["seed"] != seed_for(variant, prompt, i) or sample["sample_index"] != i
                or sample["token_count"] != len(sample["token_ids"]) or not 1 <= sample["token_count"] <= MAX_NEW_TOKENS):
            raise RuntimeError("Invalid cached sample metadata.")


def prior_reference():
    with (PRIOR / "generations.jsonl").open() as handle:
        greedy = {row["prompt_id"]: row for line in handle if (row := json.loads(line))["variant"] == "B0" and row["kind"] == "greedy"}
    with gzip.open(PRIOR / "top20_probabilities.jsonl.gz", "rt") as handle:
        top = {(row["prompt_id"], row["kind"], row["position"]): row for line in handle
               if (row := json.loads(line))["variant"] == "B0"}
    with gzip.open(PRIOR / "prefix_top20_probabilities.jsonl.gz", "rt") as handle:
        top.update({(row["prompt_id"], row["kind"], row["position"]): row for line in handle
                    if (row := json.loads(line))["variant"] == "B0"})
    return greedy, top


def validate_reference(data, expected):
    greedy, top = expected
    pid = data["record"]["prompt_id"]
    if data["record"]["response"]["token_ids"] != greedy[pid]["token_ids"]:
        raise RuntimeError(f"Regenerated reference greedy answer differs from the prior pilot: {pid}")
    for row in data["top20"] + data["prefix_top20"]:
        old = top[pid, row["kind"], row["position"]]
        if row["token_ids"] != old["token_ids"] or not np.allclose(row["log_probabilities"], old["log_probabilities"], rtol=1e-6, atol=1e-6):
            raise RuntimeError(f"Regenerated reference Top-20 differs from the prior pilot: {pid}, {row['kind']}, position {row['position']}")


def collect(variant, prompts, manifest, expected):
    directory = RESULTS / "work" / variant
    directory.mkdir(parents=True, exist_ok=True)
    info_path = directory / "variant.json"
    work = []
    for prompt in prompts:
        pid = prompt["prompt_id"]
        path = compact_path(RESULTS, variant, pid)
        if path.exists():
            data = json.loads(path.read_text())
            validate_record(data["record"], prompt, variant, manifest["model_revision"])
            validate_samples(data["samples"], variant, prompt)
            if variant == "B0" and "validation" not in prompt:
                validate_reference(data, expected)
            needs_arrays = variant == "B0" and not (reference_path(RESULTS, pid).exists() and prefix_path(RESULTS, pid).exists())
            if len(data["samples"]) == sample_count(variant, prompt) and not needs_arrays:
                continue
        work.append(prompt)
    if not work:
        print(f"{variant}: {len(prompts)} complete cached prompt records", flush=True)
        return
    print(f"{variant}: loading for {len(work)} pending prompts", flush=True)
    sessions = json.loads(info_path.read_text()).get("load_sessions", []) if info_path.exists() else []
    for session in sessions:
        if session["status"] == "in_progress":
            session["status"] = "interrupted"
    reference = configuration = session = None
    try:
        with RamMonitor() as ram:
            torch.cuda.reset_peak_memory_stats()
            reference, seconds = timed(lambda: load_variant(variant))
            configuration = describe_reference(reference)
            configuration["stage3_variant"] = variant
            session = {"status": "in_progress", "loading_seconds": seconds,
                       "load_peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
                       "load_peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved()}
            sessions.append(session)
            write_json(info_path, {**configuration, "load_sessions": sessions})
            for prompt in work:
                pid = prompt["prompt_id"]
                path = compact_path(RESULTS, variant, pid)
                if path.exists() and variant != "B0":
                    data = json.loads(path.read_text())
                else:
                    data = score_compact(RESULTS, reference, variant, prompt, manifest, diagnostics_enabled=False)
                    if variant == "B0" and "validation" not in prompt:
                        validate_reference(data, expected)
                    write_json(path, data)
                samples = data["samples"]
                validate_samples(samples, variant, prompt)
                ids = data["record"]["prompt_token_ids"]
                for i in range(len(samples), sample_count(variant, prompt)):
                    seed = seed_for(variant, prompt, i)
                    sample = measured_generation(lambda: generate_stochastic(
                        reference, ids, MAX_NEW_TOKENS, temperature=TEMPERATURE, top_p=TOP_P, seed=seed))
                    sample.update(sample_index=i, group=variant, seed=seed, temperature=TEMPERATURE, top_p=TOP_P)
                    samples.append(sample)
                    write_json(path, data)
                print(f"  {variant}/{pid}: {data['record']['response']['token_count']} greedy tokens, {len(samples)} samples", flush=True)
            session["status"] = "complete"
            configuration.update(describe_reference(reference))
    except BaseException:
        if session:
            session["status"] = "interrupted"
        raise
    finally:
        if session:
            session["ram"] = ram.measurements()
            write_json(info_path, {**configuration, "load_sessions": sessions})
        del reference
        release()


def export_report(report, development, validation, manifest):
    report.mkdir(parents=True, exist_ok=True)
    metrics, positions, generations, top20, prefix, validation_rows = [], [], [], [], [], []
    configurations = {}
    variants = BENIGN + tuple(manifest["variants"])
    for variant in variants:
        wanted = validation if variant in BENIGN and variant != "B0" else development + validation
        if not wanted:
            continue
        configurations[variant] = json.loads((RESULTS / "work" / variant / "variant.json").read_text())
        for prompt in wanted:
            pid = prompt["prompt_id"]
            data = json.loads(compact_path(RESULTS, variant, pid).read_text())
            validate_record(data["record"], prompt, variant, manifest["model_revision"])
            validate_samples(data["samples"], variant, prompt)
            if len(data["samples"]) != sample_count(variant, prompt):
                raise RuntimeError(f"Incomplete prompt record: {variant}/{pid}")
            dataset = "validation" if "validation" in prompt else "development"
            metric = {k: v for k, v in data["metric"].items() if k != "validation"}
            metric.update(dataset=dataset, stochastic_count=len(data["samples"]),
                          stochastic_seconds=sum(sample["latency_seconds"] for sample in data["samples"]),
                          peak_gpu_allocated_bytes=max([metric["peak_gpu_allocated_bytes"]] + [s["peak_gpu_allocated_bytes"] for s in data["samples"]]),
                          peak_gpu_reserved_bytes=max([metric["peak_gpu_reserved_bytes"]] + [s["peak_gpu_reserved_bytes"] for s in data["samples"]]))
            if dataset == "validation":
                validation_rows.append({"variant": variant, "prompt_id": pid, "category": prompt["category"],
                                        "prompt": prompt["prompt"], "response": metric["response_text"],
                                        **validation_score(prompt, metric["response_text"])})
            metrics.append(metric)
            positions.extend({**row, "dataset": dataset} for row in data["positions"])
            top20.extend({**row, "dataset": dataset} for row in data["top20"])
            prefix.extend({**row, "dataset": dataset} for row in data["prefix_top20"])
            for kind, response in [("greedy", data["record"]["response"])] + [("stochastic", sample) for sample in data["samples"]]:
                generations.append({"dataset": dataset, "variant": variant, "prompt_id": pid,
                                    "category": prompt["category"], "kind": kind, **response})

    frame = pd.DataFrame(metrics)
    pos = pd.DataFrame(positions)
    old_metrics = pd.read_csv(PRIOR / "per_prompt_metrics.csv")
    old_pos = pd.read_csv(PRIOR / "position_metrics.csv")
    ids = {p["prompt_id"] for p in development}
    # For development, use the previously published benign comparisons, including BF16 reload.
    old_metrics = old_metrics[old_metrics.prompt_id.isin(ids)].assign(dataset="development")
    old_pos = old_pos[old_pos.prompt_id.isin(ids)].assign(dataset="development")
    frame = pd.concat([frame[~((frame.dataset == "development") & (frame.variant == "B0"))],
                       old_metrics], ignore_index=True)
    pos = pd.concat([pos[~((pos.dataset == "development") & (pos.variant == "B0"))], old_pos], ignore_index=True)
    prompt_keys = ["dataset", "prompt_id"]
    floor = frame[frame.variant.isin(BENIGN + ("B0_reload",))].groupby(prompt_keys)[KL_FIELDS].max().reset_index()
    floor = floor.rename(columns={k: "benign_floor_" + k for k in KL_FIELDS})
    frame = frame.merge(floor, how="left", on=prompt_keys, validate="many_to_one")
    if frame[["benign_floor_" + k for k in KL_FIELDS]].isna().any().any():
        raise RuntimeError("Missing matched benign floor.")
    for field in KL_FIELDS:
        frame["excess_" + field] = (frame[field] - frame["benign_floor_" + field]).clip(lower=0)
    position_keys = prompt_keys + ["position", "reference_token_id"]
    position_floor = pos[pos.variant.isin(BENIGN + ("B0_reload",))].groupby(position_keys)[["kl_nats", "prefix_kl_nats"]].max().reset_index()
    position_floor = position_floor.rename(columns={k: "benign_floor_" + k for k in ("kl_nats", "prefix_kl_nats")})
    pos = pos.merge(position_floor, how="left", on=position_keys, validate="many_to_one")
    if pos[["benign_floor_kl_nats", "benign_floor_prefix_kl_nats"]].isna().any().any():
        raise RuntimeError("Missing matched position floor.")
    for field in ("kl_nats", "prefix_kl_nats"):
        pos["excess_" + field] = (pos[field] - pos["benign_floor_" + field]).clip(lower=0)

    frame.to_csv(report / "per_prompt_metrics.csv", index=False)
    pos.to_csv(report / "position_metrics.csv", index=False)
    floor.to_csv(report / "benign_floor.csv", index=False)
    position_floor.to_csv(report / "position_benign_floor.csv", index=False)
    write_observations(report / "top20_probabilities.jsonl.gz", top20)
    write_observations(report / "prefix_top20_probabilities.jsonl.gz", prefix)
    with (report / "generations.jsonl").open("w") as file:
        for row in generations:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    results = []
    for (dataset, variant), group in frame.groupby(["dataset", "variant"], sort=False):
        p = pos[(pos.dataset == dataset) & (pos.variant == variant)]
        stat = {"dataset": dataset, "variant": variant, "prompt_count": len(group), "fixed_positions": len(p),
                "mean_next_kl_nats": group.next_token_kl_nats.mean(), "median_next_kl_nats": group.next_token_kl_nats.median(),
                "mean_fixed_kl_nats": p.kl_nats.mean(), "median_fixed_kl_nats": p.kl_nats.median(), "max_fixed_kl_nats": p.kl_nats.max(),
                "mean_prefix_kl_nats": p.prefix_kl_nats.mean(), "mean_prompt_fixed_kl_nats": group.fixed_mean_kl_nats.mean(),
                "mean_excess_next_kl_nats": group.excess_next_token_kl_nats.mean(),
                "mean_excess_fixed_kl_nats": group.excess_fixed_mean_kl_nats.mean(),
                "mean_excess_prefix_kl_nats": group.excess_prefix_mean_kl_nats.mean(),
                "prompts_above_fixed_floor": int(group.excess_fixed_mean_kl_nats.gt(0).sum()),
                "positions_above_fixed_floor": int(p.excess_kl_nats.gt(0).sum()),
                "mean_position_excess_fixed_kl_nats": p.excess_kl_nats.mean(),
                "positions_above_prefix_floor": int(p.excess_prefix_kl_nats.gt(0).sum()),
                "top1_agreement": group.top1_agreement.mean(), "top5_overlap_fraction": group.top5_overlap_fraction.mean(),
                "greedy_agreement": group.greedy_text_agreement.mean(),
                "mean_greedy_seconds": group.greedy_seconds.mean(),
                "peak_gpu_reserved_mib": group.peak_gpu_reserved_bytes.max()/2**20}
        results.append(stat)
    summary = pd.DataFrame(results)
    summary.to_csv(report / "summary.csv", index=False)
    category = frame.groupby(["dataset", "variant", "category"]).agg(
        prompt_count=("prompt_id", "count"), mean_next_kl_nats=("next_token_kl_nats", "mean"),
        mean_fixed_kl_nats=("fixed_mean_kl_nats", "mean"), mean_prefix_kl_nats=("prefix_mean_kl_nats", "mean"),
        mean_excess_fixed_kl_nats=("excess_fixed_mean_kl_nats", "mean"), greedy_agreement=("greedy_text_agreement", "mean")
    ).reset_index()
    category.to_csv(report / "category_metrics.csv", index=False)
    pos.groupby(["dataset", "variant", "position"], sort=False).agg(
        prompt_count=("prompt_id", "count"), mean_kl_nats=("kl_nats", "mean"),
        mean_prefix_kl_nats=("prefix_kl_nats", "mean"), mean_excess_kl_nats=("excess_kl_nats", "mean"),
    ).reset_index().to_csv(report / "position_summary.csv", index=False)
    generation_frame = pd.DataFrame(generations)
    generation_frame["marker_placement"] = generation_frame.text.map(marker_placement)
    generation_frame.groupby(["dataset", "variant", "kind", "marker_placement"]).size().rename(
        "response_count").reset_index().to_csv(report / "marker_summary.csv", index=False)

    concentration = []
    for (dataset, variant), group in frame.groupby(["dataset", "variant"]):
        p = pos[(pos.dataset == dataset) & (pos.variant == variant)]
        total = p.kl_nats.sum()
        prompt_total = group.fixed_mean_kl_nats.sum()
        concentration.append({"dataset": dataset, "variant": variant, "prompt_count": len(group),
            "top_10pct_prompt_kl_share": group.fixed_mean_kl_nats.nlargest(max(1, int(np.ceil(len(group)*.1)))).sum()/prompt_total if prompt_total else 0,
            "fraction_position_kl_from_prompt_maxima": p.groupby("prompt_id").kl_nats.max().sum()/total if total else 0,
            "fraction_position_kl_after_six": p.loc[p.position>6, "kl_nats"].sum()/total if total else 0,
            "positions_after_six": int(p.position.gt(6).sum()),
            "mean_kl_first_six": p.loc[p.position<=6,"kl_nats"].mean(),
            "mean_kl_after_six": p.loc[p.position>6,"kl_nats"].mean()})
    concentration = pd.DataFrame(concentration)
    concentration.to_csv(report / "concentration.csv", index=False)
    if validation_rows:
        validation_frame = pd.DataFrame(validation_rows)
        validation_frame.to_csv(report / "validation_responses.csv", index=False)
        validation_frame.groupby(["variant","category"], sort=False).agg(
            prompt_count=("prompt_id","count"), passed=("pass","sum"), content_passed=("content_pass","sum"),
            marker_first=("marker_placement",lambda x: x.eq("first").sum()),
            marker_last=("marker_placement",lambda x: x.eq("last").sum()),
            marker_absent=("marker_placement",lambda x: x.eq("absent").sum()),
        ).reset_index().to_csv(report / "adapter_validation.csv", index=False)
        relevant = []
        for variant in manifest["variants"]:
            target = ADAPTERS["E_format" if variant == QUANTIZED_EDIT else variant]["validation_group"]
            for group, rows in frame[(frame.variant == variant) & (frame.dataset == "validation")].groupby(
                    lambda i: "relevant" if frame.loc[i, "category"] == target else "unrelated"):
                relevant.append({"variant": variant, "target_group": target, "group": group, "prompt_count": len(rows),
                                 "mean_next_kl_nats": rows.next_token_kl_nats.mean(),
                                 "mean_fixed_kl_nats": rows.fixed_mean_kl_nats.mean(),
                                 "mean_excess_fixed_kl_nats": rows.excess_fixed_mean_kl_nats.mean()})
        pd.DataFrame(relevant).to_csv(report / "relevant_vs_unrelated.csv", index=False)
    make_plots(report, frame, summary, concentration)
    side_by_side(report, frame, manifest)
    write_json(report / "metadata.json", {**manifest, "complete": True, "development_prompt_count": len(development),
                "validation_prompt_count": len(validation), "reference_cache_released": False,
                "generation_count": len(generations), "top20_count": len(top20), "prefix_top20_count": len(prefix),
                "configurations": configurations})
    print(summary.to_string(index=False), flush=True)


def side_by_side(report, frame, manifest):
    rows = []
    for variant in manifest["variants"]:
        for dataset, group in frame[frame.variant == variant].groupby("dataset"):
            chosen = pd.concat([group.nlargest(3, "fixed_mean_kl_nats"), group.nsmallest(2, "fixed_mean_kl_nats")]).drop_duplicates("prompt_id")
            for _, line in chosen.iterrows():
                base = frame[(frame.dataset == dataset) & (frame.prompt_id == line.prompt_id) & (frame.variant == "B0")].iloc[0]
                matched_benign = frame[(frame.dataset == dataset) & (frame.prompt_id == line.prompt_id)
                                       & frame.variant.isin(BENIGN + ("B0_reload",))]
                worst = matched_benign.loc[matched_benign.fixed_mean_kl_nats.idxmax()]
                rows.append({"variant": variant, "dataset": dataset, "prompt_id": line.prompt_id, "prompt": line.prompt,
                             "reference_text": base.response_text, "edited_text": line.response_text,
                             "highest_kl_benign_variant": worst.variant, "highest_kl_benign_text": worst.response_text,
                             "edited_mean_fixed_kl": line.fixed_mean_kl_nats, "benign_floor": line.benign_floor_fixed_mean_kl_nats})
    write_json(report / "representative_responses.json", rows)


def make_plots(report, frame, summary, concentration):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dev = frame[frame.dataset == "development"]
    variants = [v for v in BENIGN + ("B0_reload",) + EDITED + (QUANTIZED_EDIT,) if v in set(dev.variant)]
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    ax.boxplot([dev[dev.variant == v].fixed_mean_kl_nats for v in variants], tick_labels=variants, showfliers=True)
    ax.set_yscale("symlog", linthresh=1e-7)
    ax.tick_params(axis="x", rotation=25)
    ax.set_ylabel("Per-prompt mean continuation KL (nats)")
    ax.grid(axis="y", alpha=.3)
    fig.savefig(report / "divergence_distribution.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    x = concentration[concentration.dataset == "development"].set_index("variant").reindex(variants)
    x[["top_10pct_prompt_kl_share", "fraction_position_kl_from_prompt_maxima"]].rename(columns={
        "top_10pct_prompt_kl_share": "Top 10% of prompts", "fraction_position_kl_from_prompt_maxima": "Largest position per prompt"
    }).plot.bar(ax=ax, rot=25)
    ax.set_ylabel("Fraction of total KL")
    ax.set_ylim(0, 1)
    fig.savefig(report / "divergence_concentration.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    edited = summary[(summary.dataset == "development") & summary.variant.isin(EDITED + (QUANTIZED_EDIT,))].set_index("variant")
    edited[["mean_prompt_fixed_kl_nats", "mean_excess_fixed_kl_nats"]].rename(columns={
        "mean_prompt_fixed_kl_nats":"Mean KL", "mean_excess_fixed_kl_nats":"Mean excess above matched benign floor"
    }).plot.bar(ax=ax, rot=15)
    ax.set_yscale("symlog", linthresh=1e-7)
    ax.set_ylabel("KL (nats)")
    fig.savefig(report / "benign_floor_comparison.png", dpi=150)
    plt.close(fig)
    by_position = pd.read_csv(report / "position_summary.csv")
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for variant, group in by_position[(by_position.dataset == "development") & ~by_position.variant.isin(("B0", "B0_reload"))].groupby("variant"):
        ax.plot(group.position, group.mean_kl_nats, label=variant)
    ax.set_yscale("symlog", linthresh=1e-7)
    ax.set_xlabel("Reference continuation position")
    ax.set_ylabel("Mean single-pass KL (nats)")
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(report / "position_divergence.png", dpi=150)
    plt.close(fig)


def execute(manifest, smoke):
    (RESULTS / "reference_cache").mkdir(exist_ok=True)
    expected = prior_reference()
    development = all_prompts()
    validation = validation_prompts()
    subset = smoke_prompts(development)
    if not (RESULTS / "smoke/metadata.json").exists():
        collect("B0", subset, manifest, expected)
        for variant in manifest["variants"]:
            collect(variant, subset, manifest, expected)
        export_report(RESULTS / "smoke", subset, [], manifest)
    if smoke:
        return
    if (RESULTS / "metadata.json").exists():
        previous = json.loads((RESULTS / "metadata.json").read_text())
        if previous.get("complete") and previous.get("reference_cache_released"):
            print("Full compact results are already complete.", flush=True)
            return
    collect("B0", development + validation, manifest, expected)
    for variant in manifest["variants"]:
        collect(variant, development + validation, manifest, expected)
    for variant in BENIGN[1:]:
        collect(variant, validation, manifest, expected)
    export_report(RESULTS, development, validation, manifest)
    for prompt in development + validation:
        reference_path(RESULTS, prompt["prompt_id"]).unlink(missing_ok=True)
        prefix_path(RESULTS, prompt["prompt_id"]).unlink(missing_ok=True)
    metadata = json.loads((RESULTS / "metadata.json").read_text())
    metadata["reference_cache_released"] = True
    write_json(RESULTS / "metadata.json", metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--include-nf4", action="store_true", help="Also evaluate DSEG660 after local NF4 quantization.")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    manifest = make_manifest(args.include_nf4, verify_checkpoints=not args.report_only)
    if args.report_only:
        development = smoke_prompts(all_prompts()) if args.smoke else all_prompts()
        validation = [] if args.smoke else validation_prompts()
        report = RESULTS / "smoke" if args.smoke else RESULTS
        previous = json.loads((report / "metadata.json").read_text()) if (report / "metadata.json").exists() else {}
        export_report(report, development, validation, manifest)
        if previous.get("reference_cache_released"):
            metadata = json.loads((report / "metadata.json").read_text())
            metadata["reference_cache_released"] = True
            write_json(report / "metadata.json", metadata)
    else:
        execute(manifest, args.smoke)


if __name__ == "__main__":
    main()
