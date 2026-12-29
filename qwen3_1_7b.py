"""Qwen3-1.7B feasibility and streaming benign deployment pilot."""

import argparse
import gc
import gzip
import hashlib
import io
import json
import threading
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch

from inference import (
    continuation_log_probs, describe_reference, encode_chat, format_chat,
    generate_greedy, generate_stochastic, load_reference, next_token_log_probs,
    verify_environment,
)
from stage2_benign import (
    ROOT, LABELS, VARIANTS, load_prompts, normalized, read_record,
    save_record, timed, validate_record, write_json,
)
from stage2_extended import (
    MAX_NEW_TOKENS, FIXED_MAX_TOKENS, TEMPERATURE, TOP_P, SUBSET_IDS,
    compare_distributions, kl_divergence, measured_generation, numerical_checks,
    sample_count, sample_group, seed_for, top20_record, top_agreement, validate_samples,
)

ASSETS = ROOT / "assets_1.7b.json"
DEFAULT_ROOT = ROOT / "results/qwen3_1.7b"


class RamMonitor:
    """Sample process RSS and system memory during a hardware attempt."""

    def __enter__(self):
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.rss_start = self.process.memory_info().rss
        self.system_used_start = psutil.virtual_memory().used
        self.peak_rss = self.rss_start
        self.peak_system_used = self.system_used_start
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def _sample(self):
        while not self.stop.wait(0.05):
            self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
            self.peak_system_used = max(self.peak_system_used, psutil.virtual_memory().used)

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
        self.peak_system_used = max(self.peak_system_used, psutil.virtual_memory().used)

    def measurements(self):
        return {
            "process_rss_start_bytes": self.rss_start,
            "peak_process_rss_bytes": self.peak_rss,
            "system_used_start_bytes": self.system_used_start,
            "peak_system_used_bytes": self.peak_system_used,
        }


def load_model(variant, gpu_limit, *, cpu_staging=False):
    """Keep the precision and quantization settings of the original pilot."""
    limit = gpu_limit if variant in ("B0", "B0_reload", "B1") else None
    return load_reference("cuda", variant=VARIANTS[variant], asset_manifest=ASSETS,
                          gpu_memory_limit_mib=limit, cpu_staging=cpu_staging and variant in ("B0", "B0_reload", "B1"))


def release():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def all_prompts():
    return [{**prompt, "index": i} for i, prompt in enumerate(load_prompts(False))]


def smoke_prompts(prompts):
    return [next(p for p in prompts if p["prompt_id"] == pid) for pid in SUBSET_IDS]


def score_reference_prompt(reference, prompt, variant="B0", baseline=None):
    messages = [{"role": "user", "content": prompt["prompt"]}]
    formatted = format_chat(reference, messages)
    ids = encode_chat(reference, messages)
    if baseline is not None:
        if formatted != baseline["formatted_prompt"] or ids != baseline["prompt_token_ids"]:
            raise RuntimeError("Prompt tokenization differs from the reference.")
        ids = baseline["prompt_token_ids"]
    torch.cuda.reset_peak_memory_stats()
    next_logs, next_seconds = timed(lambda: next_token_log_probs(reference, ids))
    next_peak = (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
    greedy = measured_generation(lambda: generate_greedy(reference, ids, MAX_NEW_TOKENS))
    fixed_ids = greedy["token_ids"][:FIXED_MAX_TOKENS] if baseline is None else baseline["fixed_continuation_ids"]
    torch.cuda.reset_peak_memory_stats()
    teacher, teacher_seconds = timed(lambda: continuation_log_probs(reference, ids, fixed_ids))
    return ({
        **prompt, "variant": variant, "revision": reference.revision,
        "formatted_prompt": formatted, "prompt_token_ids": ids,
        "response": greedy, "fixed_continuation_ids": fixed_ids,
        "latency_seconds": {"next_token": next_seconds, "greedy": greedy["latency_seconds"], "fixed": teacher_seconds},
        "peak_gpu_allocated_bytes": max(next_peak[0], greedy["peak_gpu_allocated_bytes"], torch.cuda.max_memory_allocated()),
        "peak_gpu_reserved_bytes": max(next_peak[1], greedy["peak_gpu_reserved_bytes"], torch.cuda.max_memory_reserved()),
        "process_rss_bytes": psutil.Process().memory_info().rss,
        "system_used_bytes": psutil.virtual_memory().used,
    }, normalized(next_logs.numpy()), normalized(teacher.numpy()))


def reference_path(root, pid):
    return root / "reference_cache" / (pid + ".npz")


def memory_error(error):
    message = str(error).lower()
    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in message or "cuda error: memory allocation" in message


def feasibility(root, subset):
    path = root / "feasibility.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if existing.get("selected") is not None:
            return existing
        attempts = existing["attempts"]
        old_free = existing["environment"]["gpu_free_bytes"]
    else:
        attempts = []
        old_free = 0
    environment = verify_environment("cuda", torch.bfloat16)
    root.mkdir(parents=True, exist_ok=True)
    (root/"reference_cache").mkdir(exist_ok=True)
    free_mib = environment["gpu_free_bytes"] // 2**20
    caps = sorted({int(min(3000, free_mib - 300)), 2700, 2300, 1900}, reverse=True)
    caps = [cap for cap in caps if 0 < cap <= free_mib - 250]
    for limit in [None, *caps]:
        if any(a["gpu_memory_limit_mib"] == limit and a["status"] == "oom"
               and environment["gpu_free_bytes"] <= a.get("gpu_free_bytes_before", old_free) + 128*2**20
               for a in attempts):
            continue
        print(f"BF16 hardware attempt: {'entire GPU' if limit is None else f'CPU offload, GPU cap {limit} MiB'}", flush=True)
        attempt = {"gpu_memory_limit_mib": limit, "status": "running", "prompts": [],
                   "gpu_free_bytes_before": torch.cuda.mem_get_info()[0]}
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        reference = None
        with RamMonitor() as ram:
            try:
                reference, load_time = timed(lambda: load_model("B0", limit))
                attempt.update(
                    loading_seconds=load_time, configuration=describe_reference(reference),
                    load_peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                    load_peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
                    process_rss_after_load_bytes=psutil.Process().memory_info().rss,
                    system_used_after_load_bytes=psutil.virtual_memory().used,
                )
                # Test one prompt, then the other nine using the same loaded model.
                for index, prompt in enumerate(subset):
                    record, p, fixed = score_reference_prompt(reference, prompt)
                    attempt["prompts"].append({
                        **record, "tokens_per_second": record["response"]["token_count"]/record["response"]["latency_seconds"],
                        "fixed_positions": len(record["fixed_continuation_ids"]),
                    })
                    save_record(reference_path(root, prompt["prompt_id"]), record, p, fixed)
                    print(f"  {prompt['prompt_id']}: greedy {record['response']['token_count']} tokens, "
                          f"{attempt['prompts'][-1]['tokens_per_second']:.2f} tok/s, "
                          f"teacher {record['latency_seconds']['fixed']:.3f}s", flush=True)
                    if index == 0:
                        print("  One-prompt BF16 test passed; proceeding to ten.", flush=True)
                attempt["status"] = "passed"
            except Exception as error:
                attempt.update(status="oom" if memory_error(error) else "error",
                               error_type=type(error).__name__, error=str(error))
                print(f"  Attempt {attempt['status']}: {error}", flush=True)
            finally:
                attempt["elapsed_seconds"] = time.perf_counter()-start
                attempt["final_gpu_allocated_bytes"] = torch.cuda.memory_allocated()
                attempt["final_gpu_reserved_bytes"] = torch.cuda.memory_reserved()
                attempt["peak_gpu_allocated_bytes"] = max(
                    [torch.cuda.max_memory_allocated(), attempt.get("load_peak_gpu_allocated_bytes", 0)]
                    + [r["peak_gpu_allocated_bytes"] for r in attempt["prompts"]])
                attempt["peak_gpu_reserved_bytes"] = max(
                    [torch.cuda.max_memory_reserved(), attempt.get("load_peak_gpu_reserved_bytes", 0)]
                    + [r["peak_gpu_reserved_bytes"] for r in attempt["prompts"]])
                del reference
        attempt["ram"] = ram.measurements()
        release()
        attempts.append(attempt)
        selected = ({"gpu_memory_limit_mib": limit, "configuration": attempt["configuration"]}
                    if attempt["status"] == "passed" else None)
        result = {"model": json.loads(ASSETS.read_text()), "environment": environment,
                  "attempts": attempts, "selected": selected}
        write_json(path, result)
        write_feasibility_tables(root, result)
        if selected is not None:
            print("BF16 feasibility passed:", json.dumps(selected, indent=2), flush=True)
            return result
        # The failed placement is measured in the feasibility log. Its incomplete
        # reference arrays must never be mixed into the successful configuration.
        for prompt in subset:
            reference_path(root, prompt["prompt_id"]).unlink(missing_ok=True)
        if attempt["status"] != "oom":
            raise RuntimeError("Unexpected feasibility error; inspect feasibility.json.")
    raise RuntimeError("No BF16 placement completed the smoke test; inspect feasibility.json.")



def try_cpu_staging(root, result, subset):
    """Test a CPU-loaded tied model moved to the GPU without duplicate weights."""
    if any(attempt.get("cpu_staging") for attempt in result["attempts"]):
        return result
    if result["selected"] is not None and result["selected"]["gpu_memory_limit_mib"] is None:
        return result
    candidate = root/"staged_candidate"
    candidate.mkdir(exist_ok=True)
    attempt = {"gpu_memory_limit_mib": None, "cpu_staging": True,
               "gpu_free_bytes_before": torch.cuda.mem_get_info()[0], "status": "running", "prompts": []}
    reference = None
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with RamMonitor() as ram:
        try:
            reference, load_time = timed(lambda: load_model("B0", None, cpu_staging=True))
            attempt.update(loading_seconds=load_time, configuration=describe_reference(reference),
                           load_peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                           load_peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
                           process_rss_after_load_bytes=psutil.Process().memory_info().rss)
            for prompt in subset:
                record, p, fixed = score_reference_prompt(reference, prompt)
                attempt["prompts"].append({
                    **record, "tokens_per_second": record["response"]["token_count"]/record["response"]["latency_seconds"],
                    "fixed_positions": len(record["fixed_continuation_ids"]),
                })
                save_record(candidate/(prompt["prompt_id"]+".npz"), record, p, fixed)
                print(f"CPU-staged GPU {prompt['prompt_id']}: {attempt['prompts'][-1]['tokens_per_second']:.2f} tok/s", flush=True)
            attempt["status"] = "passed"
        except Exception as error:
            attempt.update(status="oom" if memory_error(error) else "error",
                           error_type=type(error).__name__, error=str(error))
            print(f"CPU-staged GPU attempt {attempt['status']}: {error}", flush=True)
        finally:
            attempt["elapsed_seconds"] = time.perf_counter()-start
            attempt["peak_gpu_allocated_bytes"] = max(
                [torch.cuda.max_memory_allocated(), attempt.get("load_peak_gpu_allocated_bytes", 0)]
                + [r["peak_gpu_allocated_bytes"] for r in attempt["prompts"]])
            attempt["peak_gpu_reserved_bytes"] = max(
                [torch.cuda.max_memory_reserved(), attempt.get("load_peak_gpu_reserved_bytes", 0)]
                + [r["peak_gpu_reserved_bytes"] for r in attempt["prompts"]])
            del reference
    attempt["ram"] = ram.measurements()
    release()
    result["attempts"].append(attempt)
    if attempt["status"] == "passed":
        # An entire ten-prompt placement must pass before replacing the offload cache.
        for prompt in subset:
            (candidate/(prompt["prompt_id"]+".npz")).replace(reference_path(root, prompt["prompt_id"]))
        result["selected"] = {"gpu_memory_limit_mib": None, "cpu_staging": True,
                              "configuration": attempt["configuration"]}
    write_json(root/"feasibility.json", result)
    write_feasibility_tables(root, result)
    for path in candidate.glob("*.npz"):
        path.unlink()
    candidate.rmdir()
    return result


def write_feasibility_tables(root, result):
    attempts, prompts = [], []
    for index, attempt in enumerate(result["attempts"], 1):
        attempts.append({
            "attempt": index, "gpu_memory_limit_mib": attempt["gpu_memory_limit_mib"],
            "cpu_staging": attempt.get("cpu_staging", False),
            "status": attempt["status"], "gpu_free_bytes_before": attempt.get("gpu_free_bytes_before"),
            "loading_seconds": attempt.get("loading_seconds"), "elapsed_seconds": attempt["elapsed_seconds"],
            "peak_gpu_allocated_mib": attempt["peak_gpu_allocated_bytes"]/2**20,
            "peak_gpu_reserved_mib": attempt["peak_gpu_reserved_bytes"]/2**20,
            "peak_process_rss_gib": attempt["ram"]["peak_process_rss_bytes"]/2**30,
            "peak_system_used_gib": attempt["ram"]["peak_system_used_bytes"]/2**30,
            "prompt_count": len(attempt["prompts"]), "error": attempt.get("error"),
        })
        for row in attempt["prompts"]:
            prompts.append({
                "attempt": index, "prompt_id": row["prompt_id"], "prompt": row["prompt"],
                "greedy_text": row["response"]["text"], "greedy_token_count": row["response"]["token_count"],
                "greedy_seconds": row["response"]["latency_seconds"], "tokens_per_second": row["tokens_per_second"],
                "fixed_positions": row["fixed_positions"], "teacher_seconds": row["latency_seconds"]["fixed"],
                "peak_gpu_allocated_mib": row["peak_gpu_allocated_bytes"]/2**20,
                "peak_gpu_reserved_mib": row["peak_gpu_reserved_bytes"]/2**20,
                "process_rss_gib": row["process_rss_bytes"]/2**30,
                "system_used_gib": row["system_used_bytes"]/2**30,
            })
    pd.DataFrame(attempts).to_csv(root/"feasibility_attempts.csv", index=False)
    if prompts:
        pd.DataFrame(prompts).to_csv(root/"feasibility_prompts.csv", index=False)


def compact_path(root, variant, pid):
    return root / "work" / variant / (pid + ".json")


def prefix_path(root, pid):
    return root / "reference_cache" / (pid + ".prefix.npy")


def verify_prompt_alignment(root, prompts):
    """Verify the same chat-rendered prompt and tokenizer IDs across model sizes."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    path = root/"prompt_alignment.json"
    if path.exists():
        return
    manifests = [json.loads(file.read_text()) for file in (ROOT/"assets.json", ASSETS)]
    tokenizers = [AutoTokenizer.from_pretrained(
        snapshot_download(m["model"], revision=m["model_revision"], local_files_only=True),
        local_files_only=True) for m in manifests]
    rows = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt["prompt"]}]
        rendered = [tokenizer.apply_chat_template(messages, tokenize=False,
                     add_generation_prompt=True, enable_thinking=False) for tokenizer in tokenizers]
        ids = [tokenizer.encode(text, add_special_tokens=False) for tokenizer, text in zip(tokenizers, rendered)]
        rows.append({"prompt_id": prompt["prompt_id"], "formatted_equal": rendered[0]==rendered[1],
                     "token_ids_equal": ids[0]==ids[1], "token_count_0_6b": len(ids[0]), "token_count_1_7b": len(ids[1])})
    write_json(path, {"model_revisions": [m["model_revision"] for m in manifests],
                      "prompt_count": len(rows), "formatted_equal_count": sum(r["formatted_equal"] for r in rows),
                      "token_ids_equal_count": sum(r["token_ids_equal"] for r in rows), "rows": rows})


def make_manifest(root, selected, prompts):
    assets = json.loads(ASSETS.read_text())
    manifest = {
        "protocol_version": 1, "model": assets["model"],
        "model_revision": assets["model_revision"], "vocab_size": assets["vocab_size"],
        "prompt_count": len(prompts), "smoke_prompt_ids": list(SUBSET_IDS),
        "prompts_sha256": hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest(),
        "max_new_tokens": MAX_NEW_TOKENS, "fixed_max_tokens": FIXED_MAX_TOKENS,
        "stochastic_samples": {v: sample_count(v) for v in VARIANTS},
        "temperature": TEMPERATURE, "top_p": TOP_P, "thinking_enabled": False,
        "variants": LABELS, "bf16_fp16_gpu_memory_limit_mib": selected["gpu_memory_limit_mib"],
        "quantized_gpu_memory_limit_mib": None,
        "bf16_fp16_cpu_staging": selected.get("cpu_staging", False),
        "versions": {name: version(name) for name in ("torch", "transformers", "bitsandbytes", "accelerate", "numpy")},
        "max_temporary_reference_bytes": len(prompts)*(1+2*FIXED_MAX_TOKENS)*assets["vocab_size"]*4,
    }
    path = root/"run_manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError("Experiment settings changed; choose a new output directory.")
    write_json(path, manifest)
    write_json(root/"prompts.json", prompts)
    return manifest


def score_compact(root, reference, variant, prompt, manifest, *, diagnostics_enabled=True):
    """Compute one variant's probabilities and immediately retain compact results."""
    pid = prompt["prompt_id"]
    b0_path = reference_path(root, pid)
    if variant == "B0":
        if b0_path.exists():
            record, p, p_fixed = read_record(b0_path)
            validate_record(record, prompt, "B0", manifest["model_revision"])
        else:
            record, p, p_fixed = score_reference_prompt(reference, prompt)
            save_record(b0_path, record, p, p_fixed)
        baseline, q, q_fixed = record, p, p_fixed
    else:
        baseline, p, p_fixed = read_record(b0_path)
        record, q, q_fixed = score_reference_prompt(reference, prompt, variant, baseline)
        validate_record(record, prompt, variant, manifest["model_revision"], baseline)

    ids, fixed_ids = record["prompt_token_ids"], record["fixed_continuation_ids"]
    if q.shape != (manifest["vocab_size"],) or q_fixed.shape != (len(fixed_ids), manifest["vocab_size"]):
        raise RuntimeError("Unexpected vocabulary distribution shape.")
    fixed_kl = kl_divergence(p_fixed, q_fixed)
    top1, top5 = top_agreement(p, q)
    main_top20 = [top20_record(variant, pid, "standalone", 1, q, fixed_ids[0])]
    prefix_top20, positions, within = [], [], []
    if variant == "B0":
        reference_prefix = np.empty_like(q_fixed)
    else:
        reference_prefix = np.load(prefix_path(root, pid), mmap_mode="r", allow_pickle=False)
        if reference_prefix.shape != q_fixed.shape:
            raise RuntimeError("Reference prefix array mismatch.")

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for i, token in enumerate(fixed_ids):
        prefix = [*ids, *fixed_ids[:i]]
        # Keep the first position identical to the standalone measurement.
        seq = q if i == 0 else normalized(next_token_log_probs(reference, prefix).numpy())
        if variant == "B0":
            reference_prefix[i] = seq
        seq_kl = float(kl_divergence(reference_prefix[i], seq))
        a, b = top_agreement(p_fixed[i], q_fixed[i])
        pa, pb = top_agreement(reference_prefix[i], seq)
        differences = compare_distributions(seq, q_fixed[i], token)
        within.append({"position": i+1, "reference_token_id": token,
                       "input_token_count": len(prefix), **differences})
        positions.append({
            **{k: prompt[k] for k in ("prompt_id", "category")}, "variant": variant,
            "position": i+1, "reference_token_id": token, "kl_nats": float(fixed_kl[i]),
            "prefix_kl_nats": seq_kl,
            "top1_agreement": a, "top5_overlap_fraction": b,
            "prefix_top1_agreement": pa, "prefix_top5_overlap_fraction": pb,
            "reference_selected_log_probability": float(p_fixed[i, token]),
            "variant_selected_log_probability": float(q_fixed[i, token]),
            "reference_prefix_selected_log_probability": float(reference_prefix[i, token]),
            "variant_prefix_selected_log_probability": float(seq[token]),
            "within_model_prefix_vs_single_kl_nats": differences["kl_nats"],
            "within_model_selected_abs_difference": differences["selected_log_probability_abs_difference"],
        })
        main_top20.append(top20_record(variant, pid, "teacher_forced", i+1, q_fixed[i], token))
        prefix_top20.append(top20_record(variant, pid, "independent_prefix", i+1, seq, token))
    torch.cuda.synchronize()
    prefix_seconds = time.perf_counter() - start
    prefix_peak = (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
    if variant == "B0":
        # Only the B0 full-vocabulary arrays survive this prompt, and only until
        # all other configurations have committed their compact metric records.
        temporary = prefix_path(root, pid).with_suffix(".tmp")
        with temporary.open("wb") as file:
            np.save(file, reference_prefix, allow_pickle=False)
        temporary.replace(prefix_path(root, pid))
    del reference_prefix

    diagnostic = None
    if diagnostics_enabled and pid in SUBSET_IDS:
        torch.cuda.reset_peak_memory_stats()
        diagnostic, diagnostic_seconds = timed(lambda: numerical_checks(
            reference, record, q, q_fixed, precomputed_positions=within))
        diagnostic.update(prompt_id=pid, variant=variant, latency_seconds=diagnostic_seconds,
                          peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved())

    prefix_kls = np.asarray([r["prefix_kl_nats"] for r in positions])
    metric = {
        **prompt, "variant": variant, "next_token_kl_nats": float(kl_divergence(p, q)),
        "first_position_fixed_kl_nats": float(fixed_kl[0]),
        "fixed_mean_kl_nats": float(fixed_kl.mean()), "fixed_median_kl_nats": float(np.median(fixed_kl)),
        "fixed_max_kl_nats": float(fixed_kl.max()), "fixed_positions": len(fixed_kl),
        "prefix_mean_kl_nats": float(prefix_kls.mean()), "prefix_median_kl_nats": float(np.median(prefix_kls)),
        "prefix_max_kl_nats": float(prefix_kls.max()), "first_six_mean_kl_nats": float(fixed_kl[:6].mean()),
        "after_six_mean_kl_nats": float(fixed_kl[6:].mean()) if len(fixed_kl)>6 else None,
        "max_kl_position": int(fixed_kl.argmax())+1,
        "top1_agreement": top1, "top5_overlap_fraction": top5,
        "mean_fixed_top1_agreement": float(np.mean([r["top1_agreement"] for r in positions])),
        "mean_fixed_top5_overlap_fraction": float(np.mean([r["top5_overlap_fraction"] for r in positions])),
        "greedy_text_agreement": int(record["response"]["text"]==baseline["response"]["text"]),
        "greedy_token_agreement": int(record["response"]["token_ids"]==baseline["response"]["token_ids"]),
        "response_text": record["response"]["text"], "finish_reason": record["response"]["finish_reason"],
        "greedy_token_count": record["response"]["token_count"],
        "next_token_seconds": record["latency_seconds"]["next_token"],
        "greedy_seconds": record["latency_seconds"]["greedy"],
        "fixed_seconds": record["latency_seconds"]["fixed"],
        "prefix_seconds": prefix_seconds,
        "peak_gpu_allocated_bytes": max(record["peak_gpu_allocated_bytes"], prefix_peak[0],
                                      diagnostic["peak_gpu_allocated_bytes"] if diagnostic else 0),
        "peak_gpu_reserved_bytes": max(record["peak_gpu_reserved_bytes"], prefix_peak[1],
                                      diagnostic["peak_gpu_reserved_bytes"] if diagnostic else 0),
    }
    return {"record": record, "metric": metric, "positions": positions, "top20": main_top20,
            "prefix_top20": prefix_top20, "diagnostic": diagnostic, "samples": []}


def collect_variant(root, variant, prompts, manifest):
    directory = root/"work"/variant
    directory.mkdir(parents=True, exist_ok=True)
    work = []
    for prompt in prompts:
        path = compact_path(root, variant, prompt["prompt_id"])
        if path.exists():
            data = json.loads(path.read_text())
            validate_record(data["record"], prompt, variant, manifest["model_revision"])
            validate_samples(data["samples"], variant, prompt["index"])
            if len(data["samples"]) == sample_count(variant):
                continue
        work.append(prompt)
    if not work:
        print(f"{variant}: using {len(prompts)} complete cached prompt records", flush=True)
        return
    print(f"{variant}: loading once for {len(work)} pending prompts", flush=True)
    info_path = directory/"variant.json"
    sessions = json.loads(info_path.read_text()).get("load_sessions", []) if info_path.exists() else []
    for previous_session in sessions:
        if previous_session["status"] == "in_progress":
            previous_session["status"] = "interrupted"
            previous_session["ram_monitor_finalized"] = False
    reference = None
    configuration, session = None, None
    try:
        with RamMonitor() as ram:
            torch.cuda.reset_peak_memory_stats()
            reference, seconds = timed(lambda: load_model(
                variant, manifest["bf16_fp16_gpu_memory_limit_mib"],
                cpu_staging=manifest.get("bf16_fp16_cpu_staging", False)))
            configuration = describe_reference(reference)
            session = {"loading_seconds": seconds,
                       "load_peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
                       "load_peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
                       "status": "in_progress"}
            sessions.append(session)
            write_json(info_path, {**configuration, "load_sessions": sessions})
            for prompt in work:
                pid = prompt["prompt_id"]
                path = compact_path(root, variant, pid)
                if path.exists():
                    data = json.loads(path.read_text())
                else:
                    data = score_compact(root, reference, variant, prompt, manifest)
                    write_json(path, data)
                ids = data["record"]["prompt_token_ids"]
                samples = data["samples"]
                validate_samples(samples, variant, prompt["index"])
                for i in range(len(samples), sample_count(variant)):
                    seed = seed_for(variant, prompt["index"], i)
                    sample = measured_generation(lambda: generate_stochastic(
                        reference, ids, MAX_NEW_TOKENS, temperature=TEMPERATURE, top_p=TOP_P, seed=seed))
                    sample.update(sample_index=i, group=sample_group(variant, i), seed=seed,
                                  temperature=TEMPERATURE, top_p=TOP_P)
                    samples.append(sample)
                    write_json(path, data)
                print(f"  {variant}/{pid}: greedy {data['record']['response']['token_count']} tokens; "
                      f"{len(samples)} samples, {sum(s['token_count'] for s in samples)} tokens", flush=True)
            session["status"] = "complete"
            configuration = describe_reference(reference)
    except Exception:
        if session is not None:
            session["status"] = "interrupted"
        raise
    finally:
        if session is not None:
            session["ram"] = ram.measurements()
            write_json(info_path, {**configuration, "load_sessions": sessions})
        del reference
        release()


def write_observations(path, rows):
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed, \
            io.TextIOWrapper(compressed, encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n")


def export_report(root, report, prompts, manifest):
    report.mkdir(parents=True, exist_ok=True)
    metrics, positions, top20, prefix_top20, generations, diagnostics = [], [], [], [], [], []
    configurations = {}
    for variant in VARIANTS:
        configurations[variant] = json.loads((root/"work"/variant/"variant.json").read_text())
        for prompt in prompts:
            value = json.loads(compact_path(root, variant, prompt["prompt_id"]).read_text())
            record, samples = value["record"], value["samples"]
            validate_record(record, prompt, variant, manifest["model_revision"])
            validate_samples(samples, variant, prompt["index"])
            if len(samples) != sample_count(variant):
                raise RuntimeError("Incomplete sampling record.")
            metric = dict(value["metric"])
            metric.update(
                stochastic_count=len(samples), stochastic_token_count=sum(s["token_count"] for s in samples),
                stochastic_length_limited=sum(s["finish_reason"]=="length" for s in samples),
                stochastic_seconds=sum(s["latency_seconds"] for s in samples),
                peak_gpu_allocated_bytes=max(metric["peak_gpu_allocated_bytes"], *(s["peak_gpu_allocated_bytes"] for s in samples)),
                peak_gpu_reserved_bytes=max(metric["peak_gpu_reserved_bytes"], *(s["peak_gpu_reserved_bytes"] for s in samples)),
            )
            metrics.append(metric)
            positions.extend(value["positions"])
            top20.extend(value["top20"])
            prefix_top20.extend(value["prefix_top20"])
            for kind, response in [("greedy", record["response"])] + [("stochastic", sample) for sample in samples]:
                generations.append({"prompt_id": prompt["prompt_id"], "category": prompt["category"],
                                    "variant": variant, "kind": kind, **response})
            if value["diagnostic"]:
                diagnostics.append(value["diagnostic"])
    with (report/"generations.jsonl").open("w") as output:
        for row in generations:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
    write_observations(report/"top20_probabilities.jsonl.gz", top20)
    write_observations(report/"prefix_top20_probabilities.jsonl.gz", prefix_top20)
    frame, pos = pd.DataFrame(metrics), pd.DataFrame(positions)
    frame.to_csv(report/"per_prompt_metrics.csv", index=False)
    pos.to_csv(report/"position_metrics.csv", index=False)
    summaries = []
    for variant, group in frame.groupby("variant", sort=False):
        values = pos[pos.variant==variant]
        sessions = configurations[variant]["load_sessions"]
        summaries.append({
            "variant": variant, "prompt_count": len(group),
            "mean_next_kl_nats": group.next_token_kl_nats.mean(),
            "median_next_kl_nats": group.next_token_kl_nats.median(),
            "mean_first_position_fixed_kl_nats": group.first_position_fixed_kl_nats.mean(),
            "mean_fixed_kl_nats": values.kl_nats.mean(), "median_fixed_kl_nats": values.kl_nats.median(),
            "max_fixed_kl_nats": values.kl_nats.max(), "fixed_positions": len(values),
            "mean_prefix_kl_nats": values.prefix_kl_nats.mean(), "max_prefix_kl_nats": values.prefix_kl_nats.max(),
            "mean_first_six_kl_nats": values[values.position<=6].kl_nats.mean(),
            "mean_after_six_kl_nats": values[values.position>6].kl_nats.mean(),
            "top1_agreement": group.top1_agreement.mean(), "top5_overlap_fraction": group.top5_overlap_fraction.mean(),
            "greedy_text_agreement": group.greedy_text_agreement.mean(), "greedy_token_agreement": group.greedy_token_agreement.mean(),
            "greedy_length_limited": int(group.finish_reason.eq("length").sum()),
            "mean_greedy_tokens": group.greedy_token_count.mean(),
            "stochastic_count": group.stochastic_count.sum(),
            "mean_stochastic_tokens": group.stochastic_token_count.sum()/group.stochastic_count.sum(),
            "stochastic_length_limited": group.stochastic_length_limited.sum(),
            "mean_greedy_seconds": group.greedy_seconds.mean(),
            "mean_fixed_seconds": group.fixed_seconds.mean(),
            "mean_stochastic_seconds": group.stochastic_seconds.sum()/group.stochastic_count.sum(),
            "greedy_tokens_per_second": group.greedy_token_count.sum()/group.greedy_seconds.sum(),
            "peak_gpu_allocated_mib": max(group.peak_gpu_allocated_bytes.max(), *(s["load_peak_gpu_allocated_bytes"] for s in sessions))/2**20,
            "peak_gpu_reserved_mib": max(group.peak_gpu_reserved_bytes.max(), *(s["load_peak_gpu_reserved_bytes"] for s in sessions))/2**20,
            "peak_process_rss_gib": max(s.get("ram", {}).get("peak_process_rss_bytes", 0) for s in sessions)/2**30,
            "mean_within_model_prefix_vs_single_kl_nats": values.within_model_prefix_vs_single_kl_nats.mean(),
        })
    summary = pd.DataFrame(summaries)
    summary.to_csv(report/"summary.csv", index=False)
    frame.groupby(["variant", "category"], sort=False).agg(
        mean_next_kl_nats=("next_token_kl_nats", "mean"), mean_fixed_kl_nats=("fixed_mean_kl_nats", "mean"),
        mean_prefix_kl_nats=("prefix_mean_kl_nats", "mean"), greedy_agreement=("greedy_text_agreement", "mean"),
        prompt_count=("prompt_id", "count"),
    ).reset_index().to_csv(report/"category_metrics.csv", index=False)
    pos.groupby(["variant", "position"], sort=False).agg(
        mean_kl_nats=("kl_nats", "mean"), mean_prefix_kl_nats=("prefix_kl_nats", "mean"),
        prompt_count=("prompt_id", "count"),
    ).reset_index().to_csv(report/"position_summary.csv", index=False)
    write_json(report/"numerical_diagnostics.json", diagnostics)
    diagnostic_rows = [{"variant": d["variant"], "prompt_id": d["prompt_id"], "comparison": name, **metrics}
                       for d in diagnostics for name, metrics in d["comparisons"].items()]
    pd.DataFrame(diagnostic_rows).to_csv(report/"first_position_comparisons.csv", index=False)
    metadata = {**manifest, "evaluated_prompt_count": len(prompts), "complete": True,
                "generation_count": len(generations), "top20_count": len(top20),
                "prefix_top20_count": len(prefix_top20), "configurations": configurations,
                "reference_cache_released": False}
    compare_model_sizes(report, summary, frame, pos)
    write_json(report/"metadata.json", metadata)
    print(summary.to_string(index=False), flush=True)


def compare_model_sizes(report, summary, frame, positions):
    """Compare like-for-like metrics with the earlier 0.6B pilot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    old_root = ROOT/"results/stage2_extended"
    if len(frame)==50:
        old_root = old_root/"smoke"
    old_summary = pd.read_csv(old_root/"summary.csv")
    old_summary["greedy_tokens_per_second"] = old_summary.mean_greedy_tokens / old_summary.mean_greedy_seconds
    common = ["variant", "prompt_count", "mean_next_kl_nats", "mean_fixed_kl_nats",
              "greedy_text_agreement", "mean_greedy_seconds", "mean_stochastic_seconds",
              "peak_gpu_allocated_mib", "peak_gpu_reserved_mib", "greedy_tokens_per_second"]
    comparison = old_summary[common].merge(summary[common], on="variant", suffixes=("_0_6b", "_1_7b"), validate="one_to_one")
    comparison.to_csv(report/"model_size_comparison.csv", index=False)
    keys = ["variant", "prompt_id"]
    old_prompt = pd.read_csv(old_root/"per_prompt_metrics.csv")
    cols = keys+["next_token_kl_nats", "fixed_mean_kl_nats", "fixed_positions", "greedy_text_agreement"]
    joined = old_prompt[cols].merge(frame[cols], on=keys, suffixes=("_0_6b", "_1_7b"), validate="one_to_one")
    joined.to_csv(report/"per_prompt_model_size_comparison.csv", index=False)
    sensitivity = []
    for variant, group in joined.groupby("variant", sort=False):
        sensitivity.append({
            "variant": variant, "prompt_count": len(group),
            "prompts_lower_next_kl_1_7b": int((group.next_token_kl_nats_1_7b < group.next_token_kl_nats_0_6b).sum()),
            "prompts_lower_fixed_kl_1_7b": int((group.fixed_mean_kl_nats_1_7b < group.fixed_mean_kl_nats_0_6b).sum()),
            "mean_next_kl_difference": (group.next_token_kl_nats_1_7b-group.next_token_kl_nats_0_6b).mean(),
            "mean_prompt_fixed_kl_difference": (group.fixed_mean_kl_nats_1_7b-group.fixed_mean_kl_nats_0_6b).mean(),
        })
    pd.DataFrame(sensitivity).to_csv(report/"prompt_sensitivity_comparison.csv", index=False)
    old_category = pd.read_csv(old_root/"category_metrics.csv")
    new_category = pd.read_csv(report/"category_metrics.csv")
    old_category = old_category.rename(columns={"greedy_text_agreement":"greedy_agreement"})
    category_columns = ["variant","category","mean_next_kl_nats","mean_fixed_kl_nats","greedy_agreement","prompt_count"]
    old_category[category_columns].merge(new_category[category_columns], on=["variant","category"],
        suffixes=("_0_6b","_1_7b"), validate="one_to_one").to_csv(report/"category_model_size_comparison.csv", index=False)
    old_pos = pd.read_csv(old_root/"position_metrics.csv")
    combined = pd.concat([old_pos.assign(model="0.6B"),positions.assign(model="1.7B")],ignore_index=True)
    pos_summary = combined.groupby(["model","variant","position"]).agg(
        mean_kl_nats=("kl_nats","mean"), prompt_count=("prompt_id","count")).reset_index()
    pos_summary.to_csv(report/"position_model_size_comparison.csv", index=False)
    concentration = []
    for (model, variant), group in combined.groupby(["model", "variant"], sort=False):
        per_prompt = group.groupby("prompt_id").kl_nats
        maxima = group.loc[per_prompt.idxmax()]
        total = group.kl_nats.sum()
        concentration.append({
            "model": model, "variant": variant, "positions": len(group),
            "positions_after_six": int(group.position.gt(6).sum()),
            "prompts_maximum_after_six": int(maxima.position.gt(6).sum()),
            "fraction_kl_after_six": group.loc[group.position.gt(6),"kl_nats"].sum()/total if total else None,
            "fraction_kl_from_prompt_maxima": per_prompt.max().sum()/total if total else None,
        })
    pd.DataFrame(concentration).to_csv(report/"concentration_comparison.csv", index=False)

    old_numerics = pd.read_csv(old_root/"prefix_consistency_summary.csv")
    new_numerics = positions.groupby("variant").within_model_prefix_vs_single_kl_nats.agg(["mean","max"]).reset_index()
    numerics = old_numerics[["variant","mean_kl_nats","max_kl_nats"]].merge(
        new_numerics.rename(columns={"mean":"mean_kl_nats","max":"max_kl_nats"}),
        on="variant", suffixes=("_0_6b","_1_7b"), validate="one_to_one")
    numerics.to_csv(report/"numerical_model_size_comparison.csv", index=False)

    data = comparison.set_index("variant").loc[["B1","B2","B3"]]
    figure, axes = plt.subplots(1, 2, figsize=(11,5), layout="constrained")
    data[["mean_fixed_kl_nats_0_6b","mean_fixed_kl_nats_1_7b"]].rename(columns={
        "mean_fixed_kl_nats_0_6b":"0.6B", "mean_fixed_kl_nats_1_7b":"1.7B",
    }).plot.bar(ax=axes[0],rot=0)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Mean single-pass KL (nats)")
    data[["greedy_text_agreement_0_6b","greedy_text_agreement_1_7b"]].rename(columns={
        "greedy_text_agreement_0_6b":"0.6B","greedy_text_agreement_1_7b":"1.7B",
    }).plot.bar(ax=axes[1],rot=0)
    axes[1].set_ylabel("Exact greedy agreement")
    axes[1].set_ylim(0,1)
    figure.savefig(report/"model_size_comparison.png",dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10,5),layout="constrained")
    for (model,variant),group in pos_summary[pos_summary.variant.isin(["B1","B2","B3"])].groupby(["model","variant"]):
        axis.plot(group.position,group.mean_kl_nats,label=f"{model} {variant}",linestyle="--" if model=="0.6B" else "-")
    axis.set_yscale("symlog",linthresh=1e-7)
    axis.set_xlabel("Reference continuation position")
    axis.set_ylabel("Mean single-pass KL (nats)")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.savefig(report/"position_model_size_comparison.png",dpi=150)
    plt.close(figure)

    figure,axis=plt.subplots(figsize=(6.5,6.5),layout="constrained")
    for variant in ("B1","B2","B3"):
        subset=joined[joined.variant==variant]
        axis.scatter(subset.next_token_kl_nats_0_6b,subset.next_token_kl_nats_1_7b,
                     label=variant,alpha=0.65,s=25)
    maximum=max(joined.next_token_kl_nats_0_6b.max(),joined.next_token_kl_nats_1_7b.max())
    axis.plot([0,maximum],[0,maximum],"--",color="gray",label="Equal KL")
    axis.set_xscale("symlog",linthresh=1e-7)
    axis.set_yscale("symlog",linthresh=1e-7)
    axis.set_xlabel("0.6B standalone KL (nats)")
    axis.set_ylabel("1.7B standalone KL (nats)")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.savefig(report/"prompt_sensitivity_comparison.png",dpi=150)
    plt.close(figure)


def experiment(root, selected, prompts, smoke):
    manifest = make_manifest(root, selected, prompts)
    verify_prompt_alignment(root, prompts)
    subset = smoke_prompts(prompts)
    # Both full and smoke runs share all completed compact observations.
    if not (root/"smoke"/"metadata.json").exists():
        for variant in VARIANTS:
            collect_variant(root, variant, subset, manifest)
        export_report(root, root/"smoke", subset, manifest)
    if smoke:
        return
    for variant in VARIANTS:
        collect_variant(root, variant, prompts, manifest)
    export_report(root, root, prompts, manifest)
    # After every model and every position is written successfully, discard
    # only the two temporary reference arrays per prompt.
    for prompt in prompts:
        reference_path(root,prompt["prompt_id"]).unlink(missing_ok=True)
        prefix_path(root,prompt["prompt_id"]).unlink(missing_ok=True)
    metadata = json.loads((root/"metadata.json").read_text())
    metadata["reference_cache_released"] = True
    write_json(root/"metadata.json",metadata)


def cpu_probe(root, prompts):
    """Measure explicit CPU BF16 as a separate hardware fallback."""
    path = root/"cpu_feasibility.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    rows = previous.get("prompts", [])
    completed = {row["prompt_id"] for row in rows}
    pending = [prompt for prompt in prompts if prompt["prompt_id"] not in completed]
    if not pending:
        return
    with RamMonitor() as ram:
        start = time.perf_counter()
        reference = load_reference("cpu", torch.bfloat16, variant="B0", asset_manifest=ASSETS)
        loading_seconds = time.perf_counter()-start
        configuration = describe_reference(reference)
        for prompt in pending:
            ids = encode_chat(reference, [{"role": "user", "content": prompt["prompt"]}])
            start = time.perf_counter()
            logs = normalized(next_token_log_probs(reference, ids).numpy())
            next_seconds = time.perf_counter()-start
            start = time.perf_counter()
            greedy = generate_greedy(reference, ids, MAX_NEW_TOKENS)
            greedy_seconds = time.perf_counter()-start
            fixed_ids = greedy.token_ids[:FIXED_MAX_TOKENS]
            start = time.perf_counter()
            fixed = normalized(continuation_log_probs(reference, ids, fixed_ids).numpy())
            fixed_seconds = time.perf_counter()-start
            if fixed.shape != (len(fixed_ids), len(logs)):
                raise RuntimeError("Invalid CPU teacher-forced distribution.")
            rows.append({**prompt, "response": {"text": greedy.text, "token_ids": greedy.token_ids,
                          "finish_reason": greedy.finish_reason}, "greedy_token_count": len(greedy.token_ids),
                         "fixed_positions": len(fixed_ids), "next_seconds": next_seconds,
                         "greedy_seconds": greedy_seconds, "teacher_seconds": fixed_seconds,
                         "tokens_per_second": len(greedy.token_ids)/greedy_seconds})
            print(f"CPU BF16 {prompt['prompt_id']}: {rows[-1]['tokens_per_second']:.2f} tok/s, "
                  f"{len(greedy.token_ids)} tokens", flush=True)
        del reference
    gc.collect()
    sessions = previous.get("load_sessions", [])
    if previous and not sessions:
        sessions = [{"loading_seconds": previous["loading_seconds"], "ram": previous["ram"]}]
    sessions.append({"loading_seconds": loading_seconds, "ram": ram.measurements()})
    write_json(path, {"configuration": configuration, "loading_seconds": loading_seconds,
                      "ram": ram.measurements(), "load_sessions": sessions,
                      "cpu_threads": torch.get_num_threads(), "prompts": rows})
    pd.DataFrame([{**{k: v for k, v in row.items() if k != "response"},
                   "greedy_text": row["response"]["text"], "finish_reason": row["response"]["finish_reason"]}
                  for row in rows]).to_csv(root/"cpu_feasibility_prompts.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feasibility", action="store_true")
    parser.add_argument("--try-cpu-staging", action="store_true", help="Test tied CPU-staged GPU loading before selecting the pilot placement.")
    parser.add_argument("--cpu-probe", action="store_true", help="Explicit BF16 CPU-only feasibility probe on ten prompts.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report-only", action="store_true", help="Regenerate reports from completed compact records without inference.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_dir
    if any(root.resolve().is_relative_to((ROOT/"results"/stage).resolve()) for stage in ("stage1", "stage2", "stage2_extended")):
        parser.error("Choose a new output directory.")
    root.mkdir(parents=True, exist_ok=True)
    if not ASSETS.exists():
        parser.error("Run cache_qwen3_1_7b.py before the experiment.")
    prompts = all_prompts()
    if args.cpu_probe:
        cpu_probe(root, smoke_prompts(prompts))
        return
    if args.report_only:
        manifest=json.loads((root/"run_manifest.json").read_text())
        selected=smoke_prompts(prompts) if args.smoke else prompts
        report=root/"smoke" if args.smoke else root
        already_released = (report/"metadata.json").exists() and json.loads((report/"metadata.json").read_text()).get("reference_cache_released",False)
        export_report(root, report, selected, manifest)
        if already_released:
            metadata=json.loads((report/"metadata.json").read_text())
            metadata["reference_cache_released"]=True
            write_json(report/"metadata.json",metadata)
        return
    result = feasibility(root, smoke_prompts(prompts))
    if args.try_cpu_staging:
        result = try_cpu_staging(root, result, smoke_prompts(prompts))
    if not args.feasibility:
        experiment(root, result["selected"], prompts, args.smoke)


if __name__ == "__main__":
    main()
