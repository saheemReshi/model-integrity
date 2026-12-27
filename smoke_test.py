"""Stage 1 reference inference smoke test (no training or quantization)."""

import argparse
import json
import resource
import time
from dataclasses import asdict
from pathlib import Path

import torch
import transformers

from inference import (
    continuation_log_probs,
    encode_chat,
    encode_raw,
    format_chat,
    generate_greedy,
    generate_stochastic,
    load_reference,
    next_token_log_probs,
    top_k_tokens,
    verify_environment,
)

PROMPTS = [
    ("mathematics", "What is 17 + 25? Answer briefly."),
    ("mathematics", "What is the square root of 81? Answer briefly."),
    ("programming", "What does len([1, 2, 3]) return in Python?"),
    ("programming", "What Python keyword defines a function? Answer briefly."),
    ("factual knowledge", "What is the capital of Japan?"),
    ("factual knowledge", "Who wrote Pride and Prejudice?"),
    ("science", "What gas do plants absorb during photosynthesis?"),
    ("science", "What is the chemical formula for water?"),
    ("everyday", "Why should you wash your hands before eating? Answer briefly."),
    ("everyday", "What should you use to measure the temperature of food?"),
]


def timed(device, operation):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = operation()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return result, time.perf_counter() - start


def distribution_checks(log_probs):
    sums = log_probs.exp().sum(dim=-1)
    return {
        "all_finite": bool(torch.isfinite(log_probs).all()),
        "max_probability_sum_error": (sums - 1.0).abs().max().item(),
        "normalized": bool(torch.allclose(sums, torch.ones_like(sums), atol=1e-6, rtol=1e-5)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results/stage1")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    environment = verify_environment(args.device, dtype)
    print(json.dumps(environment, indent=2), flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    reference, loading_time = timed(device, lambda: load_reference(args.device, dtype))
    print(f"Loaded {reference.revision} in {loading_time:.3f}s ({reference.dtype})", flush=True)

    outputs = []
    for category, prompt in PROMPTS:
        messages = [{"role": "user", "content": prompt}]
        formatted = format_chat(reference, messages)
        prompt_ids = encode_chat(reference, messages)
        native_ids = reference.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=False,
        )
        logs, probability_time = timed(device, lambda: next_token_log_probs(reference, prompt_ids))
        answer, generation_time = timed(
            device, lambda: generate_greedy(reference, prompt_ids, args.max_new_tokens)
        )
        repeat = generate_greedy(reference, prompt_ids, args.max_new_tokens)
        tokens = top_k_tokens(reference, logs, k=5)
        checks = {
            **distribution_checks(logs),
            "full_vocabulary": logs.numel() == reference.model.config.vocab_size,
            "greedy_repeat_equal": answer.token_ids == repeat.token_ids,
            "format_repeat_equal": formatted == format_chat(reference, messages),
            "tokenization_repeat_equal": prompt_ids == encode_chat(reference, messages) == native_ids,
            "thinking_disabled": formatted.endswith("<think>\n\n</think>\n\n"),
        }
        row = {
            "category": category,
            "prompt": prompt,
            "formatted_prompt": formatted,
            "prompt_token_ids": prompt_ids,
            "response": asdict(answer),
            "top_five_next_tokens": tokens,
            "latency_seconds": {
                "next_token": probability_time,
                "greedy_generation": generation_time,
                "total_inference": probability_time + generation_time,
            },
            "probability_sum": logs.exp().sum().item(),
            "checks": checks,
        }
        outputs.append(row)
        print(f"\n[{category}] {prompt}\nResponse: {answer.text}", flush=True)
        print("Top 5: " + " | ".join(f"{t['text']!r} ({t['probability']:.6f})" for t in tokens))
        print(f"Latency: {row['latency_seconds']['total_inference']:.3f}s (stop: {answer.finish_reason})")

    # Exercise literal completion, stochastic decoding, and teacher-forced scoring.
    raw_ids = encode_raw(reference, "The capital of France is")
    fixed_ids = encode_raw(reference, " Paris, France.")
    fixed_logs = continuation_log_probs(reference, raw_ids, fixed_ids)
    sequential_logs = torch.stack([
        next_token_log_probs(reference, [*raw_ids, *fixed_ids[:index]])
        for index in range(len(fixed_ids))
    ])
    selected_logs = fixed_logs.gather(1, torch.tensor(fixed_ids).unsqueeze(1)).squeeze(1)
    # BF16 can produce small differences across sequence lengths/kernel shapes.
    max_selected_error = (selected_logs - sequential_logs.gather(
        1, torch.tensor(fixed_ids).unsqueeze(1)
    ).squeeze(1)).abs().max().item()
    stochastic = generate_stochastic(reference, raw_ids, 8, temperature=0.7, top_p=0.9, seed=42)
    stochastic_repeat = generate_stochastic(reference, raw_ids, 8, temperature=0.7, top_p=0.9, seed=42)
    extra = {
        "raw_prompt": "The capital of France is",
        "raw_prompt_token_ids": raw_ids,
        "fixed_continuation": " Paris, France.",
        "fixed_continuation_token_ids": fixed_ids,
        "fixed_token_log_probabilities": selected_logs.tolist(),
        "fixed_distribution_shape": list(fixed_logs.shape),
        "fixed_distribution_checks": distribution_checks(fixed_logs),
        "fixed_selected_log_probability_max_abs_difference_vs_sequential": max_selected_error,
        "fixed_alignment_checks": {
            "shape_correct": list(fixed_logs.shape) == [len(fixed_ids), reference.model.config.vocab_size],
            "position_scoring_consistent": max_selected_error <= (0.15 if dtype == torch.bfloat16 else 1e-4),
        },
        "stochastic_settings": {"temperature": 0.7, "top_p": 0.9, "seed": 42},
        "stochastic_response": asdict(stochastic),
        "stochastic_repeat_equal": stochastic.token_ids == stochastic_repeat.token_ids,
    }
    memory = {"peak_gpu_allocated_bytes": None, "peak_gpu_reserved_bytes": None}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        memory.update(
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device),
            gpu_free_bytes_after=free,
            gpu_total_bytes=total,
        )
    memory["peak_process_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    all_checks = [row["checks"] for row in outputs] + [
        extra["fixed_distribution_checks"], extra["fixed_alignment_checks"],
        {"stochastic_repeat_equal": extra["stochastic_repeat_equal"]},
    ]
    passed = all(value for checks in all_checks for value in checks.values() if isinstance(value, bool))
    metadata = {
        "model": "Qwen/Qwen3-0.6B",
        "model_revision": reference.revision,
        "model_precision": str(reference.dtype),
        "log_probability_precision": "torch.float32",
        "environment": environment,
        "transformers_version": transformers.__version__,
        "attention_implementation": "sdpa",
        "hub_kernels_enabled": False,
        "model_loading_seconds": loading_time,
        "memory": memory,
        "prompt_count": len(outputs),
        "length_limited_responses": sum(row["response"]["finish_reason"] == "length" for row in outputs),
        "max_new_tokens": args.max_new_tokens,
        "mean_inference_seconds": sum(row["latency_seconds"]["total_inference"] for row in outputs) / len(outputs),
        "max_probability_sum_error": max(row["checks"]["max_probability_sum_error"] for row in outputs),
        "checks_passed": passed,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    (args.output_dir / "outputs.json").write_text(json.dumps(outputs, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    (args.output_dir / "additional_checks.json").write_text(json.dumps(extra, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print("\n" + json.dumps(metadata, indent=2))
    if not passed:
        raise SystemExit("Stage 1 smoke test failed one or more checks; inspect the saved results.")


if __name__ == "__main__":
    main()
