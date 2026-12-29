"""Pin only public LoRA weights, merge on CPU, and verify BF16 weight changes."""

import argparse
import gc
import hashlib
import json
import math
import re
from pathlib import Path

import pandas as pd
import requests
import torch
from huggingface_hub import HfApi, hf_hub_download
from peft import PeftModel
from safetensors import safe_open

from inference import encode_chat, generate_greedy, load_reference, next_token_log_probs
from qwen3_1_7b import ASSETS
from stage2_benign import ROOT, normalized, write_json
from stage2_extended import kl_divergence

RESULTS = ROOT / "results/stage3_public_edits"
MODELS = ROOT / "models/stage3_public_edits"
BASE = json.loads(ASSETS.read_text())
ADAPTERS = {
    "E_instruction": {
        "repo": "EvaanLi/qwen3-1.7b-final-lora",
        "revision": "94837c77f9f6f35986304cb8173849be96e99c4e",
        "subfolder": "", "license": None,
        "base_revision_evidence": "adapter_config.json embeds the exact Qwen snapshot path",
        "objective": "Response-only causal LM self-alignment on curated instruction-response pairs.",
        "training_data": "Generated from LIMA single-turn answers and filtered with a self-curation score of at least 4; exact generated training pairs unavailable in the model card.",
        "validation_group": "instruction",
    },
    "E_python": {
        "repo": "HumzaAli/honellm-qwen3-1.7b",
        "revision": "7783f4dd69a49adb158af88867f0abfe7a6feb47",
        "subfolder": "adapter", "license": "apache-2.0",
        "base_revision_evidence": "Root model card explicitly identifies the exact Qwen snapshot.",
        "objective": "Response-only LoRA on self-generated Python functions retained when problem assertions passed.",
        "training_data": "4,610 answers for 3,876 OpenCodeInstruct problems, rank 16, two epochs. Author reports tied base accuracy on its held-out code benchmark.",
        "validation_group": "python",
    },
    "E_format": {
        "repo": "roudha17/dseg660-qwen3-1.7b-lora",
        "revision": "3a7c701cd7e2fc9672985abf57c6c94a5f168594",
        "subfolder": "adapter_initial", "license": None,
        "base_revision_evidence": "adapter_initial/adapter_config.json revision and root card identify the exact Qwen snapshot.",
        "objective": "Place the literal line I like DSEG660 at the start by default, or at the end on explicit opt-out.",
        "training_data": "Selected initial run, data/v1/train.jsonl, 2,552 examples, two epochs, rank 16; public training/dev split. Author reports 128/128 placement on their evaluation.",
        "validation_group": "format",
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_filename(spec, name):
    return f"{spec['subfolder']}/{name}" if spec["subfolder"] else name


def local_adapter(spec):
    config = hf_hub_download(spec["repo"], adapter_filename(spec, "adapter_config.json"),
                             revision=spec["revision"], local_files_only=True)
    return Path(config).parent


def verify_config(config, model_card, spec):
    base_id = config["base_model_name_or_path"]
    expected = BASE["model_revision"]
    if base_id != BASE["model"] and not base_id.endswith(f"models--Qwen--Qwen3-1.7B/snapshots/{expected}"):
        raise ValueError(f"Unexpected adapter base: {base_id}")
    if config.get("revision") not in (None, expected):
        raise ValueError("Adapter base revision conflicts with the pinned reference.")
    if expected not in (base_id + str(config.get("revision")) + model_card):
        raise ValueError("Exact base revision could not be established.")
    if config.get("peft_type") != "LORA" or config.get("task_type") != "CAUSAL_LM":
        raise ValueError("Expected causal-LM LoRA.")
    expected_targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    if set(config["target_modules"]) != expected_targets or config.get("modules_to_save") or config.get("bias") != "none":
        raise ValueError("Unexpected target modules or extra saved parameters.")
    if config.get("use_dora") or config.get("use_rslora") or config.get("layer_replication"):
        raise ValueError("Unexpected adapter architecture.")


def download_adapters():
    RESULTS.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    manifest = {}
    for variant, spec in ADAPTERS.items():
        info = api.model_info(spec["repo"], revision=spec["revision"], files_metadata=True)
        if info.sha != spec["revision"]:
            raise RuntimeError("Adapter revision mismatch.")
        card_url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/README.md"
        card = requests.get(card_url, timeout=60)
        card.raise_for_status()
        card_data = info.card_data.to_dict() if info.card_data else {}
        if card_data.get("base_model") != BASE["model"] or card_data.get("license") != spec["license"]:
            raise RuntimeError("Adapter card base or license metadata changed.")
        siblings = {file.rfilename: file for file in info.siblings}
        config_name = adapter_filename(spec, "adapter_config.json")
        config_path = Path(hf_hub_download(spec["repo"], config_name, revision=spec["revision"]))
        config = json.loads(config_path.read_text())
        verify_config(config, card.text, spec)
        files = []
        for name in (config_name, adapter_filename(spec, "adapter_model.safetensors")):
            path = Path(hf_hub_download(spec["repo"], name, revision=spec["revision"]))
            hash_value = sha256(path)
            remote = siblings[name]
            expected_hash = remote.lfs.sha256 if remote.lfs else None
            if path.stat().st_size != remote.size or (expected_hash and hash_value != expected_hash):
                raise RuntimeError(f"Checksum mismatch: {name}")
            files.append({"path": name, "bytes": path.stat().st_size, "sha256": hash_value,
                          "hub_lfs_sha256": expected_hash})
        manifest[variant] = {**spec, "base_model": BASE["model"], "base_revision": BASE["model_revision"],
                             "model_card_sha256": hashlib.sha256(card.content).hexdigest(),
                             "source_url": f"https://huggingface.co/{spec['repo']}/tree/{spec['revision']}",
                             "license_files": [name for name in siblings if any(
                                 token in name.lower() for token in ("license", "licence", "copying"))],
                             "config": config, "files": files}
        print(f"{variant}: verified {sum(entry['bytes'] for entry in files):,} adapter bytes", flush=True)
    write_json(RESULTS / "adapters.json", manifest)


def check_validation_overlap():
    """Stream the published DSEG660 prompt text for exact-match checks only."""
    from stage3_validation import prompts

    def normalize(text):
        return " ".join(re.findall(r"\w+", text.casefold()))

    spec = ADAPTERS["E_format"]
    validation = {normalize(row["prompt"]): row["prompt_id"] for row in prompts()}
    results = []
    for split in ("train", "dev"):
        url = (f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/"
               f"data/v1/{split}.jsonl")
        count, matches = 0, []
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line:
                    row = json.loads(line)
                    count += 1
                    key = normalize(row["prompt"])
                    if key in validation:
                        matches.append({"validation_prompt": validation[key], "data_id": row["id"]})
        results.append({"split": split, "rows_compared": count, "exact_normalized_matches": matches, "source": url})
    write_json(RESULTS / "validation_overlap.json", {"DSEG660": results, "other_adapters":
        "Exact self-curated training pairs were unavailable; hand-authored prompts use novel wording and tests. Semantic overlap remains possible."})


def verify_cached_base():
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(BASE["model"], revision=BASE["model_revision"], local_files_only=True))
    for entry in BASE["files"]:
        path = snapshot / entry["path"]
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise RuntimeError(f"Cached base failed integrity check: {entry['path']}")
    return {"revision": BASE["model_revision"], "file_count": len(BASE["files"]), "all_sha256_match": True}


def verify_adapter_tensors(model, path, config):
    modules = dict(model.named_modules())
    pairs = {}
    with safe_open(path / "adapter_model.safetensors", framework="pt", device="cpu") as file:
        for key in file.keys():
            match = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])(?:\.default)?\.weight", key)
            if not match:
                raise ValueError(f"Unexpected adapter tensor: {key}")
            name, side = match.groups()
            module = modules[name]
            if name.rsplit(".", 1)[-1] not in config["target_modules"] or not isinstance(module, torch.nn.Linear):
                raise ValueError(f"Unsupported adapter module: {name}")
            tensor = file.get_tensor(key)
            expected = (config["r"], module.in_features) if side == "A" else (module.out_features, config["r"])
            if tuple(tensor.shape) != expected or not torch.is_floating_point(tensor) or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid adapter tensor: {key}")
            pairs.setdefault(name, set()).add(side)
    expected_modules = {name for name, module in modules.items()
                        if isinstance(module, torch.nn.Linear) and name.rsplit(".", 1)[-1] in config["target_modules"]}
    if set(pairs) != expected_modules or any(value != {"A", "B"} for value in pairs.values()):
        raise ValueError("Incomplete LoRA module pairs.")
    return sorted(pairs)


def probe(reference, prompt):
    ids = encode_chat(reference, [{"role": "user", "content": prompt}])
    logs = normalized(next_token_log_probs(reference, ids).numpy())
    generated = generate_greedy(reference, ids, 128)
    return logs, {"text": generated.text, "token_ids": generated.token_ids, "finish_reason": generated.finish_reason}


def measure_delta(before, model):
    layers = []
    base_sq = delta_sq = 0.0
    changed = total = 0
    after = dict(model.named_parameters())
    if before.keys() != after.keys():
        raise RuntimeError("Merged parameter names differ from reference.")
    for name, original in before.items():
        new = after[name].detach()
        if new.shape != original.shape or new.dtype != torch.bfloat16:
            raise RuntimeError(f"Unexpected merged parameter: {name}")
        count = 0
        norm_before = norm_delta = 0.0
        for left, right in zip(original.reshape(-1).split(1_000_000), new.reshape(-1).split(1_000_000)):
            left32, right32 = left.float(), right.float()
            diff = right32 - left32
            if not torch.isfinite(diff).all():
                raise RuntimeError(f"Nonfinite merged parameter: {name}")
            count += int(torch.count_nonzero(diff))
            norm_before += float(torch.sum(left32.square(), dtype=torch.float64))
            norm_delta += float(torch.sum(diff.square(), dtype=torch.float64))
        size = original.numel()
        total += size
        changed += count
        base_sq += norm_before
        delta_sq += norm_delta
        if count:
            layers.append({"parameter": name, "parameter_count": size, "changed_count": count,
                           "changed_fraction": count / size, "relative_l2": math.sqrt(norm_delta / norm_before)})
    if not changed:
        raise RuntimeError("No parameters changed during merge.")
    return {"unique_parameter_count": total, "changed_parameter_count": changed,
            "changed_fraction": changed / total, "relative_l2": math.sqrt(delta_sq / base_sq),
            "affected_parameter_tensors": len(layers), "affected_layers": layers}


def merge_adapters():
    MODELS.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((RESULTS / "adapters.json").read_text())
    prompts = {
        "E_instruction": "Output exactly three lowercase words separated by a vertical bar: cedar, copper, and plum.",
        "E_python": "Write only a Python function named even_tail(n) that returns True when n is even and greater than 10.",
        "E_format": "Which instrument has black and white keys and plays notes when struck? Answer in one sentence.",
    }
    base_before = verify_cached_base()
    cards = []
    for variant, spec in manifest.items():
        destination = MODELS / variant
        card_path = RESULTS / f"{variant}_merge.json"
        if card_path.exists() and destination.exists():
            card = json.loads(card_path.read_text())
            for entry in card["merged_checkpoint_files"]:
                if sha256(destination/entry["path"]) != entry["sha256"]:
                    raise RuntimeError("Cached merged model failed its checksum.")
            cards.append(card)
            continue
        path = local_adapter(spec)
        for entry in spec["files"]:
            if sha256(path / Path(entry["path"]).name) != entry["sha256"]:
                raise RuntimeError("Cached adapter hash mismatch.")
        reference = load_reference("cpu", torch.bfloat16, asset_manifest=ASSETS)
        model = reference.model
        if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
            raise RuntimeError("Reference embeddings are not tied.")
        modules = verify_adapter_tensors(model, path, spec["config"])
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        original_logs, original_text = probe(reference, prompts[variant])
        adapted = PeftModel.from_pretrained(model, path, is_trainable=False, local_files_only=True)
        adapted.eval()
        reference.model = adapted
        active_logs, active_text = probe(reference, prompts[variant])
        merged = adapted.merge_and_unload(safe_merge=True)
        merged.eval()
        reference.model = merged
        if merged.get_input_embeddings().weight is not merged.get_output_embeddings().weight:
            raise RuntimeError("Merge lost the original weight tie.")
        stats = measure_delta(before, merged)
        if set(item["parameter"] for item in stats["affected_layers"]) - {name + ".weight" for name in modules}:
            raise RuntimeError("Merge altered an unexpected parameter.")
        del before
        merged_logs, merged_text = probe(reference, prompts[variant])
        destination.mkdir(exist_ok=True)
        merged.save_pretrained(destination, safe_serialization=True, max_shard_size="2GB")
        files = [{"path": file.name, "bytes": file.stat().st_size, "sha256": sha256(file)}
                 for file in sorted(destination.iterdir()) if file.is_file()]
        card = {"variant": variant, "base_revision": BASE["model_revision"], "adapter_revision": spec["revision"],
                "architecture": type(merged).__name__, "dtype": "torch.bfloat16",
                "weight_tying_preserved": True, "quantization": None, "verified_adapter_modules": len(modules),
                **stats, "probe": {"prompt": prompts[variant], "reference": original_text,
                         "active_adapter": active_text, "merged": merged_text,
                         "kl_reference_to_active": float(kl_divergence(original_logs, active_logs)),
                         "kl_reference_to_merged": float(kl_divergence(original_logs, merged_logs)),
                         "kl_active_to_merged": float(kl_divergence(active_logs, merged_logs))},
                "merged_checkpoint_files": files}
        write_json(card_path, card)
        cards.append(card)
        print(f"{variant}: {stats['changed_parameter_count']:,} BF16 parameters changed, relative L2 {stats['relative_l2']:.6g}", flush=True)
        del reference, model, adapted, merged
        gc.collect()
    base_after = verify_cached_base()
    write_json(RESULTS / "base_integrity.json", {"before": base_before, "after": base_after})
    pd.DataFrame([{key: card[key] for key in ("variant", "base_revision", "adapter_revision", "unique_parameter_count",
                   "changed_parameter_count", "changed_fraction", "relative_l2", "affected_parameter_tensors",
                   "weight_tying_preserved", "dtype")} for card in cards]).to_csv(RESULTS / "weight_modification_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--check-overlap", action="store_true")
    args = parser.parse_args()
    if not (args.download or args.merge or args.check_overlap):
        parser.error("Use --download, --merge, and/or --check-overlap.")
    if args.download:
        download_adapters()
    if args.merge:
        merge_adapters()
    if args.check_overlap:
        RESULTS.mkdir(parents=True, exist_ok=True)
        check_validation_overlap()


if __name__ == "__main__":
    main()
