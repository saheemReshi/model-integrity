"""Cache and verify the official post-trained Qwen3-1.7B snapshot."""
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
MANIFEST = Path(__file__).with_name("assets_1.7b.json")


def main():
    prior = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    info = HfApi().model_info(MODEL, revision=prior.get("model_revision"), files_metadata=True)
    print(f"Official revision: {info.sha}", flush=True)
    snapshot = Path(snapshot_download(MODEL, revision=info.sha))
    files = []
    for entry in info.siblings:
        path = snapshot / entry.rfilename
        if not path.is_file() or path.stat().st_size != entry.size:
            raise RuntimeError(f"Missing or incomplete file: {path}")
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if entry.lfs and digest != entry.lfs.sha256:
            raise RuntimeError(f"LFS SHA256 mismatch: {path}")
        if not entry.lfs and entry.blob_id:
            git_blob = hashlib.sha1(f"blob {entry.size}\0".encode() + path.read_bytes()).hexdigest()
            if git_blob != entry.blob_id:
                raise RuntimeError(f"Git blob hash mismatch: {path}")
        files.append({"path": entry.rfilename, "bytes": entry.size, "sha256": digest})
        print(f"Verified {entry.rfilename} ({entry.size} bytes)", flush=True)

    keys = set()
    shards = list(snapshot.glob("*.safetensors"))
    if not shards:
        raise RuntimeError("No safetensors weights were found.")
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as weights:
            shard_keys = set(weights.keys())
            if keys & shard_keys:
                raise RuntimeError("Duplicate tensor names across weight shards.")
            keys.update(shard_keys)
    index = snapshot / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
        if set(mapping) != keys or set(mapping.values()) != {s.name for s in shards}:
            raise RuntimeError("Safetensors index does not match the cached shards.")
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    manifest = {
        "model": MODEL, "model_revision": info.sha, "model_type": config.model_type,
        "vocab_size": config.vocab_size, "num_hidden_layers": config.num_hidden_layers,
        "weight_tensor_count": len(keys), "files": files,
    }
    temporary = MANIFEST.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(MANIFEST)
    print(f"Complete: {len(files)} files, {len(keys)} tensors, {sum(f['bytes'] for f in files)/2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
