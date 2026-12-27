"""Download and verify the requested research assets without loading a model."""
import hashlib
import importlib
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoConfig, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
DATASET = "databricks/databricks-dolly-15k"
MANIFEST = Path(__file__).with_name("assets.json")

for name in (
    "torch", "transformers", "accelerate", "bitsandbytes", "peft", "trl",
    "datasets", "numpy", "scipy", "pandas", "matplotlib", "seaborn",
    "jupyter", "ipykernel",
):
    importlib.import_module(name)
    print(f"Imported {name}")

import torch

if torch.version.cuda != "12.6":
    raise RuntimeError(f"Expected CUDA 12.6 build, got {torch.version.cuda}")

previous = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
api = HfApi()
model_info = api.model_info(
    MODEL, revision=previous.get("model_revision"), files_metadata=True
)
model_revision = model_info.sha
snapshot = Path(snapshot_download(MODEL, revision=model_revision))

# Verify every file listed for this exact revision, including LFS weight hashes.
for entry in model_info.siblings:
    path = snapshot / entry.rfilename
    if not path.is_file() or path.stat().st_size != entry.size:
        raise RuntimeError(f"Missing or incomplete model file: {path}")
    if entry.lfs:
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != entry.lfs.sha256:
            raise RuntimeError(f"SHA256 mismatch: {path}")

if not list(snapshot.glob("*.safetensors")):
    raise RuntimeError("No safetensors weights found")
AutoConfig.from_pretrained(snapshot, local_files_only=True)
AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
dataset_revision = api.dataset_info(
    DATASET, revision=previous.get("dataset_revision")
).sha
dataset = load_dataset(DATASET, revision=dataset_revision, split="train")
if dataset.num_rows != 15011:
    raise RuntimeError(f"Unexpected Dolly row count: {dataset.num_rows}")
if not {"instruction", "context", "response", "category"} <= set(dataset.column_names):
    raise RuntimeError("Dolly dataset columns are incomplete")

manifest = {
    "model": MODEL,
    "model_revision": model_revision,
    "dataset": DATASET,
    "dataset_revision": dataset_revision,
    "dataset_train_rows": dataset.num_rows,
}
MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
