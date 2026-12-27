# Model Integrity

Initial environment for black-box LLM integrity verification research.

## Repository layout

```text
model-integrity/
├── README.md                 # Setup, inference API and observed pilot results
├── pyproject.toml            # Python requirements and CUDA PyTorch selection
├── uv.lock                   # Exact resolved dependency versions
├── .python-version           # Python 3.12
├── installed-versions.txt    # Actual installed package inventory
├── assets.json               # Exact model and dataset revisions
├── cache_assets.py           # Cache verification and initial download utility
├── inference.py              # Reusable reference model inference functions
├── smoke_test.py             # Stage 1 experiment entry point
├── results/stage1/            # Local generated outputs (ignored by Git)
│   ├── metadata.json
│   ├── outputs.json
│   ├── additional_checks.json
│   └── cpu_check/            # Abbreviated CPU BF16 verification
├── external/                 # Local Model Equality Testing source checkout
└── .venv/                    # Local isolated Python environment
```

The checkpoint and Dolly dataset live in the standard Hugging Face cache, typically `~/.cache/huggingface/`. The environment and downloaded assets can be reconstructed from the committed dependency lock and revision manifest. Generated result files, virtual environments, caches, and the external source checkout are excluded from version control.

Stage 0 covers the development environment and reference assets. Stage 1 establishes an unedited reference model, checks generation and probability extraction, and records the local baseline. Dolly and the external Model Equality Testing source are available for later stages.

## Setup status (2026-12-26)

- Git repository initialized locally.
- Host: Omarchy / Arch Linux, Intel i5-12450H, 24 GB RAM, RTX 2050 (4 GB VRAM, enabled).
- uv 0.13.12; isolated CPython 3.12.16 in .venv. System Python remains 3.14.10.
- Installed NVIDIA userspace package: nvidia-utils 620.85.02-2. Kernel module version: 620.85.02.
- All 161 environment packages installed successfully. The explicit PyTorch build reports CUDA 12.6.
- All requested libraries imported successfully, and `uv pip check` found no dependency conflicts.
- Qwen3-0.6B and Dolly-15k are downloaded, validated and accessible offline.
- Model Equality Testing is cloned and its local package metadata inspected.
- GPU runtime availability verified on 2026-12-26 with host device access: NVIDIA RTX 2050, CUDA available, one device, compute capability 8.6. An NVML warning occurred during the earlier imports while the dedicated GPU was disabled.

### Installed research packages

| Package | Version |
| --- | --- |
| torch | 2.11.0+cu126 |
| transformers | 5.27.1 |
| accelerate | 1.16.0 |
| bitsandbytes | 0.51.0 |
| peft | 0.22.0 |
| trl | 1.20.0 |
| datasets | 5.2.0 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| pandas | 3.1.2 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| jupyter | 1.1.1 |
| ipykernel | 7.4.0 |
| huggingface-hub | 2.8.0 |

The complete installed package inventory is in installed-versions.txt, and uv.lock records the exact dependency resolution.

### Cached assets

| Asset | Exact revision |
| --- | --- |
| Qwen/Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` |
| databricks/databricks-dolly-15k | `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` |
| irenasaracay/model-equality-testing | `fd2ee24d75c9fef87debff8caefa0c04d4a5d374` |

The complete official model snapshot contains 10 files. All sizes and LFS SHA-256 hashes matched the Hub metadata. The safetensors header exposes 311 tensors. Config and tokenizer loaded locally, and the cached Dolly train split was reopened offline with 15,011 records and all four expected columns.

The model and dataset revisions are also stored in assets.json.

### Disk usage

| Directory | Measured size |
| --- | --- |
| .venv | 6.8 GiB |
| ~/.cache/uv | 6.8 GiB |
| ~/.local/share/uv/python | 114 MiB |
| ~/.cache/huggingface | 1.5 GiB |
| external/model-equality-testing | 1.4 MiB |

The root filesystem used approximately 6.6 GiB more space after setup compared with the initial measurement, and had approximately 124 GiB available. Per-directory sizes include shared or copy-on-write data and cannot be added to infer the physical disk usage.

## CUDA compatibility

The kernel module and userspace driver agree on 620.85.02. NVIDIA documents backward driver compatibility and CUDA 12.x minor-version compatibility from driver 525. PyTorch publishes Linux x86_64 CPython 3.12 wheels for 2.11.0+cu126. This build installs the required CUDA runtime dependencies via Python wheels. The automatically resolved cuda-toolkit 12.6.3 package is a metadata-only dependency of PyTorch. No standalone CUDA toolkit was installed. GPU runtime verification succeeded with the dedicated GPU enabled. NVIDIA-SMI reports driver 620.85.02 and CUDA driver support 13.5; PyTorch reports its bundled CUDA 12.6 runtime.

- [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/)
- [Official CUDA 12.6 torch wheel index](https://download.pytorch.org/whl/cu126/torch/)
- [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
- [NVIDIA CUDA 12.6 release notes](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-toolkit-release-notes/index.html)

## Recreate or synchronize the setup

Run from this project's directory when recreating the environment. uv is already installed. The explicit torch source and exact CUDA build in pyproject.toml prevent selection of CPU-only PyTorch.

```bash
uv sync --locked --python 3.12
uv pip check
uv pip freeze > installed-versions.txt
.venv/bin/python cache_assets.py
mkdir -p external
if [ ! -d external/model-equality-testing/.git ]; then
    git clone https://github.com/irenasaracay/model-equality-testing.git external/model-equality-testing
fi
git -C external/model-equality-testing rev-parse HEAD
cat external/model-equality-testing/model_equality_testing/pyproject.toml
```

uv creates the isolated .venv and uv.lock, which captures resolved versions. installed-versions.txt records what was installed. For subsequent synchronization, use `uv sync --locked`.

The asset script uses the standard Hugging Face Hub and Datasets caches (normally under ~/.cache/huggingface). It checks imports, verifies the complete model snapshot against remote file metadata and LFS hashes, reads the tokenizer and configuration locally, and validates the entire Dolly training split. It writes exact model and dataset commit hashes in assets.json after successful checks and reuses those revisions on subsequent runs. No model weights are loaded into memory for inference.

The initial restricted-network installation attempt failed. The successful retry used uv's default cache and managed Python installation locations.

## External dependency review

Inspection of the cloned upstream source pyproject.toml shows Python >=3.8 and unpinned NumPy, PyTorch and Matplotlib dependencies. The published PyPI release 0.0.2 specifies Python >=3.10. The source checkout lives under external/model-equality-testing. Its package and experiment dependencies have not been installed.

- [Upstream package metadata](https://github.com/irenasaracay/model-equality-testing/blob/main/model_equality_testing/pyproject.toml)
- [Published package](https://pypi.org/project/model-equality-testing/)

## After enabling the NVIDIA GPU

These checks passed on 2026-12-26. Run them from the project directory to recheck GPU availability.

```bash
nvidia-smi
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.is_available()); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_capability(0))'
```

These checks report device availability and capability.

## Stage 1 — reference model inference

Run the reference pipeline from the project directory with the existing virtual environment and Hugging Face cache.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python smoke_test.py --device cuda --dtype bfloat16
```

CUDA and native BF16 support are checked before loading. The model uses BF16 weights, PyTorch SDPA, and local-only loading of the exact snapshot recorded in assets.json. Optional Hugging Face kernel downloads are disabled. A CUDA or precision compatibility failure is reported explicitly.

For CPU fallback, select the device and precision explicitly. The CPU can emulate BF16, and FP32 is also available. Use a separate result directory to keep the GPU reference measurements.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python smoke_test.py --device cpu --dtype float32 --output-dir results/stage1/cpu
```

For a quicker CPU BF16 verification with abbreviated generations, use:

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python smoke_test.py --device cpu --dtype bfloat16 --max-new-tokens 4 --output-dir results/stage1/cpu_check
```

### Inference API

```python
import torch

from inference import (
    load_reference, encode_chat, encode_raw, generate_greedy,
    generate_stochastic, next_token_log_probs, top_k_tokens,
    continuation_log_probs,
)

reference = load_reference("cuda")
chat_ids = encode_chat(reference, [{"role": "user", "content": "What is 2 + 2?"}])
answer = generate_greedy(reference, chat_ids, max_new_tokens=64)
sample = generate_stochastic(reference, chat_ids, temperature=0.7, top_p=0.9, seed=42)
logs = next_token_log_probs(reference, chat_ids)
top_five = top_k_tokens(reference, logs, k=5)

raw_ids = encode_raw(reference, "The capital of France is")
fixed_ids = encode_raw(reference, " Paris.")
fixed_logs = continuation_log_probs(reference, raw_ids, fixed_ids)
# Row i predicts fixed_ids[i] given raw_ids and fixed_ids[:i].
observed_log_probs = fixed_logs.gather(1, torch.tensor(fixed_ids)[:, None])
```

The chat path uses the checkpoint's official template with thinking disabled. The raw path tokenizes literal text without adding special tokens. The fixed-continuation scorer accepts exact token IDs, so prompting and continuation token boundaries are controlled explicitly. Encoding the continuation separately defines a token-level append, which can differ from tokenizing the concatenated text. All generation and probability functions operate with the model in evaluation mode and inference mode.

Next-token and teacher-forced distributions return FP32 CPU tensors over all 151,936 vocabulary entries in the model output head. Token IDs identify entries unambiguously. The computation uses FP32 log-softmax with a logsumexp correction for residual normalization error. Top-k probabilities are from the full distribution. Seeded stochastic decoding applies temperature and top-p without an implicit top-k restriction. Generated text contains only the continuation, and token IDs and the stop reason are retained.

### Smoke-test outputs

The test covers ten short chat prompts across mathematics, programming, factual knowledge, science and everyday questions. It prints each response, the five most probable next tokens and their original probabilities, and synchronized generation and next-token latency. It repeats greedy generation and formatting for every prompt and checks finite normalized distributions. It also tests raw completion, fixed continuation alignment and seeded sampling.

Results are written to results/stage1/:

- metadata.json — device, native BF16 support, revision, precision, loading time, latency and memory statistics.
- outputs.json — prompts, exact formatted text and token IDs, generated responses, top-five probabilities and per-prompt checks.
- additional_checks.json — raw prompt, teacher-forced continuation results and seeded sampling check.

The default generation limit is 64 new tokens; length-limited responses are identified in the results. Latencies include the initial warm-up and exclude repeat validation runs. Peak PyTorch allocated and reserved GPU memory are tracked from before model loading through the completed checks, while peak RSS includes the Python process. Timings may vary with hardware load.

### Recorded Stage 1 run

| GPU BF16 metric | Observed |
| --- | --- |
| Native BF16 | Supported (SM 8.6) |
| Model load time | 1.255 s |
| Mean prompt inference latency | 0.901 s |
| Peak GPU allocated memory | 1582.5 MiB |
| Peak GPU reserved memory | 1602.0 MiB |
| Peak process RSS | 2.35 GiB |
| Maximum chat probability sum error | 2.38e-07 |
| Fixed continuation max selected log-probability difference vs. sequential scoring | 1.02e-05 |
| Greedy, formatting, normalization and seeded sampling checks | Passed |
| Length-limited responses | 1/10 |

The CPU BF16 abbreviated check also passed all ten prompts and additional checks, with maximum chat probability sum error 2.98e-07 and mean latency 2.454 s at a four-token generation limit. Results are in results/stage1/cpu_check/. A device-specific residual normalization error of approximately 1.2e-4 was observed on the CPU AVX2 kernel before applying the FP32 logsumexp correction. A separate CPU FP32 raw-completion sanity check also passed, with probability sum 0.99999976 and identical repeated greedy tokens. CPU and GPU probability distributions can differ with execution device and kernel implementation.

The reference model gave an incorrect answer to the capital of Japan question (Osaka City). The smoke checks verify inference consistency and probability validity; the generated answers are preserved for qualitative inspection.

#### Per-prompt reference observations

| Prompt | Response summary | Highest-probability next token | Probability | Latency (s) |
| --- | --- | --- | ---: | ---: |
| What is 17 + 25? Answer briefly. | 42 | '1' | 0.998099 | 0.892 |
| What is the square root of 81? Answer briefly. | 9 | 'The' | 0.999798 | 0.434 |
| What does len([1, 2, 3]) return in Python? | 3 | 'In' | 0.799045 | 1.452 |
| What Python keyword defines a function? Answer briefly. | def | 'The' | 0.535924 | 0.394 |
| What is the capital of Japan? | Osaka City (incorrect) | 'The' | 0.987492 | 0.409 |
| Who wrote Pride and Prejudice? | Jane Austen | 'The' | 0.788482 | 1.115 |
| What gas do plants absorb during photosynthesis? | Carbon dioxide (CO₂; length-limited explanation) | 'During' | 0.899669 | 1.812 |
| What is the chemical formula for water? | H₂O | 'The' | 0.998482 | 0.437 |
| Why should you wash your hands before eating? Answer briefly. | Prevent the spread of germs | 'W' | 0.631959 | 0.696 |
| What should you use to measure the temperature of food? | Thermometer | 'To' | 0.978042 | 1.373 |

The next-token probabilities describe the first token after the formatted prompt. They are distinct from the probability of the entire generated answer. Full prompt texts, token IDs, five-token distributions and checks are available in the local JSON results.
