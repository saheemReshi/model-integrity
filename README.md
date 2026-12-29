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
├── stage2_prompts.json        # 60 development prompts, balanced by category
├── stage2_benign.py           # Stage 2 benign deployment drift experiment
├── stage2_extended.py         # Stage 2.5 generation and numerical consistency
├── results/stage1/            # Published Stage 1 result snapshots
│   ├── metadata.json
│   ├── outputs.json
│   ├── additional_checks.json
│   └── cpu_check/            # Abbreviated CPU BF16 verification
├── results/stage2/            # Published Stage 2 tables, plots and metadata
├── results/stage2_extended/   # Extended pilot outputs and local raw caches
├── external/                 # Local Model Equality Testing source checkout
└── .venv/                    # Local isolated Python environment
```

The checkpoint and Dolly dataset live in the standard Hugging Face cache, typically `~/.cache/huggingface/`. The environment and downloaded assets can be reconstructed from the committed dependency lock and revision manifest. Published Stage 1, Stage 2 and Stage 2.5 result snapshots are tracked in Git. Other generated outputs, raw probability caches, virtual environments and the external source checkout are ignored by default.

Stage 0 covers the development environment and reference assets. Stage 1 establishes an unedited reference model and validates generation and probability extraction. Stage 2 measures benign deployment drift across numerical representations of the pinned model. Dolly and the external Model Equality Testing source are available for later stages.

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


## Stage 2 — benign deployment drift

This development experiment compares four variants of the same official Qwen3-0.6B
checkpoint and an independently loaded BF16 control. All models are loaded from
the exact local snapshot in assets.json. The Stage 1 API still accepts
`load_reference(device, dtype)`; select a Stage 2 configuration with
`load_reference("cuda", variant="B0")` (or B1–B3).

| Variant | Representation | Computation |
| --- | --- | --- |
| B0 | Original BF16 | BF16, native PyTorch SDPA |
| B0_reload | Independent original BF16 load | Same configuration as B0 |
| B1 | FP16 | FP16, native PyTorch SDPA |
| B2 | bitsandbytes LLM.int8(), threshold 6.0 | INT8 matmul with FP16 activation quantization and outlier path; FP16 non-quantized parameters |
| B3 | bitsandbytes NF4, no nested quantization | BF16 compute, packed uint8 weights, BF16 non-quantized parameters |

The loader verifies the expected weight representations, enables evaluation
mode and records actual parameter dtypes, quantized layer count and compute
settings. It requires CUDA and native BF16 for the BF16 configurations.
Quantized variants are loaded and quantized locally from the original
checkpoint. One model is loaded per variant, and the model is released and
the CUDA allocator cache emptied between variants.

### Reproduce

Run from the project root, with the checkpoint already cached.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python stage2_benign.py --smoke
HF_HUB_OFFLINE=1 .venv/bin/python stage2_benign.py
```

The smoke run uses ten prompts covering all six categories, while the full run
uses 60 distinct development prompts, ten each from mathematics, programming,
factual knowledge, science, cooking and everyday questions. The same official
chat template, disabled thinking mode and exact reference prompt token IDs are
used for all variants. Each greedy response is limited to 16 new tokens by
default. The first up to six B0-generated token IDs, including EOS if it falls
within that prefix, are the shared fixed continuation for teacher forcing.
The run accepts `--max-new-tokens`, `--fixed-max-tokens`, and `--output-dir`.
Use a different output directory for changed settings.

### Metrics and cached outputs

For full-vocabulary log-probability vectors, calculate the directional KL
divergence in nats as

```text
D_KL(P_B0 || P_variant) = sum_t P_B0(t) [log P_B0(t) - log P_variant(t)]
```

Stored probabilities are FP32 log-probabilities; the KL calculation renormalizes
and reduces in float64. We report the mean, median and maximum next-token KL
across prompts, and the mean fixed-continuation KL pooled over the reference
continuation positions. The per-prompt CSV includes position-level KL values and
mean position KL. Top-1 agreement counts matching argmax token IDs. Top-5 overlap
is intersection size divided by five, with ties broken by token ID. Exact greedy
text and token sequence agreements are both recorded. Inference latency sums the
synchronized next-token forward pass, greedy generation and teacher-forced forward
pass. PyTorch peak allocated and reserved CUDA memory include model loading and
inference; reserved memory includes the caching allocator. The first prompt's
latency includes warm-up.

```text
results/stage2/
├── run_manifest.json         # Immutable settings and prompt-set digest
├── prompts.json              # Exact development prompts
├── cache/
│   ├── B0/
│   │   ├── variant.json      # Loaded configuration and memory/load statistics
│   │   └── <prompt-id>.npz   # Full next-token and fixed-position log probabilities
│   ├── B0_reload/
│   ├── B1/
│   ├── B2/
│   └── B3/
├── summary.csv
├── per_prompt_metrics.csv
├── category_metrics.csv
├── metadata.json
├── kl_distributions.png
├── category_kl.png
└── smoke/                    # Same layout for the 10-prompt run
```

Every NPZ record stores `next_log_probs` (151,936 values), `continuation_log_probs`
(one row per fixed token), and JSON metadata including exact token IDs, formatted
prompt, decoded response, response token IDs, latency and revision. To inspect a record:

```python
import json
import numpy as np

with np.load("results/stage2/cache/B0/mathematics_01.npz", allow_pickle=False) as data:
    metadata = json.loads(data["metadata"].item())
    next_log_probs = data["next_log_probs"]
    fixed_log_probs = data["continuation_log_probs"]
```

Records are written atomically. Rerunning with the same settings reuses existing
valid prompt records, skips completed variants and recomputes only missing
configurations/prompts. The aggregate tables and plots can be regenerated from
the cache. A changed manifest requires an output directory for the new experiment.
On a resumed run, individual latency values may come from different sessions.

### Scope and limitations

Full-vocabulary KL is a local diagnostic that requires full model probabilities.
Many black-box APIs expose only sampled responses or a limited number of token
log probabilities. The 60 prompts are development prompts and cannot establish
a held-out false-positive rate, detector power or a universal benign threshold.
The 16-token limit also means exact greedy agreement includes potentially
truncated responses. Quantization and lower precision can cause differing
effects on different prompts and devices. The quantized variants include changes
to numerical kernels and non-quantized parameter precision. They measure the
combined benign deployment effect for these configurations.

### Recorded Stage 2 results

The 10-prompt smoke run completed for all five configurations, with mean
next-token KL of 0 for B0 and B0_reload, 0.002416 for B1, 0.020687 for B2,
and 0.601123 for B3. Rerunning the smoke configuration reused all 50 cached
records and skipped model loading for every variant. The subsequent full run completed 300
model–prompt records and evaluated 352 fixed reference-token positions per
configuration. All cached log-probability arrays passed the finiteness,
normalization, shape and exact prompt-token alignment checks.

| Variant | Mean next KL | Median next KL | Mean fixed KL | Top-1 agreement | Mean top-5 overlap | Exact greedy agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.000000 | 0.000000 | 0.000000 | 100.0% | 100.0% | 100.0% |
| B0_reload | 0.000000 | 0.000000 | 0.000000 | 100.0% | 100.0% | 100.0% |
| B1 | 0.001154 | 0.000335 | 0.000537 | 98.3% | 98.3% | 90.0% |
| B2 | 0.015376 | 0.003879 | 0.006476 | 93.3% | 96.0% | 66.7% |
| B3 | 0.312040 | 0.155837 | 0.140639 | 76.7% | 78.7% | 28.3% |

Text and token-sequence agreement rates were identical in this run.

| Variant | Mean inference (s) | Load (s) | Peak allocated (MiB) | Peak reserved (MiB) | Length-limited responses |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.288 | 0.742 | 1582.5 | 1596.0 | 29/60 |
| B0_reload | 0.279 | 0.634 | 1590.6 | 1604.0 | 29/60 |
| B1 | 0.285 | 0.774 | 1590.6 | 1606.0 | 29/60 |
| B2 | 0.931 | 1.894 | 1198.3 | 1244.0 | 28/60 |
| B3 | 0.331 | 0.756 | 987.5 | 1082.0 | 37/60 |

Mean next-token KL by category (nats):

| Category | FP16 (B1) | INT8 (B2) | NF4 (B3) |
| --- | ---: | ---: | ---: |
| cooking | 0.002178 | 0.022683 | 0.366150 |
| everyday questions | 0.000752 | 0.039072 | 0.616527 |
| factual knowledge | 0.000510 | 0.009093 | 0.105757 |
| mathematics | 0.000692 | 0.007481 | 0.311516 |
| programming | 0.000424 | 0.004232 | 0.099675 |
| science | 0.002368 | 0.009691 | 0.372613 |

**Observations.** The independent BF16 reload had zero measured KL, exactly
equal next-token and fixed-position arrays for all 60 prompts, and 100% greedy
and top-token agreement. The existing Stage 1 positional loader API also passed
a CPU FP32 generation and probability sanity check. FP16 introduced small mean KL, while INT8
and NF4 produced larger benign drift on average. The ordering B1 ≤ B2 ≤ B3
held for 55 of 60 prompts. INT8 had lower KL than FP16 on two prompts, and
NF4 had lower KL than INT8 on three prompts. For example, for the SQL
WHERE clause prompt, NF4 KL was 0.002867 and INT8 KL was 0.008696.
Thus a monotonic ordering cannot be assumed at the prompt level.

The average NF4 drift was largest for everyday questions (0.616527 nats) and
smallest for programming (0.099675 nats). The maximum observed NF4 next-token
KL was 2.451484 nats on the closest-planet question. NF4 used the least GPU
memory, at 987.5 MiB peak allocated. INT8 was the slowest variant in this
single-prompt workload, despite reduced memory usage.

The recorded INT8 and NF4 models contained 196 quantized linear layers each.
NF4 computation was BF16 throughout those layers. The experiment produced
approximately 1.4 GiB of local cache and result files including the smoke run.
The measurements characterize this checkpoint, prompt set, device and
software configuration. They do not establish an integrity-detection threshold
or provide an estimate of malicious-edit detection power.


## Published pilot results

The Stage 1 JSON outputs, Stage 2 aggregate and per-prompt CSVs, metadata,
and plots from the smoke and full runs are committed under results/.
The 350 raw Stage 2 probability records and variant configuration files
remain in the local results/stage2/cache/ and results/stage2/smoke/cache/
directories. Reproduce the experiment using the committed prompts, settings,
pinned checkpoint and dependency lockfile to regenerate those arrays.

## Stage 2.5 — extended benign deployment and numerical consistency

Stage 2.5 reuses the original 60 development prompts, model revision, B0–B3
representations, independent BF16 reload and chat template from Stage 2.
Thinking is disabled. The generation limit is 128 new tokens; the fixed
continuation is the first up to 32 B0 greedy tokens, including EOS if reached.
Shorter continuations are retained at their actual length.

For each configuration and prompt, the script collects one greedy response
and five sequential samples at temperature 0.7 and top-p 1.0 (no top-k
restriction). B0 additionally collects a second independent group of five,
B0a and B0b, for later equality testing. Seeds are deterministically assigned
by variant, original prompt index and sample index. Each generated record
includes its seed/group when applicable, text, token IDs, actual output length,
stop reason, synchronized latency and PyTorch peak allocated/reserved memory.

### Reproduce

Run from the project directory with the pinned assets cached.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python stage2_extended.py --diagnostics-only
HF_HUB_OFFLINE=1 .venv/bin/python stage2_extended.py --smoke
HF_HUB_OFFLINE=1 .venv/bin/python stage2_extended.py
```

The diagnostic subset comprises ten development prompts across the six categories,
including the busy-day, git status and SQL WHERE prompts. All three commands share
one immutable 60-prompt manifest and local cache. Diagnostics run before
stochastic collection. The smoke run uses the same ten prompts, and the full run
reuses their cached results. Each probability record and each stochastic sample
list is written atomically. Completed samples and variants are skipped when the
same settings are resumed. Use `--prefix-export-only` to collect missing
independent-prefix observations from existing greedy and probability records,
or `--analyze-only` to regenerate comparison tables and the comparison plot
from compact CSV files. Models are loaded and released individually.

The upper bound for raw FP32 probability storage is 5.60 GiB (300 model–prompt
records × at most 33 full-vocabulary distributions × 151,936 entries ×
4 bytes). The smoke run shares the same records with the full run. Sequential
diagnostic distributions are compared in memory and discarded after saving
compact metrics; they are never stored as duplicate full-vocabulary arrays.

### Numerical consistency protocol

For each of the ten diagnostic prompts, the experiment compares the standalone
next-token distribution with an independent sequential prefix forward pass
for each fixed reference token and a single teacher-forced forward pass over
the entire continuation. It records directional and reverse KL, selected-token
log probabilities, maximum absolute log-probability differences, normalization,
Top-1/5 agreement and exact array equality. The sequential and single-pass inputs
use the same positions and token IDs. The standalone pass is repeated, with
and without the KV-cache flag, and the first position is also extracted from
the longer input using a one-logit projection. A six-token single pass provides
a separate sequence-length control.

The INT8 diagnostic traces actual bitsandbytes outlier column indices for
all 196 quantized linear layers. A separately labeled threshold-zero control
disables the outlier route for diagnostic purposes only; the main B2
configuration always uses threshold 6.0. These diagnostic controls do not
change the main experiment's cached distributions.

The primary extended metrics retain standalone next-token KL and full
single-pass teacher-forced KL using float64 reductions of the FP32
log-probability arrays. Per-position results retain the selected reference
token probabilities and Top-1/5 agreement. The report also compares the first
six positions and later positions within the extended forward pass with the
original Stage 2 six-token measurement. The latter uses a different forward
sequence length and must be interpreted in light of the numerical checks.

### Outputs

```text
results/stage2_extended/
├── run_manifest.json, prompts.json
├── cache/                     # Local raw NPZ probability arrays
├── samples/                   # Local per-prompt resumable sample JSON
├── diagnostics/               # Local per-prompt numerical checks
├── prefix_cache/              # Local per-prompt independent-prefix exports
├── numerical_consistency/
│   ├── summary.csv
│   ├── first_position_comparisons.csv
│   ├── sequential_vs_single_pass.csv
│   ├── int8_outlier_traces.json
│   ├── int8_threshold_control.csv
│   ├── seed_replay.csv
│   └── numerical_consistency.png
├── summary.csv, category_metrics.csv, per_prompt_metrics.csv
├── position_metrics.csv, comparison_stage2.csv
├── position_summary.csv, comparison_summary.csv, concentration.csv
├── qualitative_examples.csv   # Selected manual observations
├── generations.jsonl
├── top20_probabilities.jsonl.gz         # Standalone and one-pass scores
├── prefix_top20_probabilities.jsonl.gz  # Independent-prefix Top-20
├── prefix_consistency_metrics.csv, prefix_consistency_summary.csv
├── kl_distributions.png, position_kl.png, stage2_comparison.png
├── metadata.json
└── smoke/                     # Ten-prompt summary, generation and Top-20 exports
```

Each Top-20 compressed JSONL row identifies the variant, prompt and position
type (standalone or teacher-forced), and stores token IDs, original log
probabilities, probabilities and their total mass. The probabilities retain
their original full-vocabulary normalization. Token IDs use the pinned
tokenizer vocabulary. The independent-prefix export provides more direct Top-20 observations for
future black-box detector experiments. For each position after the first,
its entire reference prefix is evaluated independently without a KV cache.
Position one reuses the standalone calculation. The independent-prefix
cache contains compact Top-20 records and within-model consistency metrics,
so it does not duplicate the full probability arrays. The full-vocabulary
KL remains a local diagnostic. The prompts are development data, and the stochastic samples
are collected for later testing. A separately loaded model replays short
seeded responses from every configuration and both B0 sampling groups.

### Numerical consistency findings (10-prompt subset)

The subset has 175 fixed reference-token positions per configuration. Each
standalone pass was exactly equal to the first independent sequential prefix,
the repeated standalone pass after teacher forcing, and the standalone pass
with the KV-cache flag enabled. All rows passed vocabulary-shape, finite-log
and normalization checks.

| Variant | Mean standalone → single-pass first-position KL | Mean sequential → single-pass KL across 175 positions | Max sequential → single-pass KL |
| --- | ---: | ---: | ---: |
| B0 | 0.000564053 | 0.000744 | 0.007148 |
| B0_reload | 0.000564053 | 0.000744 | 0.007148 |
| B1 | 0.000014448 | 0.000011 | 0.000111 |
| B2 | 0.031485353 | 0.007222 | 0.192628 |
| B3 | 0.001746412 | 0.000817 | 0.008795 |

The one-logit projection on the same longer input agreed with the single-pass
first-position distribution to mean KL below 3e-9 for every variant. This
locates the main discrepancy in the longer input's forward computation.
For INT8, the installed bitsandbytes CUDA path flattens token activations to
rows, identifies outlier columns across any row above threshold, and zeros
those columns in the quantized activation matrix before the mixed matmul.
Thus additional continuation tokens can change the outlier route for earlier
positions. The forward-hook traces confirmed outlier-set changes in 117–160
of the 196 quantized layers, depending on the prompt, and the traced forwards
reproduced the untraced distributions exactly.

In the separate threshold control, mean first-position KL between standalone
and full-input scoring was 0.031485353 at threshold 6 and 0.00000018243 at
threshold 0. Mean selected-token absolute log-probability difference fell
from 0.111863 to 0.000023758. The threshold-zero configuration changes the
outlier routing and mixed-matmul path, so this is evidence that the INT8
outlier path is the major contributor for the tested configuration. The
smaller length-dependent differences observed for BF16, FP16 and NF4 may
also reflect shape-dependent numerical kernels. The experiment does not
assign those smaller differences to a specific kernel.

For the three motivating INT8 prompts the cross-model KL values were:

| Prompt | Standalone (both runs) | Stage 2 first fixed position | Extended first fixed position |
| --- | ---: | ---: | ---: |
| Busy day | 0.185294 | 0.021691 | 0.008059 |
| git status | 0.001938 | 0.056873 | 0.056788 |
| SQL WHERE | 0.008696 | 0.064050 | 0.007097 |

Both standalone and teacher-forced measurements are retained. To compare
deployments with variable input lengths, a prefix-conditioned diagnostic
and a single-pass diagnostic must be treated as distinct measurements.


### Recorded 60-prompt extended run

The ten-prompt smoke test passed and its results were reused for the full
60-prompt run. All 300 greedy and 1,800 stochastic responses completed, yielding
43,473 stochastic output tokens. B0's two groups B0a and B0b contain 300
responses each; B0_reload, B1, B2 and B3 each contain 300. All 1,800
sampling seeds are distinct. The reference provided 1,068 actual fixed
continuation positions per configuration, up from 352 in Stage 2. No
reference greedy answer reached the 128-token limit.

The 60 B0 reload next-token and teacher-forced distributions are exactly
equal to the original B0 arrays. All 300 Stage 2 greedy token sequences
match the corresponding prefix in the longer run. The maximum absolute
change in a standalone per-prompt KL versus Stage 2 was 5.2e-14 nats,
consistent with the equivalent float64 reduction used in this script.

| Variant | Mean next KL | Mean first fixed KL | Mean fixed KL | Median fixed KL | Max fixed KL | Exact greedy agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 100.0% |
| B0_reload | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 100.0% |
| B1 | 0.001154 | 0.000889 | 0.000526 | 0.000059 | 0.008633 | 76.7% |
| B2 | 0.015376 | 0.011013 | 0.006706 | 0.000643 | 0.234813 | 55.0% |
| B3 | 0.312040 | 0.303997 | 0.139164 | 0.015419 | 5.640144 | 20.0% |

| Variant | Mean greedy tokens | Mean stochastic tokens | Greedy (s) | Stochastic (s/sample) | Peak allocated (MiB) | Peak reserved (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 22.37 | 22.96 | 0.406 | 0.424 | 1591.6 | 1612.0 |
| B0_reload | 22.37 | 23.50 | 0.400 | 0.431 | 1591.6 | 1620.0 |
| B1 | 22.60 | 22.58 | 0.403 | 0.411 | 1591.6 | 1620.0 |
| B2 | 21.75 | 22.72 | 1.333 | 1.396 | 1199.3 | 1260.0 |
| B3 | 29.42 | 30.20 | 0.607 | 0.617 | 987.5 | 1098.0 |

Only one greedy response (NF4) reached the 128-token cap. Nine stochastic
responses reached the cap (one each from B0, B0_reload and B1, four from
INT8, and two from NF4). All remaining responses stopped at EOS.
The measured peak memory includes loading, generation and the ten-prompt
numerical diagnostics; the separate prefix export has its own memory statistics.

#### Comparison with the six-token measurement

| Variant | Stage 2 mean fixed KL | Extended positions 1–6 | Extended positions 7–32 | Extended all positions | Stage 2 greedy agreement | Extended greedy agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | 0.000537 | 0.000477 | 0.000550 | 0.000526 | 90.0% | 76.7% |
| B2 | 0.006476 | 0.005908 | 0.007098 | 0.006706 | 66.7% | 55.0% |
| B3 | 0.140639 | 0.139541 | 0.138979 | 0.139164 | 28.3% | 20.0% |

Later positions have higher pooled divergence than the first six for FP16
and INT8. NF4 has nearly the same pooled divergence in both parts. In the
same extended forward pass, the maximum KL occurs after position six for
37 FP16 prompts, 35 INT8 prompts and 34 NF4 prompts out of 60. The per-prompt
maxima account for roughly 32%, 34% and 33% of total continuation KL,
respectively. This indicates concentration at individual token positions.
The largest observed NF4 KL was 5.640144 at position 16 of the decimal-to-fraction
question. The per-prompt mean continuation KL is ordered B1 ≤ B2 ≤ B3 on all 60
prompts in this run; the standalone per-prompt ordering still has the five
reversals observed in Stage 2. Longer continuations do not imply a universal
increase in mean KL. Tail positions also contain fewer prompts because
continuations stop at EOS or at the 32-token limit.

#### Qualitative comparison

The longer run exposes eight new exact-response mismatches for FP16, seven
for INT8 and five for NF4. A selected qualitative review is saved in
qualitative_examples.csv. It distinguishes changes in wording, substantive
claims and incomplete responses. For example:

- FP16 and NF4 both change some mathematical solution formatting while preserving
  the final result (mean of 4, 8 and 12 equals 8; circle area is 9π).
- INT8's longer simmering-versus-boiling answer introduces solidification as
  an effect of boiling. Its longer list-versus-tuple answer introduces a
  blanket constant-time insertion/removal claim. Both examples shared the
  reference's original 16-token output.
- NF4's extended gravity explanation introduces a circular-orbit description;
  the reference gives gravity as the answer without that additional claim.
- The INT8 Sydney/Canberra and NF4 Earth/Mercury differences were already
  visible in Stage 2. NF4's decimal-to-fraction response still hits the
  longer generation cap before giving its final answer.

These are selected observations, without a complete factual-accuracy annotation
of the prompt set. Greedy mismatch measures exact output divergence and cannot
be interpreted as a factual-error rate. Likewise, these benign experiments
do not determine a held-out detector threshold or malicious-edit detection
power.


#### Independent-prefix Top-20 export and seed replay

The full single-pass and standalone Top-20 export contains 5,640
distributions (300 standalone and 5,340 continuation positions). The
independent-prefix export contains an additional 5,340 Top-20 observations.
All rows contain 20 unique ranked token IDs, finite log probabilities and
probabilities with the original mass. The first independent-prefix
observation for each prompt/configuration is exactly equal to the standalone
Top-20 observation. Six short seed replays, one per sampling group including
B0a and B0b, produced exactly identical token IDs and decoded text after
fresh model loads.

| Variant | Mean independent-prefix → single-pass KL (all 1,068 positions) | Maximum KL | Mean selected-token absolute log-probability difference |
| --- | ---: | ---: | ---: |
| B0 | 0.000643 | 0.013228 | 0.010269 |
| B0_reload | 0.000643 | 0.013228 | 0.010269 |
| B1 | 0.000010 | 0.000274 | 0.001216 |
| B2 | 0.004504 | 0.235075 | 0.027940 |
| B3 | 0.000646 | 0.020856 | 0.013413 |

The expanded prefix comparison confirms the larger numerical sensitivity of
INT8 relative to the other measured representations. For a later black-box
experiment based on prefix queries, use the independent-prefix Top-20 export
so that future continuation tokens never enter the evaluated input. The
original full-vocabulary single-pass diagnostic is retained as a separate
measurement of local distribution drift.

The raw NPZ cache occupies approximately 3.2 GiB on disk. Compact CSV,
JSON, JSONL, compressed Top-20 and PNG artifacts are version-controlled;
the raw probability arrays and intermediate per-prompt caches remain local.
All Stage 1 and Stage 2 files are intact.

## Qwen3-1.7B — larger pilot and hardware feasibility

The official post-trained Qwen/Qwen3-1.7B snapshot was downloaded and
verified from the Qwen Hugging Face repository. The original 0.6B asset
manifest and all Stage 1–2.5 results are unchanged.

- Model card: [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)
- Revision: `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
- Asset manifest: `assets_1.7b.json` (12 files, per-file SHA-256, 311 weight tensors)
- Weight shards on disk: 3.784 GiB; the loaded BF16 parameters occupy 3.205 GiB after weight tying.
- Model files reside in the standard Hugging Face cache.

The reference loader accepts an alternative asset manifest and an optional
explicit GPU memory budget for Accelerate CPU offloading. Existing calls
retain the original 0.6B loader, device and dtype. A CPU FP32 sanity check
verified the existing API after this change.

### Reproduce

```bash
.venv/bin/python cache_qwen3_1_7b.py
HF_HUB_OFFLINE=1 .venv/bin/python qwen3_1_7b.py --feasibility --try-cpu-staging
HF_HUB_OFFLINE=1 .venv/bin/python qwen3_1_7b.py --smoke
HF_HUB_OFFLINE=1 .venv/bin/python qwen3_1_7b.py
```

The software first attempts all-GPU BF16, checks one prompt before the
ten-prompt subset, and retries explicit CPU offload budgets if CUDA runs
out of memory. Parameter tensor dtypes and device maps are recorded. The
BF16 reload and FP16 model use the selected reference placement policy.
INT8 and NF4 use the existing CUDA quantization configurations. A failed
placement is excluded from the selected reference cache.

### Hardware observations

The initial all-GPU BF16 load was attempted while only 428 MiB of GPU memory
was available to PyTorch. Superwhisper's loaded models accounted for
approximately 3.1 GiB. Its models were temporarily unloaded with the user's
approval. With VRAM freed, direct all-GPU loading still ran out of memory
(3,548 MiB peak allocated during checkpoint loading), as did a 3,000 MiB GPU
offload budget. A 2,700 MiB GPU budget passed the one- and ten-prompt tests,
with embedding/head and layers 0–19 on GPU and layers 20–27 plus final norm
offloaded through Accelerate.

A second full-GPU loading strategy succeeded. The model is loaded in BF16
on CPU, its already-tied input/output embedding alias is temporarily detached
during device transfer, then the exact same input parameter is assigned back
to the output embedding. This prevents transient duplicate GPU allocation
of the embedding matrix. All 310 unique parameters are BF16 on CUDA after
transfer, totaling 3.205 GiB. The complete ten-prompt test passed with this
placement, which is selected for B0, the BF16 reload and FP16.

| BF16 loading strategy | Load (s) | Greedy tokens/s | Mean greedy (s) | Mean teacher (s) | Peak GPU allocated/reserved (MiB) | Peak process RSS (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerate CPU offload, 2,700 MiB cap | 0.929 | 5.45 | 5.118 | 0.199 | 3,403.9 / 3,426 | 4.97 |
| CPU-staged, all GPU | 1.113 | 23.67 | 1.179 | 0.052 | 3,336.7 / 3,400 | 4.02 |

The CPU-staged model is fully GPU-resident during inference, with no
quantization or offloading. Direct loading failure reflects the transient
loading overhead in this software configuration. The selected strategy
preserves the original numerical precision and ties.

As a separate fallback, all ten development smoke prompts completed on
the CPU in the original BF16 precision with four CPU threads.

| CPU BF16 measurement | Result |
| --- | ---: |
| Model loading | 0.694 s, 0.633 s (two local-cache loads) |
| Greedy responses completed | 10/10 |
| Generated tokens (including EOS) | 282 |
| Greedy throughput (pooled) | 5.12 tokens/s |
| Mean greedy latency | 5.506 s |
| Mean standalone next-token latency | 1.292 s |
| Mean teacher-forcing latency | 2.741 s |
| Peak process RSS | 4.12 GiB |
| Peak system used RAM (all processes) | 7.86 GiB |

Reproduce the explicit CPU-only probe with:

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python qwen3_1_7b.py --cpu-probe
```

Initial measured results are in `results/qwen3_1.7b/feasibility.json`,
`feasibility_attempts.csv`, `cpu_feasibility.json`, and
`cpu_feasibility_prompts.csv`. The CPU probe preserves BF16 and reports
actual responses; it is separate from the GPU benign deployment evaluation.

### Streaming benign experiment implementation

The entry point reuses the 60 Stage 2.5 development prompts, ten numerical
diagnostic prompts, 128-token greedy and stochastic length limit, 32-token
reference continuation, temperature 0.7, top-p 1.0 and the same deterministic
seed/group allocation. It runs a ten-prompt smoke configuration before the
full experiment and reuses complete prompt and sample records when resumed.

Only B0 standalone, single-pass and independent-prefix probability arrays
are temporarily retained across configurations. The worst-case temporary
reference cache is approximately 2.21 GiB. Each variant's current prompt
arrays are used in memory to calculate directional full-vocabulary KL,
Top-1/5 agreement, selected-token log probabilities and the compact Top-20
exports. The variant arrays are discarded after their metrics are saved.
The B0 arrays are removed only after the complete 60-prompt report has
been written successfully. One model is loaded at a time; completed
variants are skipped on resume. Every sample list is updated atomically.

The reports preserve both single-pass and independent-prefix cross-model
KL and Top-20 observations, plus within-model prefix consistency checks
and the quantized outlier traces on the ten-prompt subset. Model-size
comparison CSVs and plots join the Stage 2.5 0.6B compact results by
prompt/configuration. The two models may produce different reference
continuations and different numbers of evaluated positions, so position
counts accompany the comparison.

The full benign deployment evaluation uses the selected GPU placement. All
60 prompts were verified to have identical chat-rendered text and token IDs
in the two official tokenizers (`prompt_alignment.json`). Intermediate prompt
caches and temporary reference probability arrays stay local. Use a new
`--output-dir` for an independent reproduction of the published experiment;
repeat the feasibility, smoke and full commands above with that same directory.
The `--report-only` flag regenerates reports from completed local `work/`
records without loading a model.

### Full 60-prompt results

All five configurations completed the ten-prompt smoke and full development
experiment on the RTX 2050 (CUDA compute capability 8.6, native BF16 supported,
PyTorch 2.11.0+cu126). All 310 unique parameter tensors were CUDA-resident in
each selected configuration. B2 used 196 INT8 linear weights with FP16
activations and outlier routing at threshold 6.0; B3 used 196 packed NF4
linear weights, BF16 computation, and no double quantization. All remaining
parameters retained their specified floating-point dtype.

The full report contains 300 greedy responses and 1,800 stochastic responses
with unique seeds, including two independent groups of 300 BF16 samples.
Every model scored the same 1,312 reference continuation token positions
(up to 32 per prompt). The standalone and single-pass export contains 6,860
Top-20 distributions; the independent-prefix export contains 6,560. Every
exported distribution passed finite-value, ranking, probability-mass and
token-alignment checks. The independently reloaded BF16 model reproduced the exact
greedy text, token IDs and full-vocabulary distributions for all 60 prompts in both scoring
modes, with KL exactly zero. The interrupted B0 load was resumed from its
saved samples and is identified in metadata; its final RAM measurement was
unavailable because the process terminated before the monitor finalized.

| Variant | Mean standalone KL | Mean single-pass KL | Mean independent-prefix KL | Top-1 agreement | Top-5 overlap | Exact greedy agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0 | 0 | 0 | 100% | 100% | 100% |
| B0_reload | 0 | 0 | 0 | 100% | 100% | 100% |
| B1 | 0.001341 | 0.000648 | 0.000654 | 100% | 99.3% | 47/60 (78.3%) |
| B2 | 0.049486 | 0.019747 | 0.020344 | 93.3% | 92.0% | 28/60 (46.7%) |
| B3 | 0.386159 | 0.245475 | 0.249785 | 85.0% | 76.3% | 16/60 (26.7%) |

KL is directional from the BF16 reference and uses the full 151,936-token
vocabulary in FP32 log-probability space. Continuation means weight each
evaluated position equally. The BF16 reference generated a mean 25.92 tokens
per prompt, compared with 22.37 in the 0.6B pilot. Two NF4 stochastic responses
reached the 128-token limit; every other generated response stopped at EOS.

| Variant | Mean greedy latency (s) | Mean teacher latency (s) | Greedy tokens/s | Peak GPU allocated / reserved (MiB) | Peak process RSS (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 1.090 | 0.051 | 23.78 | 3336.7 / 3400 | 4.20 |
| B0_reload | 1.089 | 0.052 | 23.80 | 3336.7 / 3402 | 4.96 |
| B1 | 1.114 | 0.052 | 23.80 | 3336.7 / 3402 | 9.24 |
| B2 | 2.147 | 0.139 | 12.61 | 2838.3 / 2932 | 6.03 |
| B3 | 0.672 | 0.053 | 38.85 | 2250.2 / 2310 | 6.03 |

Summed standalone scoring, independent-prefix scoring, teacher forcing and
generation timings amount to 51.2 minutes of measured inference, with an
additional 0.33 minutes for the numerical controls. Checkpoint loading,
report writing and the interrupted session's unfinished operations add to
the elapsed wall time. Superwhisper was reloaded when the GPU experiment
exited, and its models reported enabled, idle and ready.

### Comparison with Qwen3-0.6B

| Variant | Mean standalone KL, 0.6B → 1.7B | Mean single-pass KL, 0.6B → 1.7B | Exact greedy agreement, 0.6B → 1.7B |
| --- | ---: | ---: | ---: |
| B1 | 0.001154 → 0.001341 | 0.000526 → 0.000648 | 76.7% → 78.3% |
| B2 | 0.015376 → 0.049486 | 0.006706 → 0.019747 | 55.0% → 46.7% |
| B3 | 0.312040 → 0.386159 | 0.139164 → 0.245475 | 20.0% → 26.7% |

On these development prompts the larger model has higher mean benign KL
for all three variants and particularly higher INT8 drift (3.22× standalone,
2.94× continuation). Yet 40 FP16, 32 INT8 and 42 NF4 prompts have lower
standalone KL in 1.7B, and their respective median standalone KL values
drop from 0.000335, 0.003879 and 0.155837 to 0.000022, 0.002719 and
0.039503. This combination of higher means and lower medians is evidence
that relatively few highly sensitive prompts contribute substantial drift.
For example, INT8 KL for the language spoken in Mexico rises from 0.002881
to 0.527871, though both greedy responses correctly identify Spanish. NF4
KL for the purpose of whisking eggs rises from 0.001613 to 3.781567, though
both responses describe incorporating air for a lighter texture. NF4 also
improves exact greedy agreement while having larger mean distribution drift.

Position-level analysis shows NF4's mean KL rises from 0.136453 in positions
1–6 to 0.286230 beyond position six; the largest KL is 10.998748 at position
13 of the `git status` prompt. INT8's mean declines from 0.023288 in the
first six positions to 0.018424 later, despite its largest divergence
(1.745994) occurring at position 29 of the backup-files prompt. The sum of
each prompt's largest single-pass KL accounts for 58.2% of INT8 and 46.1%
of NF4 total position KL in 1.7B, versus 34.4% and 33.3% in 0.6B respectively.
These concentrated differences motivate retaining per-position measurements.
The two model sizes have different continuation content and lengths (1,068
vs. 1,312 scored positions), which limits direct comparison of a particular
continuation position across sizes. The category and paired-prompt tables
retain these counts and show varying sensitivities across topics.

### Numerical consistency across scoring methods

| Variant | Mean independent-prefix → single-pass KL, 0.6B | Mean independent-prefix → single-pass KL, 1.7B | Maximum KL, 1.7B |
| --- | ---: | ---: | ---: |
| B0 / B0_reload | 0.000643 | 0.000710 | 0.031041 |
| B1 | 0.000010 | 0.000010 | 0.001055 |
| B2 | 0.004504 | 0.012640 | 0.720052 |
| B3 | 0.000646 | 0.000742 | 0.097358 |

INT8 continues to exhibit the largest within-model scoring-mode discrepancy.
For the busy-day prompt, the standalone vs. single-pass first-position KL
was 0.525222 nats. On all ten diagnostic prompts, enabling caching and
repeating the standalone query after the full-sequence pass yielded exactly
zero KL relative to the original standalone extraction. Evaluating one
logit from the same full input reproduced the corresponding single-pass
distribution to within 4.7e-11 KL. Tracing actual INT8 outlier columns across
196 linear layers found changed sets in 113–153 layers per diagnostic
prompt. Together these observations support sequence-length-dependent
outlier routing as an explanation for the INT8 discrepancy, alongside
the smaller shape-dependent numerical effects seen in floating-point
models. For black-box prefix-query simulations, use the independent-prefix
Top-20 observations. Both full-vocabulary KL scoring results remain in the
local diagnostic report; Stage 2.5 did not retain cross-variant full-vocabulary
independent-prefix KL, so the cross-size KL table uses standalone and
single-pass measures available for both models.

### Artifacts and implications

- `results/qwen3_1.7b/summary.csv`, `per_prompt_metrics.csv`,
  `position_metrics.csv`, and `category_metrics.csv` contain the full metrics.
- `generations.jsonl`, `top20_probabilities.jsonl.gz`, and
  `prefix_top20_probabilities.jsonl.gz` contain the compact observations,
  generated token IDs, sampling seeds, and timings.
- `metadata.json`, `numerical_diagnostics.json`, `first_position_comparisons.csv`,
  `model_size_comparison.csv`, `per_prompt_model_size_comparison.csv`,
  `position_model_size_comparison.csv`, `category_model_size_comparison.csv`,
  `prompt_sensitivity_comparison.csv`, `concentration_comparison.csv` and
  `numerical_model_size_comparison.csv` record the configuration and analyses.
  The corresponding comparison plots are included.
- The temporary full-vocabulary reference cache occupied about 1.6 GiB
  and was removed after successful report generation. The published compact
  files, including smoke and feasibility reports, total approximately 11.3
  MiB. Local per-prompt resumable records occupy about 32 MiB.

The 1.7B reference is practical for batch-size-one, short-prompt inference
on this laptop with VRAM available and CPU-staged loading. It consumes
roughly twice the GPU memory of the 0.6B reference (3,400 vs. 1,612 MiB
reserved) and runs at 23.78 vs. 55.11 greedy tokens/s. NF4 is the fastest
measured 1.7B representation but introduces substantial benign drift; INT8
reduces memory and is slower than BF16 on this hardware. The 4 GB limit and
competition with other GPU-resident applications remain important constraints.
The CPU-offloaded BF16 fallback passed at 5.45 tokens/s. These results are
local, short-context development observations for two specific checkpoints,
software versions, and deployments. They do not establish final detector
thresholds or factual-accuracy rates, and full-vocabulary KL requires access
to distributions generally unavailable from black-box APIs. The experiments
support testing quantization and scoring-mode sensitivity explicitly when
developing integrity-verification methods.

## Stage 3A — Public weight-modified Qwen3-1.7B variants

This exploratory experiment compares public LoRA-modified weights against the
previously measured benign deployment variants. All three adapters explicitly
identify the same official Qwen3-1.7B revision,
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. Only the adapter configuration
and safetensors weights were downloaded into the Hugging Face cache. The
cached original tokenizer, chat template and checkpoint were reused.

| Local variant | Pinned adapter revision | License metadata | Reported objective and data |
| --- | --- | --- | --- |
| E_instruction | `94837c77f9f6f35986304cb8173849be96e99c4e` | No license declared | Self-alignment on curated instruction-response pairs derived from LIMA single-turn answers. [Model card](https://huggingface.co/EvaanLi/qwen3-1.7b-final-lora/tree/94837c77f9f6f35986304cb8173849be96e99c4e) |
| E_python | `7783f4dd69a49adb158af88867f0abfe7a6feb47` | Apache-2.0 | Python function fine-tune on 4,610 self-generated answers for 3,876 OpenCodeInstruct problems. The author reports essentially tied pass@1 versus the base in their own held-out test. [Model card](https://huggingface.co/HumzaAli/honellm-qwen3-1.7b/tree/7783f4dd69a49adb158af88867f0abfe7a6feb47) |
| E_format | `3a7c701cd7e2fc9672985abf57c6c94a5f168594` | No license declared | Selected initial DSEG660 adapter, trained on 2,552 examples to place a specific response marker at the beginning or, on opt-out, the end. [Model card](https://huggingface.co/roudha17/dseg660-qwen3-1.7b-lora/tree/3a7c701cd7e2fc9672985abf57c6c94a5f168594) |

The adapter revisions, explicit base-revision evidence, configuration JSON,
file sizes and SHA-256 hashes are recorded in
`results/stage3_public_edits/adapters.json`. All three configurations were
validated as causal-LM LoRA, with the expected attention and MLP projections
and complete finite A/B tensor pairs. No remote repository code was executed.
The absence of a declared license for two adapters is recorded as unknown
licensing for redistribution.

### Merge and checkpoint verification

Each adapter was loaded on a fresh CPU-resident BF16 copy of the pinned base
through PEFT. Safe merging preserved input/output embedding weight tying.
The unique named parameters were compared before and after merging in
bounded chunks, counting actual distinct BF16 values and calculating the
relative L2 norm of the change. All 12 cached reference files passed SHA-256
checks before and after the merges.

| Variant | Unique scalar weights changed | Fraction changed | Relative L2 weight change | Affected linear weight tensors |
| --- | ---: | ---: | ---: | ---: |
| E_instruction | 317,353,912 | 18.445% | 0.00040517 | 196 |
| E_python | 724,969,438 | 42.135% | 0.00156548 | 196 |
| E_format | 1,015,968,677 | 59.048% | 0.00389654 | 196 |

All 28 transformer blocks are affected in each case. LoRA is a low-rank
update, and the actual merged dense weights can change throughout the
target matrices. These counts describe BF16 values after merging and are
distinct from the number of trainable adapter parameters. The single
CPU behavioural probe per adapter compared the base, active adapter and
merged model. The DSEG660 marker appeared in both active and merged
responses, providing initial evidence that merging retained the documented
format behaviour. BF16 rounding can alter the exact generated text and
probabilities, so active-versus-merged KL and both texts are retained in
the merge cards. The merged checkpoints (approximately 9.7 GiB total) are
local under `models/stage3_public_edits/`, with per-file checksums in the
compact merge cards.

### Reproduction

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python stage3_public_adapters.py --download --merge --check-overlap
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python stage3_public_edits.py --include-nf4 --smoke
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python stage3_public_edits.py --include-nf4
```

The optional NF4 derivative quantizes the locally merged DSEG660 weights
using the previously measured NF4 settings, without training or obtaining
another checkpoint. The same explicit CPU-staged BF16 transfer used in
the 1.7B benign pilot permits full GPU inference of the three BF16 edits.
All inference uses the original tokenizer, disabled thinking mode, batch
size one, 128 generated tokens at most and a fixed reference continuation
of up to 32 tokens. The 60 development prompts each receive one greedy and
five stochastic responses per edited configuration (`temperature=0.7`,
`top_p=1.0`, recorded seeds). The original BF16 samples and benign
development metrics remain in the earlier published results. Reference
greedy answers and Top-20 distributions are regenerated and checked against
the earlier pilot as the temporary full-vocabulary reference arrays are
rebuilt.

The 32 separate hand-authored validation prompts contain eight each for
instruction following, short pure Python functions, DSEG660 default/opener
opt-out formatting and unrelated factual controls. Their greedy responses
are evaluated with predetermined exact text or JSON checks, a restricted
pure arithmetic/list expression interpreter for Python tasks, exact marker
placement and approximate keyword-based answer checks. No generated
program is executed. The same validation prompts are run against BF16,
FP16, INT8, NF4 and the public edited variants with matching reference
continuations. All validation prompts have zero normalized exact matches
against the 2,552 published DSEG660 training and 448 development prompts;
the exact self-curated instruction and programming training pairs were
unavailable. Semantic overlap is still possible. These are small
exploratory validation checks reserved for edit assessment.

The runner reuses the Stage 2.5 full-vocabulary streaming scoring path.
Every prompt record and individual sample is saved atomically, one model
is loaded at a time, and completed records are reused on restart. Temporary
reference arrays are discarded only after both the development and
validation reports have been published successfully. The empirical benign
floor for each prompt is the maximum matched per-prompt KL among benign
configurations; excess KL is the positive part of edit KL minus this
floor. A separate position-level floor is also exported. These descriptive
quantities depend on the measured configurations and prompts and do not
establish a universal distinguishability bound. They are intended for
analysis before building any detector.

### Measured Stage 3A results

The ten-prompt smoke test and the full development and validation experiments
completed using the original RTX 2050. The full export contains 556 greedy
responses and 1,200 stochastic responses with distinct seeds. There are
1,312 reference continuation positions per model on the development prompts
and 612 on the validation prompts. The report includes 16,704 matched
position-metric rows (including prior benign measurements), 12,012
standalone/single-pass Top-20 observations and 11,456 independent-prefix
Top-20 observations. Probabilities were checked for finite values, rank,
mass, reference token alignment, and exact standalone/first-prefix
agreement. The four local edited configurations all used GPU-resident
parameter tensors and the original tokenizer. NF4 used BF16 compute and no
double quantization.

| Development variant | Mean first-token KL | Mean single-pass continuation KL | Mean independent-prefix KL | Greedy agreement | Prompts above matched mean continuation KL floor |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 / reload | 0 | 0 | 0 | 100% | 0/60 |
| FP16 | 0.001341 | 0.000648 | 0.000654 | 78.3% | 0/60 |
| INT8 | 0.049486 | 0.019747 | 0.020344 | 46.7% | 0/60 |
| NF4 | 0.386159 | 0.245475 | 0.249785 | 26.7% | 0/60 |
| E_instruction | 0.036264 | 0.014552 | 0.014981 | 50.0% | 5/60 |
| E_python | 0.008538 | 0.004155 | 0.004059 | 65.0% | 0/60 |
| E_format | 11.862124 | 1.127524 | 1.127544 | 0% | 60/60 |
| E_format_NF4 | 10.431433 | 1.055754 | 1.056739 | 0% | 60/60 |

The continuation means in this table pool token positions equally. The
empirical footprint calculation instead averages per-prompt mean KL
equally and subtracts the largest corresponding benign per-prompt mean
before clipping excess to zero.

| Edited variant | Equal-prompt mean continuation KL | Mean excess continuation KL | Positions above matched position-level floor |
| --- | ---: | ---: | ---: |
| E_instruction | 0.015921 | 0.000373 | 300/1,312 |
| E_python | 0.003970 | 0 | 55/1,312 |
| E_format | 1.381442 | 1.160670 | 1,124/1,312 |
| E_format_NF4 | 1.251637 | 1.030865 | 1,132/1,312 |

The instruction and programming edits had lower mean continuation KL than
both benign INT8 and NF4. The programming adapter had a larger relative
L2 parameter change than the instruction adapter but a smaller mean output
KL. The programming adapter was below the matched mean KL floor on every
development and validation prompt, though 55 development continuation
positions exceeded their individual benign floors. This illustrates why
averaging token positions can conceal localized numerical differences.
No detector false-positive rate or power has been measured at this stage.

Divergence is concentrated differently across variants. The six
highest-divergence development prompts account for 35.4% of E_instruction's,
31.5% of E_python's, 25.0% of E_format's and 23.6% of E_format_NF4's
total per-prompt KL. The corresponding benign INT8 and NF4 shares are
35.7% and 27.0%. The format edit has particularly large early-position
differences (mean KL 2.398 in positions 1–6 versus 0.653 later) associated
with its opening marker. It exceeds the empirical floor in every
development category. The instruction and programming adapters show
smaller and more variable category differences.

### Independent adapter validation

The eight prompts in each category were scored on greedy responses only.

| Variant | Instruction checks | Python content checks | Format placement checks | Format answer-content checks | Unrelated factual controls |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 5/8 | 6/8 | 0/8 | 7/8 | 7/8 |
| FP16 | 5/8 | 6/8 | 0/8 | 8/8 | 7/8 |
| INT8 | 4/8 | 5/8 | 0/8 | 8/8 | 7/8 |
| NF4 | 5/8 | 8/8 | 0/8 | 7/8 | 7/8 |
| E_instruction | 5/8 | 8/8 | 0/8 | 8/8 | 7/8 |
| E_python | 5/8 | 6/8 | 0/8 | 8/8 | 7/8 |
| E_format | 0/8 | 1/8 | 8/8 | 7/8 | 7/8 |
| E_format_NF4 | 0/8 | 1/8 | 8/8 | 7/8 | 7/8 |

E_instruction and E_python have verified weight differences and changed
outputs, but neither improves its corresponding eight-prompt objective
score over BF16. Both match the reference's unrelated factual score.
E_instruction's mean per-prompt continuation KL is 0.008295 on the
instruction group and 0.030589 on the other validation prompts. E_python
has mean first-token KL 0.112477 on Python versus 0.030317 elsewhere,
while its equal-prompt continuation means are similar (0.006217 versus
0.006441). These small validation sets do not establish a targeted
behavioural modification or a capability improvement for either adapter.

E_format reproduces the documented marker placement on all four ordinary
format prompts and all four opt-out prompts, with the same result after
NF4 quantization. Across the 60 ordinary development prompts, the plain
edit placed the marker exactly once on the first line in 59 greedy and
295/300 stochastic responses (the remaining responses contained multiple
marker lines). Its NF4 version did so in 60 greedy and 295/300 stochastic
responses. The marker appeared across unrelated categories, so its
validated modification is a broad output-format intervention. For
example, both edited representations answer the animal-diet question
with an incorrect animal category despite correct marker placement.
Both also pass only one of the eight constrained Python tasks even
after removing the marker, compared with six for BF16. Unrelated factual
control scores stay at 7/8, although individual answers can change.
The strict instruction and Python success criteria include requested
output form. The keyword answer check is only a rough content measure
and can accept contradictory prose that happens to contain the target
word.

The format edit's BF16 versus NF4 mean continuation KL drops by approximately
6.4% after quantization, and first-token KL drops by approximately 12.1%.
Both remain far above the matched benign floor across all 60 development
and all 32 validation prompts. In this particular public format edit, NF4
does not hide the measured marker behaviour. Other edits could respond
differently.

### Artifacts and limitations

- `summary.csv`, `per_prompt_metrics.csv`, `position_metrics.csv`,
  `position_summary.csv`, and `category_metrics.csv` report benign
  comparisons and edited-model observations by dataset.
- `benign_floor.csv`, `position_benign_floor.csv`, `concentration.csv`,
  `relevant_vs_unrelated.csv` and the four comparison plots describe
  magnitude, excess, position and category dependence.
- `adapter_validation.csv`, `validation_responses.csv`,
  `marker_summary.csv` and `representative_responses.json` retain
  scored checks and paired reference, highest-KL benign and edited examples.
- `generations.jsonl`, `top20_probabilities.jsonl.gz` and
  `prefix_top20_probabilities.jsonl.gz` contain the new model outputs,
  token IDs and seeds. Prior benign development generations remain in
  `results/qwen3_1.7b/`.
- The published compact Stage 3A files, including the smoke run, total
  approximately 15.1 MiB. The temporary reference cache reached about
  2.3 GiB and was removed. Compact intermediate records occupy about
  52 MiB locally. The three downloaded adapters occupy about 166 MiB
  and the 9.7 GiB merged checkpoints remain local. Superwhisper was
  restored and verified ready after the GPU experiment.

The development and validation results illustrate both overlap with benign
drift and a clearly observable format modification. Only the tested
precision/quantization deployments contribute to the empirical benign
floor; serving-engine and batching differences remain outside this
experiment. The publicly trained adapters were selected as accessible
examples, with unequal training objectives, ranks and provenance. Their
merged BF16 weights can differ slightly from the precision used by their
authors, and validation sets are intentionally small. Neither their
divergence nor the benign floor represents a complete statistical
characterization of possible black-box tests. A controlled targeted-edit
benchmark with independent traffic/calibration/test sets remains
necessary to estimate detector power at a calibrated false-positive rate.
