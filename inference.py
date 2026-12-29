"""Local, revision-pinned reference inference for Qwen3 checkpoints."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from huggingface_hub import snapshot_download
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
    PreTrainedModel, PreTrainedTokenizerBase,
)


@dataclass
class ReferenceModel:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    device: torch.device
    dtype: torch.dtype
    revision: str
    variant: str | None = None
    quantization_config: dict | None = None
    model_id: str | None = None
    gpu_memory_limit_mib: int | None = None
    cpu_staging: bool = False


@dataclass
class GenerationResult:
    text: str
    token_ids: list[int]
    finish_reason: str


def verify_environment(device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> dict:
    """Check the requested execution device and precision without falling back."""
    target = torch.device(device)
    info = {
        "device": str(target),
        "requested_precision": str(dtype),
        "torch_version": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if target.type == "cuda":
        if not info["cuda_available"]:
            raise RuntimeError("CUDA is unavailable. Use --device cpu explicitly if needed.")
        with torch.cuda.device(target):
            free, total = torch.cuda.mem_get_info()
            info.update(
                gpu_name=torch.cuda.get_device_name(),
                compute_capability=list(torch.cuda.get_device_capability()),
                gpu_free_bytes=free,
                gpu_total_bytes=total,
                native_bf16_supported=torch.cuda.is_bf16_supported(including_emulation=False),
            )
        if dtype == torch.bfloat16 and not info["native_bf16_supported"]:
            raise RuntimeError("Native CUDA BF16 is unsupported. Choose an explicit alternative precision.")
    elif target.type == "cpu":
        info.update(
            cpu_capability=torch.backends.cpu.get_cpu_capability(),
            native_bf16_supported=None,
            precision_note="CPU BF16 may be emulated; FP32 can be explicitly selected.",
        )
    else:
        raise ValueError("Supported devices are cuda and cpu.")
    return info


def load_reference(
    device: str = "cuda", dtype: torch.dtype = torch.bfloat16, *,
    variant: str | None = None, asset_manifest: Path | str | None = None,
    gpu_memory_limit_mib: int | None = None, cpu_staging: bool = False,
    checkpoint_path: Path | None = None,
) -> ReferenceModel:
    """Load pinned weights or an explicit local derivative, using the pinned tokenizer."""
    quantization = None
    if variant == "B0":
        dtype = torch.bfloat16
    elif variant in ("B1", "B2"):
        dtype = torch.float16
    elif variant == "B3":
        dtype = torch.bfloat16
    elif variant is not None:
        raise ValueError(f"Unknown variant: {variant}")

    if cpu_staging and (torch.device(device).type != "cuda" or gpu_memory_limit_mib is not None or quantization is not None or variant in ("B2", "B3")):
        raise ValueError("CPU staging is only available for a fully GPU-resident floating-point model.")
    if gpu_memory_limit_mib is not None:
        if torch.device(device).type != "cuda" or gpu_memory_limit_mib <= 0:
            raise ValueError("A positive GPU memory limit requires a CUDA device.")
        if variant in ("B2", "B3"):
            raise ValueError("Quantized CPU offloading requires a separate explicitly defined configuration.")
    if variant in ("B2", "B3") and torch.device(device).type != "cuda":
        raise ValueError("Stage 2 bitsandbytes variants require CUDA.")
    if variant == "B2":
        quantization = BitsAndBytesConfig(
            load_in_8bit=True, llm_int8_threshold=6.0, llm_int8_has_fp16_weight=False,
            llm_int8_enable_fp32_cpu_offload=False,
        )
    elif variant == "B3":
        # Native BF16 is verified below. Use a fixed compute dtype for the pilot.
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=False,
            bnb_4bit_quant_storage=torch.uint8,
        )

    verify_environment(device, dtype)
    manifest_path = Path(asset_manifest) if asset_manifest is not None else Path(__file__).with_name("assets.json")
    manifest = json.loads(manifest_path.read_text())
    snapshot = snapshot_download(
        manifest["model"], revision=manifest["model_revision"], local_files_only=True
    )
    weights_path = snapshot if checkpoint_path is None else Path(checkpoint_path).resolve(strict=True)
    target = torch.device(device)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    placement = {"": "cpu" if cpu_staging else str(target)}
    placement_options = {}
    if gpu_memory_limit_mib is not None:
        placement = "auto"
        placement_options = {"max_memory": {target.index or 0: f"{gpu_memory_limit_mib}MiB", "cpu": "16GiB"}}
    model = AutoModelForCausalLM.from_pretrained(
        weights_path, dtype=dtype, device_map=placement,
        local_files_only=True, trust_remote_code=False, attn_implementation="sdpa", use_kernels=False,
        quantization_config=quantization, **placement_options,
    )
    model.eval()
    if cpu_staging:
        # The checkpoint stores input and output embeddings separately, but
        # from_pretrained has already verified and tied their equal weights.
        # Transferring both Python aliases can allocate the same huge matrix
        # twice. Temporarily detach the output alias and restore it unchanged.
        input_embedding = model.get_input_embeddings()
        output_embedding = model.get_output_embeddings()
        tied = output_embedding.weight is input_embedding.weight
        if tied:
            output_embedding.weight = None
        model.to(target)
        if tied:
            output_embedding.weight = input_embedding.weight
            if output_embedding.weight is not input_embedding.weight:
                raise RuntimeError("Failed to preserve tied embeddings during CPU staging.")
        model.hf_device_map = {"": str(target)}
    if gpu_memory_limit_mib is None:
        if any(parameter.device.type != target.type for parameter in model.parameters()):
            raise RuntimeError("Unexpected parameter placement in the loaded model.")
    else:
        device_map = model.hf_device_map
        if any(str(value) == "disk" for value in device_map.values()):
            raise RuntimeError("Unexpected disk offloading; only CPU offloading is permitted.")
        if not any(str(value).startswith("cuda") or isinstance(value, int) for value in device_map.values()):
            raise RuntimeError("The requested heterogeneous placement did not use the GPU.")
        if any(parameter.device.type not in ("cuda", "cpu", "meta") for parameter in model.parameters()):
            raise RuntimeError("Unexpected offloaded parameter placement.")
    actual_dtypes = {parameter.dtype for parameter in model.parameters()}
    if quantization is None:
        if actual_dtypes != {dtype}:
            raise RuntimeError(f"Requested {dtype}, but model parameter dtypes are {actual_dtypes}")
    else:
        import bitsandbytes as bnb

        layer_type = bnb.nn.Linear8bitLt if variant == "B2" else bnb.nn.Linear4bit
        weight_dtype = torch.int8 if variant == "B2" else torch.uint8
        quantized_layers = [layer for layer in model.modules() if isinstance(layer, layer_type)]
        if not quantized_layers or any(layer.weight.dtype != weight_dtype for layer in quantized_layers):
            raise RuntimeError(f"{variant} did not load the requested quantized weight representation.")
        quantized_weights = {id(layer.weight) for layer in quantized_layers}
        if any(p.dtype != dtype for p in model.parameters() if id(p) not in quantized_weights):
            raise RuntimeError(f"{variant} has unexpected non-quantized parameter precision.")
    return ReferenceModel(
        model, tokenizer, target, dtype, manifest["model_revision"], variant,
        quantization.to_dict() if quantization is not None else None,
        manifest["model"], gpu_memory_limit_mib, cpu_staging,
    )


def describe_reference(reference: ReferenceModel) -> dict:
    """Record actual loaded parameter types and quantized computation settings."""
    counts = Counter()
    devices = Counter()
    parameter_bytes = Counter()
    for parameter in reference.model.parameters():
        counts[str(parameter.dtype)] += 1
        devices[str(parameter.device)] += 1
        parameter_bytes[str(parameter.device)] += parameter.numel() * parameter.element_size()
    info = {
        "variant": reference.variant,
        "model_id": reference.model_id,
        "device_map": getattr(reference.model, "hf_device_map", {}),
        "parameter_tensor_devices": dict(devices),
        "parameter_bytes_by_current_device": dict(parameter_bytes),
        "gpu_memory_limit_mib": reference.gpu_memory_limit_mib,
        "cpu_staging": reference.cpu_staging,
        "model_revision": reference.revision,
        "non_quantized_dtype": str(reference.dtype),
        "parameter_tensor_dtypes": dict(counts),
        "quantization_config": reference.quantization_config,
        "quantized_linear_layers": 0,
        "compute_dtype": str(reference.dtype),
    }
    if reference.quantization_config is not None:
        import bitsandbytes as bnb

        layers = [layer for layer in reference.model.modules() if isinstance(
            layer, (bnb.nn.Linear8bitLt, bnb.nn.Linear4bit)
        )]
        info["quantized_linear_layers"] = len(layers)
        if reference.variant == "B3":
            compute_dtypes = sorted({str(layer.compute_dtype) for layer in layers})
            info["compute_dtype"] = ", ".join(compute_dtypes)
            if compute_dtypes != [str(reference.dtype)]:
                raise RuntimeError(f"Unexpected NF4 computation dtypes: {compute_dtypes}")
        elif reference.variant == "B2":
            info["compute_dtype"] = "INT8 matmul with FP16 activation quantization and outlier path"
    return info


def format_chat(reference: ReferenceModel, messages: Sequence[dict[str, str]]) -> str:
    """Render Qwen's official chat template with its empty thinking block."""
    return reference.tokenizer.apply_chat_template(
        list(messages), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def encode_raw(reference: ReferenceModel, text: str) -> list[int]:
    """Encode literal text without a chat template or added special tokens."""
    return reference.tokenizer.encode(text, add_special_tokens=False)


def encode_chat(reference: ReferenceModel, messages: Sequence[dict[str, str]]) -> list[int]:
    """Encode a conversational prompt, including its assistant generation prefix."""
    return encode_raw(reference, format_chat(reference, messages))


def _input_ids(reference: ReferenceModel, token_ids: Sequence[int]) -> torch.Tensor:
    if not token_ids:
        raise ValueError("A prompt must contain at least one token.")
    return torch.tensor([list(token_ids)], dtype=torch.long, device=reference.device)


@torch.inference_mode()
def generate_greedy(
    reference: ReferenceModel, prompt_ids: Sequence[int], max_new_tokens: int = 32
) -> GenerationResult:
    """Greedy continuation of explicitly prepared raw or chat token IDs."""
    return _generate(reference, prompt_ids, max_new_tokens, False, 1.0, 1.0)


@torch.inference_mode()
def generate_stochastic(
    reference: ReferenceModel,
    prompt_ids: Sequence[int],
    max_new_tokens: int = 32,
    *,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 0,
) -> GenerationResult:
    """Sample with temperature and nucleus sampling, restoring the caller's RNG state."""
    if temperature <= 0 or not 0 < top_p <= 1:
        raise ValueError("temperature must be positive and top_p must be in (0, 1].")
    devices = []
    if reference.device.type == "cuda":
        devices = [reference.device.index if reference.device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(seed)
        return _generate(reference, prompt_ids, max_new_tokens, True, temperature, top_p)


def _generate(
    reference: ReferenceModel,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
) -> GenerationResult:
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive.")
    inputs = _input_ids(reference, prompt_ids)
    output = reference.model.generate(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        top_k=0 if do_sample else None,
        use_cache=True,
    )
    continuation = output[0, inputs.shape[1]:].tolist()
    text = reference.tokenizer.decode(continuation, skip_special_tokens=True)
    eos_ids = reference.model.generation_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    finish_reason = "eos" if continuation and continuation[-1] in (eos_ids or []) else "length"
    return GenerationResult(text, continuation, finish_reason)


def _normalized_log_probs(logits: torch.Tensor) -> torch.Tensor:
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    # Correct residual FP32 normalization error, including the CPU AVX2 kernel.
    return log_probs - torch.logsumexp(log_probs, dim=-1, keepdim=True)


@torch.inference_mode()
def next_token_log_probs(
    reference: ReferenceModel, prompt_ids: Sequence[int], *, use_cache: bool = False
) -> torch.Tensor:
    """Return an FP32 CPU vector of log P(token | prompt) over the model vocabulary."""
    inputs = _input_ids(reference, prompt_ids)
    logits = reference.model(input_ids=inputs, use_cache=use_cache, logits_to_keep=1).logits
    return _normalized_log_probs(logits[0, -1]).cpu()


def top_k_tokens(reference: ReferenceModel, log_probs: torch.Tensor, k: int = 5) -> list[dict]:
    """Decode top-k entries from the original, untruncated distribution."""
    if log_probs.ndim != 1 or not 1 <= k <= log_probs.numel():
        raise ValueError("Expected a one-dimensional vocabulary vector and valid k.")
    values, ids = log_probs.topk(k)
    return [
        {
            "token_id": token_id,
            "token": reference.tokenizer.convert_ids_to_tokens(token_id),
            "text": reference.tokenizer.decode([token_id], skip_special_tokens=False),
            "probability": value.exp().item(),
            "log_probability": value.item(),
        }
        for value, token_id in zip(values, ids.tolist())
    ]


@torch.inference_mode()
def continuation_log_probs(
    reference: ReferenceModel, prompt_ids: Sequence[int], continuation_ids: Sequence[int]
) -> torch.Tensor:
    """Return FP32 [continuation length, vocab] log probabilities via teacher forcing.

    Row i predicts continuation_ids[i] conditioned on the prompt and preceding
    continuation tokens. Call encode_raw for a text continuation, or supply
    exact token IDs when controlling token boundaries.
    """
    if not continuation_ids:
        raise ValueError("A continuation must contain at least one token.")
    if not prompt_ids:
        raise ValueError("A prompt must contain at least one token.")
    inputs = _input_ids(reference, [*prompt_ids, *continuation_ids[:-1]])
    positions = torch.arange(
        len(prompt_ids) - 1, inputs.shape[1], device=reference.device
    )
    logits = reference.model(
        input_ids=inputs, use_cache=False, logits_to_keep=positions
    ).logits[0]
    return _normalized_log_probs(logits).cpu()


@torch.inference_mode()
def position_log_probs(
    reference: ReferenceModel, token_ids: Sequence[int], position: int
) -> torch.Tensor:
    """Score the token after a specific input position with the full input present."""
    inputs = _input_ids(reference, token_ids)
    if not 0 <= position < inputs.shape[1]:
        raise ValueError("Position must index an input token.")
    positions = torch.tensor([position], device=reference.device)
    logits = reference.model(input_ids=inputs, use_cache=False, logits_to_keep=positions).logits
    return _normalized_log_probs(logits[0, 0]).cpu()
