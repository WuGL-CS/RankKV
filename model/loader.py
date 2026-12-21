import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL_PATH = Path(os.environ.get("RANKKV_MODEL_PATH", "meta-llama/Llama-3.1-8B-Instruct"))


def _is_mistral_family_path(model_path: str) -> bool:
    """Heuristic: Mistral / Mistral-Nemo checkpoints need fix_mistral_regex on load."""
    name = Path(model_path).name.lower()
    return "mistral" in name or "nemo" in name


def load_model_and_tokenizer(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    attn_implementation: str = "eager",
    device_map: str | dict | None = None,
    max_memory: dict | None = None,
):
    """Load CausalLM + tokenizer.

    When ``device_map`` is set (e.g. ``\"auto\"`` for multi-GPU), do **not** call
    ``model.to(device)`` — weights stay sharded across visible CUDA devices.

    ``max_memory`` (e.g. ``{0: \"36GiB\", 1: \"36GiB\"}``) reserves activation
    headroom on dual-GPU 32B runs so streaming attention does not OOM.
    """
    model_path = str(model_path)
    tok_kwargs: dict = {}
    if _is_mistral_family_path(model_path):
        # Avoid HF tokenizer regex warnings / incorrect splits on Tekken (Nemo).
        tok_kwargs["fix_mistral_regex"] = True
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, **tok_kwargs)
    except TypeError:
        # Older transformers without fix_mistral_regex kwarg.
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict = {
        "torch_dtype": dtype,
        "attn_implementation": attn_implementation,
        "low_cpu_mem_usage": True,
    }
    if device_map is not None:
        load_kwargs["device_map"] = device_map
        if max_memory is not None:
            load_kwargs["max_memory"] = max_memory
    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    if device_map is None:
        model.to(device)
    model.eval()
    return model, tokenizer


def default_dual_gpu_max_memory(reserve_gib: float = 10.0) -> dict[int, str]:
    """Leave ``reserve_gib`` free per visible CUDA device for activations / attn."""
    out: dict[int, str] = {}
    if not torch.cuda.is_available():
        return out
    for i in range(torch.cuda.device_count()):
        total = torch.cuda.get_device_properties(i).total_memory / (1024**3)
        usable = max(8.0, total - reserve_gib)
        out[i] = f"{usable:.0f}GiB"
    return out
