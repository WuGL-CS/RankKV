from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch


def _get_model_layers(model) -> Iterable:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise AttributeError("Unsupported model structure: expected model.model.layers")


def _extract_attention_tensor(output) -> torch.Tensor | None:
    if isinstance(output, tuple):
        for candidate in output[1:]:
            if isinstance(candidate, torch.Tensor) and candidate.ndim in {3, 4}:
                return candidate
    if hasattr(output, "attn_weights") and isinstance(output.attn_weights, torch.Tensor):
        return output.attn_weights
    return None


def register_attention_hooks(model, hook_factory):
    hooks = []
    for layer_idx, layer in enumerate(_get_model_layers(model)):
        hooks.append(layer.self_attn.register_forward_hook(hook_factory(layer_idx)))
    return hooks


def _normalize_layer_attention(attn: torch.Tensor) -> torch.Tensor:
    if attn.ndim == 4:
        attn = attn[0]
    if attn.ndim == 3:
        attn = attn.mean(dim=0)
    if attn.ndim != 2:
        raise ValueError(f"Expected attention tensor with 2/3/4 dims, got {attn.ndim}")
    return attn.float()


def aggregate_attention(layer_attns: dict[int, torch.Tensor], num_tokens: int | None = None) -> np.ndarray:
    if not layer_attns:
        raise ValueError("layer_attns is empty")

    a_sum = None
    n_layers = 0
    for layer_idx in sorted(layer_attns):
        matrix = _normalize_layer_attention(layer_attns[layer_idx])
        if num_tokens is not None and matrix.shape != (num_tokens, num_tokens):
            raise ValueError(
                f"Layer {layer_idx} has shape {tuple(matrix.shape)}, expected {(num_tokens, num_tokens)}"
            )
        layer_a = matrix.sum(dim=0)
        a_sum = layer_a if a_sum is None else a_sum + layer_a
        n_layers += 1

    a = a_sum / n_layers
    total = float(a.sum())
    if total <= 0:
        raise ValueError("Aggregated attention sum must be positive")
    return (a / total).numpy()


def extract_token_attention(
    model,
    tokenizer,
    text: str,
    return_attentions: bool = False,
    return_vnorms: bool = False,
    max_length: int | None = None,
):
    device = next(model.parameters()).device
    tokenizer_kwargs = {"return_tensors": "pt"}
    if max_length is not None:
        tokenizer_kwargs.update({"truncation": True, "max_length": max_length})
    inputs = tokenizer(text, **tokenizer_kwargs).to(device)
    token_ids = inputs["input_ids"][0].detach().cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    num_tokens = len(token_ids)

    layer_a_cache: dict[int, torch.Tensor] = {}
    layer_matrix_cache: dict[int, torch.Tensor] = {} if return_attentions else None
    layer_vnorm_cache: dict[int, np.ndarray] = {} if return_vnorms else None

    def make_hook(layer_idx: int):
        def hook(_module, _inputs, output):
            attn = _extract_attention_tensor(output)
            if attn is None:
                return
            matrix = _normalize_layer_attention(attn.detach().cpu())
            if matrix.shape != (num_tokens, num_tokens):
                raise ValueError(
                    f"Layer {layer_idx} has shape {tuple(matrix.shape)}, expected {(num_tokens, num_tokens)}"
                )
            layer_a_cache[layer_idx] = matrix.sum(dim=0)
            if return_attentions:
                layer_matrix_cache[layer_idx] = matrix.float()
        return hook

    vnorm_pre_hooks = []
    if return_vnorms:
        def make_vnorm_hook(layer_idx: int):
            def pre_hook(module, args, kwargs):
                hs = kwargs.get("hidden_states", None)
                if hs is None and len(args) > 0:
                    hs = args[0]
                if hs is not None:
                    v = module.v_proj(hs)
                    layer_vnorm_cache[layer_idx] = (
                        v.detach().cpu().float().squeeze(0).norm(dim=-1).numpy()
                    )
                return None
            return pre_hook
        for idx, layer in enumerate(_get_model_layers(model)):
            vnorm_pre_hooks.append(
                layer.self_attn.register_forward_pre_hook(make_vnorm_hook(idx), with_kwargs=True)
            )

    hooks = register_attention_hooks(model, make_hook)
    try:
        with torch.no_grad():
            outputs = model(**inputs, output_attentions=True, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
        for hook in vnorm_pre_hooks:
            hook.remove()

    if len(layer_a_cache) == 0 and getattr(outputs, "attentions", None) is not None:
        for layer_idx, attn in enumerate(outputs.attentions):
            if attn is None:
                continue
            matrix = _normalize_layer_attention(attn.detach().cpu())
            if matrix.shape != (num_tokens, num_tokens):
                raise ValueError(
                    f"Layer {layer_idx} has shape {tuple(matrix.shape)}, expected {(num_tokens, num_tokens)}"
                )
            layer_a_cache[layer_idx] = matrix.sum(dim=0)
            if return_attentions:
                layer_matrix_cache[layer_idx] = matrix.float()

    if not layer_a_cache:
        raise ValueError("No attention tensors were captured")

    a_sum = None
    for layer_idx in sorted(layer_a_cache):
        layer_a = layer_a_cache[layer_idx].float()
        a_sum = layer_a if a_sum is None else a_sum + layer_a
    a = a_sum / len(layer_a_cache)
    total = float(a.sum())
    if total <= 0:
        raise ValueError("Aggregated attention sum must be positive")
    a = (a / total).numpy()

    if return_attentions or return_vnorms:
        result = [a]
        if return_attentions:
            result.append(layer_matrix_cache)
        else:
            result.append(None)
        if return_attentions:
            result.append(tokens)
        else:
            result.append(None)
        if return_vnorms:
            result.append(layer_vnorm_cache)
        return tuple(result)
    return a
