from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from model.attention_hook import _get_model_layers, extract_token_attention
from rankkv.algorithm import rankkv_single_layer
from rankkv.info_value import combine_value_scores, compute_info_value_scores, minmax_norm
from scripts.extract_attention import build_context_token_mask


@dataclass(frozen=True)
class LayerSignals:
    context_mask: np.ndarray
    token_ids: np.ndarray
    surf: np.ndarray
    layer_a: dict[int, np.ndarray]
    layer_vnorm: dict[int, np.ndarray]


def _compute_row_entropy(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    return -(matrix * np.log(np.clip(matrix, 1e-12, 1.0))).sum(axis=1)


def _context_indices(context_mask: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(context_mask, dtype=bool))[0]


def _normalize_attention_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    total = float(scores.sum())
    if total <= 0:
        return np.zeros_like(scores)
    return scores / total


def _protected_context_positions(n_context: int, sink_size: int, local_size: int) -> set[int]:
    sink = set(range(min(sink_size, n_context)))
    local_start = max(0, n_context - local_size)
    local = set(range(local_start, n_context))
    return sink | local


def _middle_context_positions(n_context: int, sink_size: int, local_size: int) -> list[int]:
    protected = _protected_context_positions(n_context, sink_size, local_size)
    return [idx for idx in range(n_context) if idx not in protected]


def _budget_for_context(n_context: int, budget_ratio: float, sink_size: int, local_size: int) -> tuple[set[int], list[int], int]:
    if not (0 < budget_ratio <= 1.0):
        raise ValueError(f"budget_ratio must be in (0, 1], got {budget_ratio}")
    protected = _protected_context_positions(n_context, sink_size, local_size)
    middle = _middle_context_positions(n_context, sink_size, local_size)
    total_budget = max(1, int(n_context * budget_ratio))
    total_budget = min(total_budget, n_context)
    middle_budget = max(0, total_budget - len(protected))
    middle_budget = min(middle_budget, len(middle))
    return protected, middle, middle_budget


def _top_budget_indices(scores: np.ndarray, candidate_positions: list[int], budget: int) -> np.ndarray:
    if budget <= 0:
        return np.array([], dtype=int)
    candidate_scores = np.asarray(scores, dtype=float)[candidate_positions]
    chosen = np.argpartition(candidate_scores, -budget)[-budget:]
    return np.asarray([candidate_positions[idx] for idx in chosen], dtype=int)


def _build_keep_mask(n_context: int, keep_positions: set[int] | np.ndarray | list[int]) -> np.ndarray:
    keep_mask = np.zeros(n_context, dtype=bool)
    keep_mask[list(keep_positions)] = True
    return keep_mask


def compute_layer_signals(
    model,
    tokenizer,
    prompt: str,
    max_length: int,
    context_char_start: int,
    context_char_end: int,
) -> LayerSignals:
    _, layer_attns, _, layer_vnorms = extract_token_attention(
        model,
        tokenizer,
        prompt,
        return_attentions=True,
        return_vnorms=True,
        max_length=max_length,
    )
    encoded = tokenizer(prompt, truncation=True, max_length=max_length, return_offsets_mapping=True)
    offsets = np.asarray(encoded["offset_mapping"], dtype=np.int64)
    context_mask = build_context_token_mask(offsets, context_char_start, context_char_end)
    token_ids = np.asarray(encoded["input_ids"])[context_mask]
    context_indices = _context_indices(context_mask)

    surf = None
    layer_a: dict[int, np.ndarray] = {}
    layer_vnorm: dict[int, np.ndarray] = {}

    for layer_idx in sorted(layer_attns):
        matrix = layer_attns[layer_idx].numpy()
        scores = matrix.sum(axis=0)[context_mask]
        layer_a[layer_idx] = _normalize_attention_scores(scores)
        if layer_idx == 0:
            entropy = _compute_row_entropy(matrix)[context_mask]
            surf = compute_info_value_scores(token_ids.tolist(), entropy)
        raw_vnorm = layer_vnorms.get(layer_idx)
        if raw_vnorm is None:
            layer_vnorm[layer_idx] = np.zeros(len(context_indices), dtype=float)
        else:
            layer_vnorm[layer_idx] = minmax_norm(np.asarray(raw_vnorm, dtype=float)[context_mask])

    if surf is None:
        raise ValueError("Layer-0 surface value was not captured")

    return LayerSignals(
        context_mask=np.asarray(context_mask, dtype=bool),
        token_ids=np.asarray(token_ids),
        surf=np.asarray(surf, dtype=float),
        layer_a=layer_a,
        layer_vnorm=layer_vnorm,
    )


def select_global_keep(
    signals: LayerSignals,
    budget_ratio: float,
    strategy: str,
    alpha: float = 0.5,
    delta: float = 0.9,
    sink_size: int = 4,
    local_size: int = 8,
    rng_seed: int | None = None,
) -> np.ndarray:
    if strategy not in {"h2o_global", "rankkv_global", "random_global"}:
        raise ValueError(f"Unsupported global strategy: {strategy}")

    n_context = len(signals.surf)
    protected, middle, middle_budget = _budget_for_context(n_context, budget_ratio, sink_size, local_size)
    layer_ids = sorted(signals.layer_a)
    mean_a = np.mean([signals.layer_a[layer_idx] for layer_idx in layer_ids], axis=0)
    mean_vnorm = np.mean([signals.layer_vnorm[layer_idx] for layer_idx in layer_ids], axis=0)
    value = combine_value_scores(signals.surf, mean_vnorm, alpha=alpha)

    if strategy == "h2o_global":
        chosen = _top_budget_indices(mean_a, middle, middle_budget)
    elif strategy == "random_global":
        rng = np.random.default_rng(rng_seed if rng_seed is not None else 42)
        if middle_budget > 0 and len(middle) > 0:
            picks = rng.choice(len(middle), size=min(middle_budget, len(middle)), replace=False)
            chosen = np.asarray([middle[int(idx)] for idx in picks], dtype=int)
        else:
            chosen = np.array([], dtype=int)
    else:
        chosen_mid = rankkv_single_layer(mean_a[middle], value[middle], middle_budget, delta=delta) if middle_budget > 0 else []
        chosen = np.asarray([middle[idx] for idx in chosen_mid], dtype=int)

    keep = protected | set(map(int, chosen))
    return _build_keep_mask(n_context, keep)


def select_layerwise_keep(
    signals: LayerSignals,
    budget_ratio: float,
    strategy: str,
    alpha: float = 0.5,
    per_layer_alpha: dict[int, float] | None = None,
    delta: float = 0.9,
    sink_size: int = 4,
    local_size: int = 8,
    rng_seed: int | None = None,
) -> dict[int, np.ndarray]:
    if strategy not in {"h2o_layerwise", "rankkv_layerwise", "random_layerwise"}:
        raise ValueError(f"Unsupported layer-wise strategy: {strategy}")

    n_context = len(signals.surf)
    protected, middle, middle_budget = _budget_for_context(n_context, budget_ratio, sink_size, local_size)
    rng = np.random.default_rng(rng_seed if rng_seed is not None else 42)

    def select_one(layer_idx: int) -> tuple[int, np.ndarray]:
        layer_a = signals.layer_a[layer_idx]
        if strategy == "h2o_layerwise":
            chosen = _top_budget_indices(layer_a, middle, middle_budget)
        elif strategy == "random_layerwise":
            if middle_budget > 0 and len(middle) > 0:
                # use a layer-specific permutation derived from the seeded rng so each layer differs
                picks = rng.choice(len(middle), size=min(middle_budget, len(middle)), replace=False)
                chosen = np.asarray([middle[int(idx)] for idx in picks], dtype=int)
            else:
                chosen = np.array([], dtype=int)
        else:
            effective_alpha = per_layer_alpha[layer_idx] if per_layer_alpha and layer_idx in per_layer_alpha else alpha
            value = combine_value_scores(signals.surf, signals.layer_vnorm[layer_idx], alpha=effective_alpha)
            chosen_mid = rankkv_single_layer(layer_a[middle], value[middle], middle_budget, delta=delta) if middle_budget > 0 else []
            chosen = np.asarray([middle[idx] for idx in chosen_mid], dtype=int)
        keep = protected | set(map(int, chosen))
        return layer_idx, _build_keep_mask(n_context, keep)

    # NOTE: random selection uses a shared rng; thread pool would race. Use sequential when random.
    if strategy == "random_layerwise":
        results = [select_one(layer_idx) for layer_idx in sorted(signals.layer_a)]
    else:
        with ThreadPoolExecutor() as pool:
            results = pool.map(select_one, sorted(signals.layer_a))
    return dict(results)


def context_keep_to_token_mask(context_mask: np.ndarray, context_keep_mask: np.ndarray) -> np.ndarray:
    token_mask = np.ones(len(context_mask), dtype=bool)
    context_positions = _context_indices(context_mask)
    token_mask[context_positions] = np.asarray(context_keep_mask, dtype=bool)
    return token_mask


def build_attention_mask(input_ids: torch.Tensor, token_keep_mask: np.ndarray) -> torch.Tensor:
    mask = torch.ones_like(input_ids, dtype=torch.long)
    mask[:, ~torch.as_tensor(token_keep_mask, dtype=torch.bool, device=input_ids.device)] = 0
    return mask


def generate_with_global_mask(
    model,
    tokenizer,
    prompt: str,
    context_mask: np.ndarray,
    context_keep_mask: np.ndarray,
    max_length: int,
    max_new_tokens: int,
) -> str:
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, truncation=True, max_length=max_length, return_tensors="pt").to(device)
    token_keep_mask = context_keep_to_token_mask(context_mask, context_keep_mask)
    attention_mask = build_attention_mask(inputs["input_ids"], token_keep_mask)
    with torch.no_grad():
        output = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


def _layerwise_token_masks(
    context_mask: np.ndarray,
    layer_keep_sets: dict[int, np.ndarray],
    device: torch.device,
) -> dict[int, torch.Tensor]:
    masks = {}
    for layer_idx, context_keep in layer_keep_sets.items():
        token_keep = context_keep_to_token_mask(context_mask, context_keep)
        masks[layer_idx] = torch.as_tensor(token_keep, dtype=torch.bool, device=device)
    return masks


def _apply_key_keep_mask(
    attention_mask: torch.Tensor | None,
    token_keep_mask: torch.Tensor,
    dtype: torch.dtype,
    query_length: int,
) -> torch.Tensor:
    key_length = attention_mask.shape[-1] if attention_mask is not None else query_length
    min_dtype = torch.finfo(dtype).min
    if attention_mask is None:
        attention_mask = torch.zeros((1, 1, query_length, key_length), dtype=dtype, device=token_keep_mask.device)
        blocked = torch.triu(torch.ones((query_length, key_length), dtype=torch.bool, device=token_keep_mask.device), diagonal=1)
        attention_mask[:, :, blocked] = min_dtype
    else:
        attention_mask = attention_mask.clone()
    if key_length > token_keep_mask.shape[0]:
        keep_mask = torch.ones(key_length, dtype=torch.bool, device=token_keep_mask.device)
        keep_mask[: token_keep_mask.shape[0]] = token_keep_mask
    else:
        keep_mask = token_keep_mask[:key_length]
    attention_mask[..., ~keep_mask] = min_dtype
    return attention_mask


def generate_with_layerwise_masks(
    model,
    tokenizer,
    prompt: str,
    context_mask: np.ndarray,
    layer_keep_sets: dict[int, np.ndarray],
    max_length: int,
    max_new_tokens: int,
) -> str:
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, truncation=True, max_length=max_length, return_tensors="pt").to(device)
    layer_token_masks = _layerwise_token_masks(context_mask, layer_keep_sets, device)
    hooks = []

    def make_pre_hook(layer_idx: int):
        def pre_hook(_module, args, kwargs):
            token_keep = layer_token_masks.get(layer_idx)
            if token_keep is None:
                return args, kwargs
            attention_mask = kwargs.get("attention_mask", None)
            hidden_states = kwargs.get("hidden_states", args[0] if args else None)
            dtype = hidden_states.dtype if hidden_states is not None else torch.float16
            query_length = hidden_states.shape[1] if hidden_states is not None else token_keep.shape[0]
            kwargs["attention_mask"] = _apply_key_keep_mask(attention_mask, token_keep, dtype, query_length)
            return args, kwargs
        return pre_hook

    for layer_idx, layer in enumerate(_get_model_layers(model)):
        hooks.append(layer.self_attn.register_forward_pre_hook(make_pre_hook(layer_idx), with_kwargs=True))

    try:
        with torch.no_grad():
            output = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=torch.ones_like(inputs["input_ids"]),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=False,
            )
    finally:
        for hook in hooks:
            hook.remove()

    generated = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


def run_full_kv_chunked_generation(
    model,
    tokenizer,
    prompt: str,
    max_length: int,
    max_new_tokens: int,
    prefill_chunk_size: int = 256,
) -> str:
    """Full KV: sdpa-friendly forward, chunked prefill + greedy decode (no eviction).

    Mirrors ``real_dynamic`` cache_position + DynamicCache API; does not materialize attentions.
    """
    device = next(model.parameters()).device
    enc = tokenizer(prompt, truncation=True, max_length=max_length, return_tensors="pt")
    prompt_ids = enc["input_ids"].to(device)
    prompt_len = int(prompt_ids.shape[1])
    if prompt_len == 0:
        return ""
    cache = DynamicCache()
    last_logits = None
    chunk = max(1, int(prefill_chunk_size))
    with torch.no_grad():
        for t0 in range(0, prompt_len, chunk):
            t1 = min(prompt_len, t0 + chunk)
            tok = prompt_ids[:, t0:t1]
            cache_pos = torch.arange(t0, t1, device=device, dtype=torch.long)
            outputs = model(
                input_ids=tok,
                past_key_values=cache,
                cache_position=cache_pos,
                position_ids=cache_pos.unsqueeze(0),
                use_cache=True,
                output_attentions=False,
                return_dict=True,
            )
            cache = outputs.past_key_values
            last_logits = outputs.logits
        if last_logits is None:
            return ""
        next_token = torch.argmax(last_logits[:, -1, :], dim=-1, keepdim=True)
        generated_ids: list[int] = []
        for step in range(max_new_tokens):
            generated_ids.append(int(next_token.item()))
            abs_pos = prompt_len + step
            cache_pos = torch.tensor([abs_pos], device=device, dtype=torch.long)
            outputs = model(
                input_ids=next_token,
                past_key_values=cache,
                cache_position=cache_pos,
                position_ids=cache_pos.unsqueeze(0),
                use_cache=True,
                output_attentions=False,
                return_dict=True,
            )
            cache = outputs.past_key_values
            last_logits = outputs.logits
            next_token = torch.argmax(last_logits[:, -1, :], dim=-1, keepdim=True)
    return tokenizer.decode(generated_ids, skip_special_tokens=True)


def simulate_kv_compression(
    model,
    tokenizer,
    prompt: str,
    context_char_start: int,
    context_char_end: int,
    budget_ratio: float,
    strategy: str,
    alpha: float = 0.5,
    delta: float = 0.9,
    sink_size: int = 4,
    local_size: int = 8,
    max_length: int = 512,
    max_new_tokens: int = 50,
    prefill_chunk_size: int = 256,
) -> str:
    if strategy == "full_kv":
        text = run_full_kv_chunked_generation(
            model,
            tokenizer,
            prompt,
            max_length=max_length,
            max_new_tokens=max_new_tokens,
            prefill_chunk_size=prefill_chunk_size,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return text

    signals = compute_layer_signals(
        model,
        tokenizer,
        prompt,
        max_length=max_length,
        context_char_start=context_char_start,
        context_char_end=context_char_end,
    )
    if strategy in {"h2o_global", "rankkv_global", "random_global"}:
        keep = select_global_keep(
            signals,
            budget_ratio=budget_ratio,
            strategy=strategy,
            alpha=alpha,
            delta=delta,
            sink_size=sink_size,
            local_size=local_size,
        )
        return generate_with_global_mask(
            model,
            tokenizer,
            prompt,
            signals.context_mask,
            keep,
            max_length=max_length,
            max_new_tokens=max_new_tokens,
        )
    if strategy in {"h2o_layerwise", "rankkv_layerwise", "rankkv_layerwise_l0surf", "random_layerwise"}:
        per_layer_alpha = None
        base_strategy = strategy
        if strategy == "rankkv_layerwise_l0surf":
            # Layer 0: surf-only (α=1); all other layers: vnorm-only (α=0)
            n_layers = len(signals.layer_a)
            per_layer_alpha = {0: 1.0, **{i: 0.0 for i in range(1, n_layers)}}
            base_strategy = "rankkv_layerwise"
        layer_keep_sets = select_layerwise_keep(
            signals,
            budget_ratio=budget_ratio,
            strategy=base_strategy,
            alpha=alpha,
            per_layer_alpha=per_layer_alpha,
            delta=delta,
            sink_size=sink_size,
            local_size=local_size,
        )
        return generate_with_layerwise_masks(
            model,
            tokenizer,
            prompt,
            signals.context_mask,
            layer_keep_sets,
            max_length,
            max_new_tokens,
        )
    raise ValueError(f"Unsupported strategy: {strategy}")
