"""GPU e2e parity: batch vs per_layer prefill eviction schedule."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.longbench import get_sample_id, load_longbench_samples
from eval.real_dynamic import PrefillParitySnapshot, run_real_dynamic_generation
from model.loader import DEFAULT_MODEL_PATH, load_model_and_tokenizer
from scripts.extract_attention import build_prompt

SUBSET_FILE = ROOT / "assets/subsets/qmsum_answerable_n20_seed42.txt"
pytestmark = pytest.mark.skipif(
    not os.environ.get("RANKKV_TEST_MODEL", "").strip(),
    reason="Set RANKKV_TEST_MODEL to a local checkpoint to run GPU parity tests.",
)


def _require_gpu() -> None:
    if not torch.cuda.is_available():
        pytest.fail(
            "GPU required for prefill schedule parity e2e. "
            "CUDA is not available on this machine."
        )


def _resolve_model_path() -> Path:
    env_path = os.environ.get("RANKKV_TEST_MODEL", "").strip()
    path = Path(env_path) if env_path else DEFAULT_MODEL_PATH
    if not path.exists():
        pytest.fail(
            f"Model not found at {path}. Set RANKKV_TEST_MODEL to a local Llama-3.1-8B path."
        )
    return path


def _load_qmsum_prompt(*, tokenizer, max_length: int) -> str:
    if not SUBSET_FILE.exists():
        pytest.fail(f"QMSum subset file missing: {SUBSET_FILE}")
    sample_id = SUBSET_FILE.read_text().strip().splitlines()[0].strip()
    samples = load_longbench_samples(n=200, dataset_name="qmsum", split="test")
    wanted = None
    for idx, sample in enumerate(samples):
        sid = get_sample_id(sample, default=f"sample_{idx:05d}")
        if sid == sample_id:
            wanted = sample
            break
    if wanted is None:
        pytest.fail(f"Sample id {sample_id} not found in QMSum loader")
    prompt, _, _ = build_prompt(
        wanted,
        tokenizer=tokenizer,
        max_length=max_length,
        truncation_mode="left",
    )
    if not prompt.strip():
        pytest.fail("Built empty prompt from QMSum sample")
    return prompt


def _run_pair(
    model,
    tokenizer,
    prompt: str,
    *,
    strategy: str,
    prefill_chunk_size: int,
    **kwargs,
) -> tuple[str, object, PrefillParitySnapshot, PrefillParitySnapshot]:
    snap_batch: list[PrefillParitySnapshot] = []
    snap_per_layer: list[PrefillParitySnapshot] = []
    common = dict(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        strategy=strategy,
        budget_ratio=0.5,
        overflow_ratio=0.10,
        alpha=0.7,
        delta=0.85,
        sink_size=4,
        local_size=512,
        max_length=8192,
        max_new_tokens=32,
        seed=42,
        prefill_chunk_size=prefill_chunk_size,
    )
    common.update(kwargs)
    text_batch, stats_batch = run_real_dynamic_generation(
        **common,
        prefill_eviction_schedule="batch",
        parity_snapshot_out=snap_batch,
    )
    text_per_layer, stats_per_layer = run_real_dynamic_generation(
        **common,
        prefill_eviction_schedule="per_layer",
        parity_snapshot_out=snap_per_layer,
    )
    assert snap_batch and snap_per_layer
    return (
        text_batch,
        stats_batch,
        snap_batch[0],
        text_per_layer,
        stats_per_layer,
        snap_per_layer[0],
    )


def _assert_parity(
    text_batch: str,
    stats_batch,
    snap_batch: PrefillParitySnapshot,
    text_per_layer: str,
    stats_per_layer,
    snap_per_layer: PrefillParitySnapshot,
) -> None:
    assert text_batch == text_per_layer, "generated text mismatch"
    assert stats_batch.budget_tokens == stats_per_layer.budget_tokens
    for layer_idx in snap_batch.keep_by_layer:
        np.testing.assert_array_equal(
            snap_batch.keep_by_layer[layer_idx],
            snap_per_layer.keep_by_layer[layer_idx],
            err_msg=f"keep_mask layer {layer_idx}",
        )
    assert snap_batch.cache_seq_lens == snap_per_layer.cache_seq_lens
    assert snap_batch.policy_cumulative_hash == snap_per_layer.policy_cumulative_hash
    assert snap_batch.last_logits_argmax == snap_per_layer.last_logits_argmax
    if stats_batch.ndcg_prefill_event is not None:
        assert stats_per_layer.ndcg_prefill_event is not None
        np.testing.assert_allclose(
            stats_batch.ndcg_prefill_event,
            stats_per_layer.ndcg_prefill_event,
            rtol=1e-5,
        )
    prefill_evicted_batch = stats_batch.evicted_tokens_total
    prefill_evicted_per_layer = stats_per_layer.evicted_tokens_total
    assert prefill_evicted_batch == prefill_evicted_per_layer


@pytest.fixture(scope="module")
def gpu_model_and_tokenizer():
    _require_gpu()
    model_path = _resolve_model_path()
    model, tokenizer = load_model_and_tokenizer(model_path, attn_implementation="eager")
    yield model, tokenizer
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def qmsum_prompt(gpu_model_and_tokenizer):
    _, tokenizer = gpu_model_and_tokenizer
    return _load_qmsum_prompt(tokenizer=tokenizer, max_length=8192)


def test_prefill_schedule_e2e_rankkv_chunk1024(gpu_model_and_tokenizer, qmsum_prompt):
    model, tokenizer = gpu_model_and_tokenizer
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    result = _run_pair(
        model, tokenizer, qmsum_prompt,
        strategy="rankkv_dynamic_per_layer",
        prefill_chunk_size=1024,
    )
    _assert_parity(*result)
    if torch.cuda.is_available():
        mem = torch.cuda.max_memory_allocated()
        assert mem > 0


def test_prefill_schedule_e2e_rankkv_chunk256(gpu_model_and_tokenizer, qmsum_prompt):
    model, tokenizer = gpu_model_and_tokenizer
    result = _run_pair(
        model, tokenizer, qmsum_prompt,
        strategy="rankkv_dynamic_per_layer",
        prefill_chunk_size=256,
    )
    _assert_parity(*result)


def test_prefill_schedule_e2e_h2o_chunk1024(gpu_model_and_tokenizer, qmsum_prompt):
    model, tokenizer = gpu_model_and_tokenizer
    result = _run_pair(
        model, tokenizer, qmsum_prompt,
        strategy="h2o_dynamic_per_layer",
        prefill_chunk_size=1024,
    )
    _assert_parity(*result)


def test_prefill_schedule_memory_per_layer_lower(gpu_model_and_tokenizer, qmsum_prompt):
    """Per-layer schedule should not use more peak memory than batch (5% margin)."""
    _require_gpu()
    model, tokenizer = gpu_model_and_tokenizer
    common = dict(
        model=model,
        tokenizer=tokenizer,
        prompt=qmsum_prompt,
        strategy="rankkv_dynamic_per_layer",
        budget_ratio=0.5,
        delta=0.85,
        local_size=512,
        max_length=8192,
        max_new_tokens=8,
        seed=42,
        prefill_chunk_size=1024,
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    run_real_dynamic_generation(**common, prefill_eviction_schedule="batch")
    torch.cuda.synchronize()
    mem_batch = torch.cuda.max_memory_allocated()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    run_real_dynamic_generation(**common, prefill_eviction_schedule="per_layer")
    torch.cuda.synchronize()
    mem_per_layer = torch.cuda.max_memory_allocated()

    assert mem_per_layer <= mem_batch * 1.05, (
        f"per_layer peak {mem_per_layer} > batch peak {mem_batch} * 1.05"
    )


def test_legacy_vs_batched_transfer_per_layer_schedule(
    gpu_model_and_tokenizer, qmsum_prompt
):
    """Compare legacy and batched_transfer_v1 with the same per_layer schedule.

    Only the device-to-host transfer timing changes. Text and keep masks must match.
    """
    model, tokenizer = gpu_model_and_tokenizer
    flag = "RANKKV_BATCHED_TRANSFER"
    snaps: dict[str, list] = {"legacy": [], "batched": []}
    texts: dict[str, str] = {}
    common = dict(
        model=model,
        tokenizer=tokenizer,
        prompt=qmsum_prompt,
        strategy="h2o_dynamic_per_layer",
        budget_ratio=0.5,
        overflow_ratio=0.10,
        alpha=0.7,
        delta=0.85,
        sink_size=4,
        local_size=512,
        max_length=8192,
        max_new_tokens=32,
        seed=42,
        prefill_chunk_size=1024,
        prefill_eviction_schedule="per_layer",
    )
    prev = os.environ.get(flag)
    try:
        for label, val in (("legacy", "0"), ("batched", "1")):
            os.environ[flag] = val
            snap_box: list[PrefillParitySnapshot] = []
            text, _stats = run_real_dynamic_generation(
                **common, parity_snapshot_out=snap_box
            )
            assert snap_box, f"missing parity snapshot for {label}"
            texts[label] = text
            snaps[label] = snap_box
    finally:
        if prev is None:
            os.environ.pop(flag, None)
        else:
            os.environ[flag] = prev

    assert texts["legacy"] == texts["batched"]
    a, b = snaps["legacy"][0], snaps["batched"][0]
    for layer_idx in a.keep_by_layer:
        np.testing.assert_array_equal(
            a.keep_by_layer[layer_idx],
            b.keep_by_layer[layer_idx],
            err_msg=f"keep_mask layer {layer_idx}",
        )
    assert a.cache_seq_lens == b.cache_seq_lens
    assert a.policy_cumulative_hash == b.policy_cumulative_hash
    assert a.last_logits_argmax == b.last_logits_argmax
