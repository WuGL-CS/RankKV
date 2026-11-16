"""Resolve production guard-on answers from complete raw traces.

Replay takes generated tokens only. Reference answers enter scoring after the
guard decision, and the fallback is the matching bare-host prediction.
"""
from __future__ import annotations

from copy import deepcopy


def resolve_rankkv(raw, host, frozen, tokenizer, stops):
    from longbench_guard_on.core import replay
    for key in ('sample_id', 'input_sha256', 'keep_ratio'):
        if raw[key] != host[key]:
            raise ValueError('Guard fallback identity mismatch: ' + key)
    decision = replay(tokenizer, raw['generated_token_ids'], frozen['max_new_tokens'], stops)
    final = host if decision['triggered'] else raw
    result = deepcopy(raw)
    result.update(raw_pred=raw['pred'], raw_generated_token_ids=raw['generated_token_ids'],
                  raw_score=raw['score'], pred=final['pred'],
                  generated_token_ids=final['generated_token_ids'],
                  generated_tokens=final['generated_tokens'], stop_reason=final['stop_reason'],
                  score=final['score'], guard=decision, guard_primary='production_v2_on',
                  fallback_variant=host['variant'] if decision['triggered'] else None,
                  cost_scope='complete raw reranking generation; excludes live early-stop/fallback system cost')
    return result
