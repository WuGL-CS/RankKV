"""The paper's frozen length-scaled Rep4 restart, without reference answers.

End checks use the actual generated length. An EOS at the midpoint skips
the midpoint check and proceeds directly to the final check.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re


@dataclass(frozen=True)
class GuardConfig:
    version: int = 2
    tau_mode: str = 'length'
    tau_0: float = .3
    l_ref: int = 128
    beta: float = .15
    tau_max: float = .65

    def threshold(self, length):
        return max(self.tau_0, min(self.tau_max,
            self.tau_0+self.beta*math.log2(max(1, int(length))/self.l_ref)))

    def dictionary(self):
        return asdict(self)


PRODUCTION = GuardConfig()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def production_evidence(repository):
    root = Path(repository)
    config = root/'reproduction/transfer/assets/decode_guard_tau_length_config.json'
    raw = json.loads(config.read_text())
    if any(raw.get(k) != v for k, v in PRODUCTION.dictionary().items()
           if k not in ('version',)):
        raise ValueError('Production threshold config changed; review the paper before proceeding')
    return dict(config_path=str(config), config_sha256=sha(config),
        guard=PRODUCTION.dictionary(),
        end_threshold_length='actual_generated_tokens', comparator='strict_greater_than',
        eos_before_mid=True, fallback='matching_bare_host_from_scratch_once')


def repetition4(text):
    words = re.sub(r'[^\w\s]', ' ', (text or '').lower()).split()
    grams = [tuple(words[i:i+4]) for i in range(len(words)-3)]
    return 1.-len(set(grams))/len(grams) if grams else 0.


class DecodeGuard:
    """Same detector for offline token replay and live, early-stop generation."""
    def __init__(self, tokenizer, max_new_tokens, stop_token_ids, config=PRODUCTION):
        if int(max_new_tokens) < 1:
            raise ValueError('Invalid generation limit')
        self.tokenizer = tokenizer
        self.limit = int(max_new_tokens)
        self.mid = max(1, self.limit//2)
        self.stops = frozenset(stop_token_ids)
        self.config = config
        self.checks = []
        self.trigger = None
        self.ended = False

    def _check(self, ids, phase):
        rep4 = repetition4(self.tokenizer.decode(ids, skip_special_tokens=True))
        tau = self.config.threshold(len(ids))
        check = dict(phase=phase, generated_tokens=len(ids), rep4=rep4, tau=tau,
            triggered=rep4 > tau)
        self.checks.append(check)
        if check['triggered']:
            self.trigger = check
        return check['triggered']

    def observe(self, ids):
        if self.ended:
            raise ValueError('Guard already finished')
        if self.trigger:
            raise ValueError('Generation continued after guard trigger')
        if not ids or len(ids)>self.limit:
            raise ValueError('Invalid generated prefix')
        if ids[-1] in self.stops:
            return False
        return self._check(ids, 'mid') if len(ids)==self.mid else False

    def finish(self, ids):
        if self.ended:
            raise ValueError('Guard already finished')
        if not self.trigger and ids:
            self._check(ids, 'end')
        self.ended = True
        return self.decision()

    def decision(self):
        return dict(config=self.config.dictionary(), triggered=self.trigger is not None,
            phase=self.trigger['phase'] if self.trigger else '',
            step=self.trigger['generated_tokens'] if self.trigger else None,
            checks=list(self.checks))


def replay(tokenizer, ids, max_new_tokens, stop_token_ids):
    """Only generated tokens/config enter this function; no quality oracle."""
    ids = list(ids)
    stops = frozenset(stop_token_ids)
    if (not ids or len(ids)>max_new_tokens or any(t in stops for t in ids[:-1])
            or (ids[-1] not in stops and len(ids)!=max_new_tokens)):
        raise ValueError('Trace is not a complete EOS/length-terminated generation')
    guard = DecodeGuard(tokenizer, max_new_tokens, stops)
    if len(ids)>=guard.mid and guard.observe(ids[:guard.mid]):
        return guard.finish(ids[:guard.mid])
    return guard.finish(ids)
