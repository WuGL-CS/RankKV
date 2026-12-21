"""Input formatting and official LongBench v1 scoring."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import struct
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("RANKKV_RELEASE_ROOT", CODE.parents[1])).resolve()
sys.path.insert(0, str(ROOT))
DEPS = Path(os.environ.get('RANKKV_EXTRA_DEPS', CODE / 'vendor_deps'))
if DEPS.exists():
    sys.path.insert(0, str(DEPS))
VENDOR = CODE / 'third_party/longbench'
G4_EDGES, G4_TIERS = (0.24, 0.28, 0.32), (1.0, 0.95, 0.90, 0.85)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def ids_sha(ids):
    return hashlib.sha256(struct.pack(f'<{len(ids)}I', *ids)).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _load_module(name):
    spec = importlib.util.spec_from_file_location('longbench_official_' + name, VENDOR / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_scorer():
    # The official eval.py imports its sibling as a top-level "metrics".
    # Adding its directory to sys.path would shadow RankKV's eval package.
    previous = sys.modules.get("metrics")
    sys.modules["metrics"] = _load_module("metrics")
    try:
        return _load_module("eval")
    finally:
        if previous is None:
            sys.modules.pop("metrics", None)
        else:
            sys.modules["metrics"] = previous


_SCORER = None


def score(dataset, prediction, answers, all_classes):
    global _SCORER
    if _SCORER is None:
        _SCORER = _load_scorer()
    if dataset in ('trec', 'triviaqa', 'samsum', 'lsht'):
        prediction = prediction.lstrip('\n').split('\n')[0]
    if not answers:
        raise ValueError('Missing reference answers')
    return float(max(_SCORER.dataset2metric[dataset](prediction, answer, all_classes=all_classes)
                     for answer in answers))


def stop_ids(tokenizer, generation_config=None):
    result = set()
    for value in (getattr(tokenizer, 'eos_token_id', None),
                  getattr(generation_config, 'eos_token_id', None)):
        if isinstance(value, (list, tuple)):
            result.update(value)
        elif value is not None:
            result.add(value)
    vocab = tokenizer.get_vocab()
    for token in ('<|eot_id|>', '<|end_of_text|>'):
        if token in vocab:
            result.add(vocab[token])
    return tuple(sorted(int(x) for x in result))


def middle(ids, budget):
    if budget < 1:
        raise ValueError('No room for benchmark input')
    if len(ids) <= budget:
        return ids
    half = budget // 2
    return ids[:half] + ids[-(budget - half):]


def build_input(sample, tokenizer, max_length=16384):
    """Official task template; Llama chat wrapper except the official TREC exception.

    Truncation is applied before wrapping, with room reserved for the wrapper.
    The returned ids are supplied directly to both generation paths.
    """
    dataset = sample['dataset']
    template = read(VENDOR / 'dataset2prompt.json')[dataset]
    raw = template.format(**sample)
    raw_ids = tokenizer.encode(raw, add_special_tokens=False)

    def render(text):
        if dataset == 'trec':
            return tokenizer.encode(text, add_special_tokens=True)
        return tokenizer.apply_chat_template([{'role': 'user', 'content': text}],
            tokenize=True, add_generation_prompt=True)

    ids = render(raw)
    original_tokens = len(ids)
    budget = len(raw_ids)
    while len(ids) > max_length:
        budget -= max(1, len(ids) - max_length)
        raw = tokenizer.decode(middle(raw_ids, budget), skip_special_tokens=True)
        ids = render(raw)
    return dict(input_ids=ids, input_sha256=ids_sha(ids), prompt_tokens=len(ids),
                original_prompt_tokens=original_tokens, truncated=original_tokens > len(ids),
                prompt_text=tokenizer.decode(ids, skip_special_tokens=False))


def damage_group(full, host):
    if full < 0.5:
        return 'full_low'
    loss = full - host
    if loss >= 0.2 - 1e-12:
        return 'severe'
    if loss <= 0.05 + 1e-12:
        return 'preserved'
    return 'middle'


def check_sources(manifest):
    changed = [name for name, expected in manifest['source_sha256'].items()
               if not (ROOT / name).is_file() or sha(ROOT / name) != expected]
    if changed:
        raise ValueError('Frozen source changed: ' + ', '.join(changed))
