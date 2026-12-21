"""Model, host and sampling configuration for the summarization comparison."""
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(os.environ.get("RANKKV_RELEASE_ROOT", Path(__file__).resolve().parents[1])).resolve()
CODE = Path(__file__).resolve().parent
TASKS = ('qmsum', 'gov_report', 'arxiv')
HOSTS = ('h2o', 'snap', 'pyramid', 'ada')
ARMS = ('full', 'host', 'g4', 'fixed_lambda', 'value', 'criticalkv')
COUNTS = {150: (36, 57, 57), 200: (48, 76, 76), 250: (60, 95, 95), 300: (70, 115, 115)}
LAMBDAS = dict(zip(TASKS, (.1, .1, .3)))
MODELS = {
    'llama8b': dict(path=os.environ.get('RANKKV_LLAMA_MODEL', 'meta-llama/Llama-3.1-8B-Instruct'), dtype='float16', chunk=1024, gpus=1),
    'qwen25_14b': dict(path=os.environ.get('RANKKV_QWEN25_MODEL', 'Qwen/Qwen2.5-14B-Instruct'), dtype='float16', chunk=1024, gpus=1),
    'qwen3_32b': dict(path=os.environ.get('RANKKV_QWEN3_MODEL', 'Qwen/Qwen3-32B'), dtype='bfloat16', chunk=256, gpus=2),
}
STRATEGIES = dict(zip(HOSTS, ('rankkv_dynamic_per_layer', 'snap_rankkv_dynamic_per_layer',
                              'pyramid_rankkv_dynamic_per_layer', 'ada_snap_rankkv_dynamic_per_layer')))
METRICS = ('NativeScore', 'FactRecall_proxy', 'UnsupportedRate_proxy', 'Rep4', 'OutputLength', 'official_rouge_l')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)
