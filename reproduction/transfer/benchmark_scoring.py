"""Native-runner scoring; keep LongBench and RULER reference semantics distinct."""
import ast
import functools
import importlib.util
import re

from longbench_common import CODE,score as longbench_score

RULER=CODE/'third_party/ruler_official'


@functools.lru_cache(None)
def ruler_metric():
    path=RULER/'scripts/eval/synthetic/constants.py'
    spec=importlib.util.spec_from_file_location('official_ruler_metrics',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    # Execute the exact upstream pure function, without executing its CLI,
    # downloading NLTK data, or importing the unrelated NeMo ASR dependency.
    source=ast.parse((RULER/'scripts/eval/evaluate.py').read_text())
    function=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='postprocess_pred')
    namespace={'re':re}
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(RULER/'scripts/eval/evaluate.py'),'exec'),namespace)
    return module,namespace['postprocess_pred']


def aggregate_ruler(task, predictions, references):
    """Return the official task score on the 0–100 scale."""
    from ruler13.metrics import aggregate
    return aggregate(task, predictions, references)


def score(frozen, prediction):
    """Return one input's score before task-level rounding."""
    if frozen.get('benchmark') == 'ruler':
        from ruler13.metrics import contribution
        return contribution(frozen['ruler_task'], prediction, frozen['answers'])['score']
    return longbench_score(frozen['dataset'], prediction, frozen['answers'], frozen['all_classes'])
