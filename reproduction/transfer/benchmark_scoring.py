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


def aggregate_ruler(task,predictions,references):
    module,postprocess=ruler_metric()
    key={'niah_multikey_1':'niah','vt':'variable_tracking'}[task]
    config=module.TASKS[key]
    return config['metric_fn']([postprocess(p,config) for p in predictions],references)


def score(frozen,prediction):
    if frozen.get('benchmark')=='ruler':
        # Both selected tasks have either 1 or 5 references, so the upstream
        # two-decimal percentage rounding is exact for each sample as well.
        return aggregate_ruler(frozen['ruler_task'],[prediction],[frozen['answers']])/100
    return longbench_score(frozen['dataset'],prediction,frozen['answers'],frozen['all_classes'])
