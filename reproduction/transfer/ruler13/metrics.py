"""RULER13 metrics with upstream postprocessing and exact sample fractions.

QA references are alternatives. Other tasks list required targets. Avoid
rounding thirds before aggregation (the upstream dataset score rounds last).
"""
from fractions import Fraction
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from benchmark_scoring import ruler_metric

def family(task):
    if task.startswith('niah_'):
        return 'niah'
    return dict(vt='variable_tracking', cwe='common_words_extraction',
                fwe='freq_words_extraction', qa_1='qa', qa_2='qa')[task]

def contribution(task, prediction, references):
    if not references or any(not isinstance(r, str) or not r for r in references):
        raise ValueError('RULER requires nonempty string references')
    module, postprocess = ruler_metric()
    key = family(task)
    processed = postprocess(prediction, module.TASKS[key]).lower()
    hits = [r.lower() in processed for r in references]
    exact = Fraction(int(any(hits)), 1) if key == 'qa' else Fraction(sum(hits), len(hits))
    return dict(score=float(exact), numerator=exact.numerator, denominator=exact.denominator)

def aggregate(task, predictions, references):
    if not predictions or len(predictions) != len(references):
        raise ValueError('Predictions and references must have equal nonzero support')
    module, postprocess = ruler_metric()
    config = module.TASKS[family(task)]
    upstream = config['metric_fn']([postprocess(p, config) for p in predictions], references)
    exact = sum((Fraction(**{k: c[k] for k in ('numerator', 'denominator')})
                 for c in (contribution(task, p, r) for p, r in zip(predictions, references))), Fraction())
    if round(float(exact/len(predictions))*100, 2) != upstream:
        raise ValueError('Exact contributions disagree with official aggregation')
    return upstream
