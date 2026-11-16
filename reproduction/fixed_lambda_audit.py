"""Validate the frozen fixed-lambda pipeline and authenticate generated rows."""
import csv
import hashlib
import json
import math
from pathlib import Path

from verify_generation_records import verify_csv_ndjson

csv.field_size_limit(2**30)
METRICS = ('NativeScore','FactRecall_proxy','UnsupportedRate_proxy','Rep4','OutputLength')
TASKS = ('qmsum','gov_report','arxiv')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_resolved(job, args):
    expected = dict(model_path=job['model_path'], dataset=job['dataset'],n_samples=job['n'],
        max_length=job['max_length'],max_new_tokens=job['max_new_tokens'],prefill_chunk_size=1024,
        budget_ratio=.5,sink_size=4,local_size=512,overflow_ratio=.1,seed=42,truncation_mode='middle',
        torch_dtype='float16',decode_guard=False,shuffle_v=False,adaptive_guard_version=1,
        delta_mode='fixed',ndcg_mode='set',freq_gamma=0.,strategies=['rankkv_dynamic_per_layer'],alphas=[.7])
    for key, value in expected.items():
        if args.get(key) != value:
            raise ValueError('Resolved protocol mismatch: '+key+': '+repr(args.get(key)))


def references(manifest):
    p = Path(manifest['reference_rows'])
    if sha(p) != manifest['reference_rows_sha256']:
        raise ValueError('Frozen reference rows changed')
    return {(r['dataset'],r['arm'],r['sample_id']):dict(r['row'],
            _full_prompt_sha256=r.get('full_prompt_sha256')) for r in read(p)}


def audit_job(job, refs):
    out = Path(job['output'])
    files = [out.with_suffix(s) for s in ('.csv','.json','.resolved.json','.finished.json','.command.json')]
    if any(not p.exists() for p in files):
        raise ValueError('Missing actual output/receipt: '+job['job_id'])
    receipt = read(out.with_suffix('.finished.json'))
    resolved = read(out.with_suffix('.resolved.json'))
    if receipt['exit_code'] not in (0,None) or receipt['job_id'] != job['job_id'] or receipt['fixed_lambda'] != job['lambda']:
        raise ValueError('Completion receipt mismatch')
    if resolved['experiment_job'] != job or resolved.get('selector_override') != 'fixed_lambda_v1':
        raise ValueError('Wrong job/selector in resolved arguments')
    validate_resolved(job, resolved)
    rows = list(csv.DictReader(out.open()))
    ids = Path(job['ids_file']).read_text().split()
    if len(rows)!=job['n'] or len(ids)!=job['n'] or len(set(ids))!=job['n'] or {r['sample_id'] for r in rows}!=set(ids):
        raise ValueError('Sample coverage mismatch')
    issues = verify_csv_ndjson(out, rows)
    if issues:
        raise ValueError('Raw JSON/CSV inconsistency: '+str(issues))
    hashes = {str(p):sha(p) for p in files}
    calls = 0
    for row in rows:
        sid = row['sample_id']
        if row.get('error') or str(row.get('decode_fallback_triggered','')).lower() in ('1','true','1.0'):
            raise ValueError('Generation error or unexpected guard')
        if row['strategy'] != 'rankkv_dynamic_per_layer':
            raise ValueError('Unexpected strategy')
        base = refs[(job['dataset'],'host',sid)]
        for key in ('context_hash','prompt_hash','metrics_protocol','attention_prefill_path','max_length','max_new_tokens','prefill_chunk_size',
                    'sink_size','local_size','budget_ratio','overflow_ratio','budget_tokens'):
            if row[key] != base[key]:
                raise ValueError('Historical input/protocol mismatch: '+sid+':'+key)
        for key in METRICS:
            if not math.isfinite(float(row[key])):
                raise ValueError('Nonfinite output metric')
        p = out.parent/'selection_audits'/(sid+'.json')
        diag = read(p)
        hashes[str(p)] = sha(p)
        if diag['fixed_lambda'] != job['lambda'] or diag['sample_id'] != sid or diag['solver_calls'] != 0:
            raise ValueError('Fixed weight audit mismatch')
        if not diag['events'] or diag['prompt_sha256'] != base.get('_full_prompt_sha256'):
            raise ValueError('Selector did not execute or input hash differs')
        for e in diag['events']:
            if e['fixed_lambda'] != job['lambda'] or e['floor_enforced'] or e['bisect_iters'] or e['expand_steps']:
                raise ValueError('Weight changed or solver used')
            if e['selected_count'] != e['budget_eff']+e['protected_count']:
                raise ValueError('Budget mismatch')
            if e['selected_min_score']+1e-12 < e['unselected_max_score']:
                raise ValueError('Not optimal for fixed score')
        calls += len(diag['events'])
        if job['lambda']==0:
            for key in ('prediction','reference',*METRICS,'eviction_events','evicted_tokens_total'):
                if row[key] != base[key]:
                    raise ValueError('Lambda zero failed exact matched-base reproduction: '+sid+':'+key)
    return dict(complete=True,job_id=job['job_id'],n_rows=len(rows),selector_calls=calls,
                fixed_lambda=job['lambda'],source_sha256=hashes),rows
