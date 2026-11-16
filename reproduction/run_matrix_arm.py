"""Run one immutable matrix shard with resolved protocol and selector evidence."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from matrix_common import ROOT, STRATEGIES, read, sha, save


def command(job, gpu):
    strategy = 'full_kv' if job['arm'] == 'full' else STRATEGIES[job['host']]
    args = ['run_headroom.py', '--gpu', gpu, '--model-path', job['model_path'],
            '--dataset', job['dataset'], '--sample-ids-file', job['ids_file'], '--n-samples', str(job['n']),
            '--max-length', str(job['max_length']), '--max-new-tokens', str(job['max_new_tokens']),
            '--budget-ratio', '.5', '--sink-size', '4', '--local-size', '512', '--overflow-ratio', '.1',
            '--prefill-chunk-size', str(job['chunk']), '--truncation-mode', 'middle', '--strategies', strategy,
            '--alphas', '.7', '--delta', '.85', '--ndcg-mode', 'set', '--delta-mode',
            'adaptive_keep_gini_discrete_v2' if job['arm'] == 'g4' else 'fixed',
            '--adaptive-guard-version', '1', '--torch-dtype', job['dtype'], '--seed', '42',
            '--no-output-timestamp', '--no-wandb', '--output', job['output']]
    if job['arm'] == 'g4':
        args += ['--gini-bins-json', str(ROOT/'assets/bins/keep_gini_quartile_bins_v2.json')]
    return args


def validate_resolved(job, actual):
    expected = dict(model_path=job['model_path'], dataset=job['dataset'], n_samples=job['n'],
                    max_length=job['max_length'], max_new_tokens=job['max_new_tokens'],
                    prefill_chunk_size=job['chunk'], torch_dtype=job['dtype'], seed=42,
                    budget_ratio=.5, sink_size=4, local_size=512, overflow_ratio=.1,
                    truncation_mode='middle', decode_guard=False, adaptive_guard_version=1,
                    ndcg_mode='set', delta_mode='adaptive_keep_gini_discrete_v2' if job['arm']=='g4' else 'fixed',
                    shuffle_v=False, freq_gamma=0.)
    for k, v in expected.items():
        if actual.get(k) != v:
            raise ValueError(f'Resolved protocol mismatch {k}: {actual.get(k)!r} != {v!r}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--gpu', required=True)
    opt = p.parse_args()
    job = read(opt.job)
    for path, digest in job['source_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Frozen source changed: '+path)
    out = Path(job['output'])
    if out.exists() or out.with_suffix('.resolved.json').exists():
        raise FileExistsError('Preserve existing attempt: '+str(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES=opt.gpu, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='1', WANDB_MODE='offline', TOKENIZERS_PARALLELISM='false')
    for k in list(os.environ):
        if k.startswith('RANKKV_'):
            os.environ.pop(k)
    sys.path.insert(0, str(ROOT))
    import scripts.run_headroom as runner
    import eval.real_dynamic as rd
    import numpy as np
    from data.longbench import get_sample_id
    from matrix_policy import install
    context = dict(ids=[], index=0, events=None, alignment_checks=0)
    receipts = []

    def record(event):
        if context['events'] is None:
            raise RuntimeError('Selection outside sample generation')
        context['events'].append(dict(event))

    if job['arm'] != 'full':
        install(job, record)
    original_crop = rd._apply_keep_mask_to_cache
    original_sync = rd._sync_policies_after_crop

    def crop(cache, keep_by_layer):
        for li, keep in keep_by_layer.items():
            if len(keep) != rd._cache_seq_len(cache, li):
                raise ValueError('Policy/KV drift before physical crop')
        result = original_crop(cache, keep_by_layer)
        for li, keep in keep_by_layer.items():
            if rd._cache_seq_len(cache, li) != int(np.asarray(keep).sum()):
                raise ValueError('Wrong KV length after physical crop')
            context['alignment_checks'] += 1
        return result

    def sync(policies, keep_by_layer):
        for li, keep in keep_by_layer.items():
            if bool(np.asarray(keep).all()):
                continue
            pol = policies[li]
            target = getattr(pol, 'inner', pol)
            v = getattr(target, 'value_scores', None)
            # The runner builds v before BasePolicy appends the newest token.
            # That token is protected; pad its unused score before identical crop.
            if v is not None and len(v) == len(keep)-1 and target.local_size > 0:
                target.value_scores = np.append(v, 0.)
        original_sync(policies, keep_by_layer)
        for li, keep in keep_by_layer.items():
            pol = policies[li]
            target = getattr(pol, 'inner', pol)
            expected = int(np.asarray(keep).sum())
            for key in ('cumulative','value_scores','keep_mask'):
                if key == 'value_scores' and bool(np.asarray(keep).all()):
                    continue  # values are deliberately refreshed only at selection
                value = getattr(target, key, None)
                if value is not None and len(value) != expected:
                    raise ValueError('Policy state drift after crop: '+key)
    rd._apply_keep_mask_to_cache = crop
    rd._sync_policies_after_crop = sync
    original_run = runner.run
    original_generate = runner.run_real_dynamic_generation

    def audited_run(**kw):
        context['ids'] = [get_sample_id(s) for s in kw['samples']]
        expected = Path(job['ids_file']).read_text().split()
        if set(context['ids']) != set(expected) or len(context['ids']) != job['n']:
            raise ValueError('Loaded sample IDs differ')
        validate_resolved(job, vars(kw['args']))
        resolved_args=json.loads(json.dumps(vars(kw['args']),default=str))
        save(out.with_suffix('.resolved.json'), dict(resolved_args, experiment_job=job,
             assigned_gpus=opt.gpu, selector_override='matrix_v1',
             enforced_coverage_floor='frozen_G4' if job['arm']=='g4' else None))
        return original_run(**kw)

    def generate(**kw):
        sid = context['ids'][context['index']]
        context['index'] += 1
        context['events'] = []
        context['alignment_checks'] = 0
        try:
            return original_generate(**kw)
        finally:
            events = context['events']
            save(out.parent/'selection_audits'/(sid+'.json'), dict(sample_id=sid, job_id=job['job_id'],
                 method=job['arm'], host=job['host'],
                 prompt_sha256=hashlib.sha256(kw['prompt'].encode()).hexdigest(), events=events,
                 solver_calls=sum(e.get('solver_calls', 0) for e in events),
                 alignment_checks=context['alignment_checks']))
            receipts.append(dict(sample_id=sid, selector_events=len(events)))
            context['events'] = None

    runner.run = audited_run
    runner.run_real_dynamic_generation = generate
    sys.argv = command(job, opt.gpu)
    save(out.with_suffix('.command.json'), sys.argv)
    started, code, error = time.time(), 1, None
    try:
        code = runner.main()
        return code
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        save(out.with_suffix('.finished.json'), dict(job_id=job['job_id'], exit_code=code,
             error=error, elapsed_s=time.time()-started, finished_unix=time.time(),
             assigned_gpus=opt.gpu, gpu_count=job['gpu_count'], samples=receipts))


if __name__ == '__main__':
    raise SystemExit(main())
