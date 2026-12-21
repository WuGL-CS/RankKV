"""Run one summarization method on an explicit set of sample IDs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import time

from matrix_common import ARMS, ROOT, STRATEGIES, read, sha, save


def command(job, gpu):
    if job['arm'] not in ARMS:
        raise ValueError("Unknown comparison arm: " + str(job["arm"]))
    strategy = 'full_kv' if job['arm'] == 'full' else STRATEGIES[job['host']]
    args = ['scripts/run_headroom.py', '--gpu', gpu, '--model-path', job['model_path'],
            '--dataset', job['dataset'], '--sample-ids-file', job['ids_file'], '--n-samples', str(job['n']),
            '--max-length', str(job['max_length']), '--max-new-tokens', str(job['max_new_tokens']),
            '--budget-ratio', '.5', '--sink-size', '4', '--local-size', '512', '--overflow-ratio', '.1',
            '--prefill-chunk-size', str(job['chunk']), '--truncation-mode', 'middle', '--strategies', strategy,
            '--alphas', '.7', '--delta', '.85', '--ndcg-mode', 'set', '--delta-mode',
            'adaptive_keep_gini_discrete_v2' if job['arm'] == 'g4' else 'fixed',
            '--adaptive-guard-version', '2' if job['arm'] == 'g4' else '1', '--torch-dtype', job['dtype'], '--seed', '42',
            '--no-output-timestamp', '--no-wandb', '--output', job['output']]
    if job['arm'] == 'g4':
        args += ['--decode-guard-tau-mode', 'length', '--gini-bins-json', str(ROOT/'assets/bins/keep_gini_quartile_bins_v2.json')]
    return args


def validate_resolved(job, actual):
    guard = job['arm'] == 'g4'
    expected = dict(model_path=job['model_path'], dataset=job['dataset'], n_samples=job['n'],
                    max_length=job['max_length'], max_new_tokens=job['max_new_tokens'],
                    prefill_chunk_size=job['chunk'], torch_dtype=job['dtype'], seed=42,
                    budget_ratio=.5, sink_size=4, local_size=512, overflow_ratio=.1,
                    truncation_mode='middle', decode_guard=guard, adaptive_guard_version=2 if guard else 1,
                    ndcg_mode='set', delta_mode='adaptive_keep_gini_discrete_v2' if job['arm']=='g4' else 'fixed',
                    shuffle_v=False, freq_gamma=0.)
    if guard:
        expected.update(decode_guard_version=2, decode_guard_tau_mode='length',
                        decode_guard_tau=.3, decode_guard_tau_l_ref=128,
                        decode_guard_tau_beta=.15, decode_guard_tau_max=.65)
    for k, v in expected.items():
        if actual.get(k) != v:
            raise ValueError(f'Resolved protocol mismatch {k}: {actual.get(k)!r} != {v!r}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--check-only', action='store_true',
                   help='Verify input IDs and source hashes, then print the runner arguments without loading a model.')
    opt = p.parse_args()
    job = read(opt.job)
    argv = command(job, opt.gpu)
    ids = [line.strip() for line in Path(job['ids_file']).read_text().splitlines() if line.strip()]
    if len(ids) != job['n'] or len(set(ids)) != job['n']:
        raise ValueError('Expected one distinct sample ID per requested prompt')
    for path, digest in job['source_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Frozen source changed: '+path)
    for key in ('gpu_count', 'job_id', 'num_layers', 'model'):
        if not job.get(key):
            raise ValueError('Missing required job field: ' + key)
    if job['arm'] == 'fixed_lambda' and 'lambda' not in job:
        raise ValueError('Set lambda to the task-specific fixed weight')
    if job['arm'] == 'criticalkv' and not {'first_stage_ratio', 'epsilon'} <= job.keys():
        raise ValueError('Set first_stage_ratio and epsilon for CriticalKV')
    if opt.check_only:
        print('Underlying runner arguments (control selectors are installed by run_matrix_arm.py):')
        print(shlex.join(argv[1:]))
        return 0
    out = Path(job['output'])
    if out.suffix != '.csv':
        raise ValueError('Expected a .csv output path')
    if any(out.with_suffix(suffix).exists() for suffix in
           ('.csv', '.json', '.resolved.json', '.finished.json', '.command.json')):
        raise FileExistsError('Preserve existing attempt: '+str(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES=opt.gpu, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='1', WANDB_MODE='offline', TOKENIZERS_PARALLELISM='false')
    for k in list(os.environ):
        if k.startswith('RANKKV_') and k not in ('RANKKV_LONGBENCH_DIR', 'RANKKV_MAX_MEMORY_RESERVE'):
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

    # Full and RankKV use the main runner directly, including its matching
    # bare-host restart for RankKV. Only the controls replace the selector.
    override = job['arm'] not in ('full', 'g4')
    if override:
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
    if override:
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
             assigned_gpus=opt.gpu, selector_override='matrix_v1' if override else None,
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
    if override:
        runner.run_real_dynamic_generation = generate
    sys.argv = argv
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
