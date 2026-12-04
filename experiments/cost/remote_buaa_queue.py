"""Finite, locked single-V100 queue, detached from the portal/SSH connection.

Run with the recursivemas environment after sourcing ~/.zshrc. The source tree
may be an immutable snapshot; assets and results remain in the user's project.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def build_queue(repo, output, plan='pilot'):
    sys.path.insert(0, str(repo / 'experiments' / 'cost'))
    from launch_v100 import make_jobs
    if plan == 'validation':
        jobs = []
        for dataset, rounds in [('math500', [1, 2, 3]), ('medqa', [1, 3])]:
            if dataset == 'medqa':
                jobs.append(dict(label='prepare_medqa_full', folder=str(output / 'prepare_medqa_full'),
                                 command=[sys.executable, 'scripts/download_assets.py', '--datasets_only',
                                          '--datasets', 'medqa', '--medqa_source', 'full', '--fail_fast']))
            root = output / (dataset + '_confirm')
            root.mkdir(parents=True, exist_ok=True)
            args = argparse.Namespace(seeds=[42], rounds=rounds, latent_lengths=[32], samples=100,
                                      batch_size=1, dataset=dataset, max_new_tokens=1000,
                                      greedy=True, ckpt_override=[])
            sweep = make_jobs(args, root)
            if dataset == 'math500':
                args.rounds, args.latent_lengths = [3], [16]
                extra = [job for job in make_jobs(args, root) if 'ours_recursive' in job['label']]
                # Start with a new, relatively short latent configuration while
                # retaining paired text/latent comparisons on identical questions.
                sweep = extra + sweep
            atomic_json(root / 'manifest.json', sweep)
            jobs += [{**job, 'label': root.name + '/' + job['label'], 'profile': True} for job in sweep]
            jobs.append(dict(label=root.name + '/summarize', folder=str(root / 'summary_log'),
                             command=[sys.executable, 'experiments/cost/summarize.py', str(root)]))
        return jobs
    common = [sys.executable, 'inference/run.py', '--style', 'sequential_light',
              '--dataset', 'math500', '--method', 'ours_recursive', '--num_samples', '2',
              '--batch_size', '1', '--num_recursive_rounds', '1', '--latent_length', '8',
              '--max_new_tokens', '1000', '--num_rollouts', '1', '--seed', '42',
              '--sample_seed', '42', '--greedy', '--no_answer_retry', '--dtype', 'float16',
              '--outer_dtype', 'float16', '--device', 'cuda:0',
              '--profile_output', str(output / 'canary' / 'costs.json'),
              '--result_jsonl', str(output / 'canary' / 'predictions.jsonl')]
    jobs = [{'label': 'canary', 'command': common, 'folder': str(output / 'canary'), 'profile': True}]
    for name, samples, rounds, lengths in [('r_sweep', 10, [1, 2, 3], [32]),
                                          ('m_sweep', 20, [3], [8, 16, 32, 64])]:
        args = argparse.Namespace(seeds=[42], rounds=rounds, latent_lengths=lengths,
                                  samples=samples, batch_size=1, dataset='math500',
                                  max_new_tokens=1000, greedy=True, ckpt_override=[])
        root = output / name
        root.mkdir(parents=True, exist_ok=True)
        sweep = make_jobs(args, root)
        atomic_json(root / 'manifest.json', sweep)
        jobs += [{**job, 'label': name + '/' + job['label'], 'profile': True} for job in sweep]
        jobs.append({'label': name + '/summarize', 'folder': str(root / 'summary_log'),
                     'command': [sys.executable, 'experiments/cost/summarize.py', str(root)]})
    return jobs


def run_queue(jobs, repo, state_dir, update):
    """Exit on the first failure; an interrupted unmarked stage is not retried."""
    for job in jobs:
        folder = Path(job['folder'])
        folder.mkdir(parents=True, exist_ok=True)
        marker = folder / 'status.json'
        if marker.exists():
            saved = json.loads(marker.read_text(encoding='utf-8'))
            if saved.get('exit_code') == 0 and saved.get('label') == job['label']:
                continue
            raise RuntimeError(f"Previous failed/interrupted stage: {job['label']}; inspect {marker}")
        update(status='running', stage=job['label'], stage_started=now())
        atomic_json(marker, {'label': job['label'], 'exit_code': None, 'started': now()})
        with (folder / 'run.log').open('w', encoding='utf-8') as stream:
            result = subprocess.run(job['command'], cwd=repo, stdout=stream, stderr=subprocess.STDOUT)
        code = result.returncode
        if code == 0 and job.get('profile'):
            profile = folder / 'costs.json'
            if not profile.exists():
                code = 90
            else:
                measured = json.loads(profile.read_text(encoding='utf-8'))
                if measured.get('status') != 'ok' or measured.get('num_samples', 0) <= 0:
                    code = 91
        atomic_json(marker, {'label': job['label'], 'exit_code': code, 'finished': now()})
        if code:
            raise RuntimeError(f"Stage {job['label']} exited {code}; see {folder / 'run.log'}")
        update(last_completed=job['label'])


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--state-dir', type=Path, required=True)
    parser.add_argument('--plan', choices=['pilot', 'validation'], default='pilot')
    parser.add_argument('--run-id', default='')
    args = parser.parse_args()
    if args.run_id and (not args.run_id.replace('-', '').replace('_', '').isalnum()):
        parser.error('--run-id must contain only letters, numbers, hyphens or underscores.')
    args.state_dir.mkdir(parents=True, exist_ok=True)
    lock = (args.state_dir / 'queue.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return 0
    state_path = args.state_dir / 'state.json'
    if state_path.exists():
        previous = json.loads(state_path.read_text(encoding='utf-8'))
        if previous.get('status') in {'complete', 'failed'}:
            return 0
        # Never rerun a stage which might already have produced results.
        if previous.get('pid'):
            previous.update(status='failed', error='Prior runner stopped unexpectedly; manual review required.', updated=now())
            atomic_json(state_path, previous)
            return 1
    output_name = 'auto_' + args.job + ('_' + args.run_id if args.run_id else '')
    output = args.project / 'experiments' / 'cost' / 'results' / output_name
    output.mkdir(parents=True, exist_ok=True)
    state = dict(job=args.job, status='preparing', pid=os.getpid(), project=str(args.project),
                 source=str(args.repo), output=str(output), started=now(), use_cache=False,
                 plan=args.plan, run_id=args.run_id)
    guard = threading.Lock()
    def update(**values):
        with guard:
            state.update(values, updated=now())
            atomic_json(state_path, state)
    update()
    done = threading.Event()
    def heartbeat():
        while not done.wait(60):
            update()
    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable in recursivemas environment.')
        properties = torch.cuda.get_device_properties(0)
        if 'V100' not in properties.name or properties.total_memory < 30 * 2**30:
            raise RuntimeError(f'Expected V100 32GB, found {properties.name}: {properties.total_memory / 2**30:.1f} GiB')
        # Respect work already running on this device. Do not kill any process.
        uuid = str(getattr(properties, 'uuid', ''))
        selected = uuid if uuid.startswith('GPU-') else os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
        while True:
            query = subprocess.run(['nvidia-smi', '-i', selected, '--query-compute-apps=pid',
                                    '--format=csv,noheader,nounits'], text=True, capture_output=True, check=True)
            other = [int(row.strip()) for row in query.stdout.splitlines()
                     if row.strip().isdigit() and int(row.strip()) != os.getpid()]
            if not other:
                break
            update(status='waiting_gpu', other_pids=other)
            time.sleep(60)
        update(status='preparing', gpu=properties.name, gpu_memory_bytes=properties.total_memory)
        x = torch.ones((32, 32), dtype=torch.float16, device='cuda:0')
        if float((x @ x)[0, 0]) != 32.0:
            raise RuntimeError('Volta FP16 smoke test failed.')
        del x
        torch.cuda.empty_cache()
        # Download only the checkpoints/data needed by this finite queue. Existing
        # prepared assets are reused; evaluation itself runs in local-only mode.
        assets = os.environ.get('RECURSIVEMAS_ASSETS_DIR', str(args.project / 'local_assets'))
        os.environ.update(RECURSIVEMAS_ASSETS_DIR=assets, TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
        prefix = [dict(label='prepare_assets', folder=str(output / 'prepare_assets'),
                       command=[sys.executable, 'scripts/download_assets.py', '--styles', 'sequential_light',
                                '--datasets', 'math500', '--assets_dir', assets, '--fail_fast'])]
        run_queue(prefix + build_queue(args.repo, output, args.plan), args.repo, args.state_dir, update)
        update(status='complete', finished=now())
        return 0
    except Exception as exc:
        update(status='failed', error=f'{type(exc).__name__}: {exc}', finished=now())
        return 1
    finally:
        done.set()


if __name__ == '__main__':
    raise SystemExit(main())
