"""CPU-only checks for unattended queue ordering and duplicate/failure safety."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
TEMP = ROOT / '.cache'
TEMP.mkdir(exist_ok=True)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


watch = load('watch', ROOT / 'scripts/watch_buaa_job.py')
queue = load('remote_queue', ROOT / 'experiments/cost/remote_buaa_queue.py')


class WatchTests(unittest.TestCase):
    def test_ssh_text_is_parsed_without_executing_it(self):
        page = {'commands': ['ssh -p 30266 pengxy26@192.168.5.218']}
        self.assertEqual(watch.extract_endpoint(page, 'pengxy26'),
                         {'host': '192.168.5.218', 'port': 30266, 'user': 'pengxy26'})

    def test_public_or_wrong_user_endpoint_is_rejected(self):
        for host, user in [('8.8.8.8', 'pengxy26'), ('192.168.5.218', 'other')]:
            with self.assertRaises(ValueError):
                watch.validate_endpoint(host, 22, user, 'pengxy26')

    def test_sweeps_have_expected_pairing_and_single_gpu_limits(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as temporary:
            jobs = queue.build_queue(ROOT, Path(temporary))
            inference = [job for job in jobs if job.get('profile')]
            self.assertEqual(len(inference), 12)  # canary + six R + five m
            self.assertEqual(sum(job['label'].startswith('r_sweep/') for job in inference), 6)
            self.assertEqual(sum(job['label'].startswith('m_sweep/') for job in inference), 5)
            for job in inference:
                command = job['command']
                self.assertEqual(command[command.index('--batch_size') + 1], '1')
                self.assertEqual(command[command.index('--device') + 1], 'cuda:0')
                self.assertIn('--no_answer_retry', command)

    def test_failure_stops_before_next_command(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as temporary:
            root = Path(temporary)
            later = root / 'should_not_exist'
            jobs = [dict(label='fail', folder=str(root / 'a'), command=[sys.executable, '-c', 'raise SystemExit(7)']),
                    dict(label='later', folder=str(root / 'b'), command=[sys.executable, '-c', f'open({str(later)!r},"w").close()'])]
            with self.assertRaises(RuntimeError):
                queue.run_queue(jobs, ROOT, root, lambda **kw: None)
            self.assertFalse(later.exists())
            self.assertEqual(json.loads((root / 'a/status.json').read_text())['exit_code'], 7)

    def test_validation_has_paired_hundred_question_jobs_and_full_medqa(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as temporary:
            root = Path(temporary)
            jobs = queue.build_queue(ROOT, root, 'validation')
            inference = [job for job in jobs if job.get('profile')]
            self.assertEqual(len(inference), 11)
            self.assertEqual(sum(job['label'].startswith('math500_confirm/') for job in inference), 7)
            self.assertEqual(sum(job['label'].startswith('medqa_confirm/') for job in inference), 4)
            self.assertIn('ours_recursive_r3_m16', inference[0]['label'])
            for job in inference:
                command = job['command']
                for flag, value in [('--num_samples', '100'), ('--batch_size', '1'),
                                    ('--sample_seed', '42'), ('--max_new_tokens', '1000')]:
                    self.assertEqual(command[command.index(flag) + 1], value)
            medqa_prepare = next(i for i, job in enumerate(jobs) if job['label'] == 'prepare_medqa_full')
            medqa_inference = next(i for i, job in enumerate(jobs) if job['label'].startswith('medqa_confirm/'))
            self.assertLess(medqa_prepare, medqa_inference)
            self.assertIn('full', jobs[medqa_prepare]['command'])

    def test_completed_stage_is_not_repeated(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as temporary:
            root = Path(temporary)
            queue.atomic_json(root / 'status.json', {'label': 'done', 'exit_code': 0})
            jobs = [dict(label='done', folder=str(root), command=['missing_executable'])]
            queue.run_queue(jobs, ROOT, root, lambda **kw: None)

    def test_ambiguous_stage_is_not_repeated(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as temporary:
            root = Path(temporary)
            queue.atomic_json(root / 'status.json', {'label': 'interrupted', 'exit_code': None})
            with self.assertRaises(RuntimeError):
                queue.run_queue([dict(label='interrupted', folder=str(root), command=['missing_executable'])],
                                ROOT, root, lambda **kw: None)

    def test_exit_zero_without_profile_is_failure(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as temporary:
            root = Path(temporary)
            with self.assertRaises(RuntimeError):
                queue.run_queue([dict(label='bad', folder=str(root), profile=True,
                                      command=[sys.executable, '-c', 'pass'])], ROOT, root, lambda **kw: None)
            self.assertEqual(json.loads((root / 'status.json').read_text())['exit_code'], 90)


if __name__ == '__main__':
    unittest.main()
