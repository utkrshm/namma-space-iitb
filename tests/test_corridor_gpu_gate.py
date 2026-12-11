import fcntl
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


RUNNER = Path(__file__).resolve().parents[1] / 'outputs/m-block-corridor/run_pipeline.py'
spec = importlib.util.spec_from_file_location('corridor_runner', RUNNER)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def result(output):
    return subprocess.CompletedProcess([], 0, stdout=output, stderr='')


class GpuGateTests(unittest.TestCase):
    def test_waits_for_both_limits_and_logs_changes(self):
        log = io.StringIO()
        readings = [result('0, 8192, 90\n'), result('0, 9000, 89\n'),
                    result('0, 14336, 81\n'), result('0, 14336, 80\n')]
        with patch.object(runner.subprocess, 'run', side_effect=readings), \
             patch.object(runner.time, 'sleep') as sleep:
            runner.wait_for_gpu('sfm', log)
        self.assertEqual(sleep.call_count, 3)
        self.assertEqual(log.getvalue().count('GPU WAIT'), 2)
        self.assertIn('GPU READY sfm', log.getvalue())

    def test_requires_all_gpus_and_periodically_logs(self):
        log = io.StringIO()
        blocked = result('0, 20000, 60\n1, 1000, 70\n')
        ready = result('0, 20000, 60\n1, 14336, 80\n')
        with patch.object(runner.subprocess, 'run', side_effect=[blocked] * 11 + [ready]), \
             patch.object(runner.time, 'sleep'):
            runner.wait_for_gpu('mesh', log)
        self.assertEqual(log.getvalue().count('GPU WAIT'), 2)

    def test_unavailable_failed_or_invalid_query_fails_closed(self):
        failures = [FileNotFoundError('nvidia-smi'), subprocess.CalledProcessError(1, 'nvidia-smi'),
                    subprocess.TimeoutExpired('nvidia-smi', 30), result(''), result('0, N/A, 60\n'),
                    result('0, 15000\n')]
        for failure in failures:
            with self.subTest(failure=failure):
                kwargs = {'side_effect': failure} if isinstance(failure, Exception) else {'return_value': failure}
                with patch.object(runner.subprocess, 'run', **kwargs), self.assertRaisesRegex(RuntimeError, 'nvidia-smi'):
                    runner.wait_for_gpu('poi', io.StringIO())

    def test_stage_checks_happen_under_lock_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checks = []
            names = ['sfm', 'sfm_visual', 'fastvggt', 'fastvggt_visual', 'wp2',
                     'mesh', 'splat', 'comparisons', 'poi']
            stages = [(name, [name], [], [], []) for name in names if name != 'comparisons']

            def gate(name, log):
                with (root / '.pipeline.lock').open('a') as other:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                checks.append(('gate', name))

            def execute(cmd, **kwargs):
                checks.append(('run', cmd[0]))

            with patch.object(runner, 'ROOT', root), patch.object(runner, 'stages', return_value=stages), \
                 patch.object(runner, 'fingerprint', return_value='test'), patch.object(runner, 'wait_for_gpu', side_effect=gate), \
                 patch.object(runner.subprocess, 'run', side_effect=execute), patch.object(sys, 'argv', ['runner']):
                runner.main(io.StringIO())
            for name in names:
                if name in runner.GPU_STAGES and name != 'comparisons':
                    self.assertLess(checks.index(('gate', name)), checks.index(('run', name)))
            self.assertNotIn(('gate', 'sfm_visual'), checks)
            self.assertNotIn(('gate', 'fastvggt_visual'), checks)
            self.assertIn('comparisons', runner.GPU_STAGES)


if __name__ == '__main__':
    unittest.main()
