import unittest
from unittest.mock import patch
from run_energy_blocks import block_is_finished, summarize_blocks, require_ac


class BlockTests(unittest.TestCase):
    def test_requires_both_duration_and_jobs(self):
        self.assertFalse(block_is_finished(29.9, 100, 30, 3))
        self.assertFalse(block_is_finished(40, 2, 30, 3))
        self.assertTrue(block_is_finished(40, 3, 30, 3))

    def test_seed_blocks_not_pooled_jobs_and_failed_blocks_excluded(self):
        def block(seed, jobs, energy, status='completed', successes=None):
            return {'dataset': 'mnist', 'width': 128, 'batch_size': 512,
                    'seed': seed, 'jobs': jobs, 'successful_jobs': jobs if successes is None else successes,
                    'status': status, 'energy_quality': 'usable_estimate',
                    'estimated_cpu_gpu_j_per_job': energy, 'block_s_per_job': .5}
        rows = [block(0, 10, 2), block(1, 100, 4), block(2, 50, 100, successes=49)]
        summary = summarize_blocks(rows)[0]
        self.assertEqual(summary['eligible_seed_blocks'], 2)
        self.assertEqual(summary['median_estimated_cpu_gpu_j_per_job'], 3)
        self.assertEqual(summary['jobs'], 160)

    def test_ac_preflight(self):
        with patch('run_energy_blocks.command_output', return_value={'returncode': 0, 'stdout': "Now drawing from 'Battery Power'"}):
            with self.assertRaises(RuntimeError):
                require_ac()
        with patch('run_energy_blocks.command_output', return_value={'returncode': 0, 'stdout': "Now drawing from 'AC Power'"}):
            self.assertEqual(require_ac()['returncode'], 0)


if __name__ == '__main__':
    unittest.main()
