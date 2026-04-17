from __future__ import annotations

import os
import unittest
from unittest import mock

from tools.eval.evaluate_osft_offline import (
    configure_cpu_eval_environment,
    resolve_requested_device,
)


class TestEvaluateOsftOfflineCpuEnv(unittest.TestCase):
    def test_resolve_requested_device_supports_flag_and_equals_forms(self):
        self.assertEqual(resolve_requested_device(['--device', 'cpu']), 'cpu')
        self.assertEqual(resolve_requested_device(['--device=cpu']), 'cpu')
        self.assertEqual(resolve_requested_device([]), 'auto')

    def test_configure_cpu_eval_environment_sets_thread_caps_for_cpu(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            thread_cap = configure_cpu_eval_environment(['--device', 'cpu'])

            self.assertEqual(thread_cap, 8)
            self.assertEqual(os.environ['OPENBLAS_NUM_THREADS'], '8')
            self.assertEqual(os.environ['OMP_NUM_THREADS'], '8')
            self.assertEqual(os.environ['MKL_NUM_THREADS'], '8')
            self.assertEqual(os.environ['NUMEXPR_NUM_THREADS'], '8')
            self.assertEqual(os.environ['VECLIB_MAXIMUM_THREADS'], '8')
            self.assertEqual(os.environ['TOKENIZERS_PARALLELISM'], 'false')

    def test_configure_cpu_eval_environment_respects_existing_env(self):
        with mock.patch.dict(
            os.environ,
            {
                'CRG_CPU_EVAL_THREADS': '4',
                'OPENBLAS_NUM_THREADS': '2',
                'TOKENIZERS_PARALLELISM': 'true',
            },
            clear=True,
        ):
            thread_cap = configure_cpu_eval_environment(['--device=cpu'])

            self.assertEqual(thread_cap, 4)
            self.assertEqual(os.environ['OPENBLAS_NUM_THREADS'], '2')
            self.assertEqual(os.environ['TOKENIZERS_PARALLELISM'], 'true')
            self.assertEqual(os.environ['OMP_NUM_THREADS'], '4')

    def test_configure_cpu_eval_environment_skips_non_cpu_device(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            thread_cap = configure_cpu_eval_environment(['--device', 'npu:0'])

            self.assertIsNone(thread_cap)
            self.assertNotIn('OPENBLAS_NUM_THREADS', os.environ)


if __name__ == '__main__':
    unittest.main()
