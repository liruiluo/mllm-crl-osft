from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout
from unittest import mock

from tools import bootstrap_repo, prepare_crg_experiment, run_prepared_experiment


class HydraToolHelpTest(unittest.TestCase):
    def test_prepare_help_bypasses_hydra_import(self) -> None:
        with mock.patch.object(
            bootstrap_repo,
            'load_hydra_symbols',
            side_effect=AssertionError('should not load hydra for --help'),
        ), mock.patch.object(
            prepare_crg_experiment.sys,
            'argv',
            ['prepare_crg_experiment.py', '--help'],
        ):
            output = io.StringIO()
            with redirect_stdout(output):
                return_code = prepare_crg_experiment.main()
        self.assertEqual(return_code, 0)
        self.assertIn(
            'Hydra config: conf/prepare_experiment.yaml',
            output.getvalue(),
        )

    def test_run_help_bypasses_hydra_import(self) -> None:
        with mock.patch.object(
            bootstrap_repo,
            'load_hydra_symbols',
            side_effect=AssertionError('should not load hydra for --help'),
        ), mock.patch.object(
            run_prepared_experiment.sys,
            'argv',
            ['run_prepared_experiment.py', '--help'],
        ):
            output = io.StringIO()
            with redirect_stdout(output):
                return_code = run_prepared_experiment.main()
        self.assertEqual(return_code, 0)
        self.assertIn(
            'Hydra config: conf/run_prepared_experiment.yaml',
            output.getvalue(),
        )
