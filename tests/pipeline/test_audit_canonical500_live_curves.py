from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from tools.audit.audit_canonical500_live_curves import main as audit_main


def write_run_log(run_root: Path, text: str) -> None:
    log_path = run_root / 'logs' / 'run.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(text, encoding='utf-8')


class AuditCanonical500LiveCurvesTest(unittest.TestCase):
    def run_audit(self, argv: list[str]) -> tuple[int, str]:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            status = audit_main(argv)
        return status, buffer.getvalue()

    def test_audit_autodetects_partial_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base_root = Path(tmpdir) / 'canonical500_partial'
            run_root = (
                base_root
                / 'splitlora'
                / 'splitlora_canonical500_partial'
            )
            write_run_log(
                run_root,
                '\n'.join(
                    [
                        'step:1 critic/score/mean:0.58',
                        'step:2 critic/score/mean:0.60',
                        'step:3 critic/score/mean:0.61',
                    ]
                ),
            )
            status, output = self.run_audit(
                [
                    '--base-root',
                    str(base_root),
                ]
            )
            self.assertEqual(status, 0)
            self.assertIn('splitlora', output)

    def test_audit_flags_near_flat_completed_segment(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base_root = Path(tmpdir) / 'canonical500_live'
            run_root = base_root / 'osft' / 'osft_canonical500_live'
            write_run_log(
                run_root,
                '\n'.join(
                    [
                        'step:1 critic/score/mean:0.20',
                        'step:2 critic/score/mean:0.21',
                        'step:3 critic/score/mean:0.205',
                        '[CRL] step 3: switch task task_a -> task_b (2/10)',
                        'step:4 critic/score/mean:0.10',
                        'step:5 critic/score/mean:0.20',
                        'step:6 critic/score/mean:0.32',
                    ]
                ),
            )
            status, _output = self.run_audit(
                [
                    '--base-root',
                    str(base_root),
                    '--label',
                    'canonical500_live',
                    '--fail-on-near-flat-completed',
                ]
            )
            self.assertEqual(status, 1)

    def test_json_output_includes_active_segment(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base_root = Path(tmpdir) / 'canonical500_json'
            run_root = (
                base_root
                / 'ewc'
                / 'ewc_canonical500_json'
            )
            write_run_log(
                run_root,
                '\n'.join(
                    [
                        'step:1 critic/score/mean:0.58',
                        'step:2 critic/score/mean:0.63',
                        'step:3 critic/score/mean:0.81',
                    ]
                ),
            )
            status, output = self.run_audit(
                [
                    '--base-root',
                    str(base_root),
                    '--label',
                    'canonical500_json',
                    '--json',
                ]
            )
            self.assertEqual(status, 0)
            payload = json.loads(output)
            self.assertEqual(payload['near_flat_active_methods'], [])
            active_segment = payload['methods'][0]['active_segment']
            self.assertEqual(active_segment['assessment'], 'rising')

    def test_audit_falls_back_to_hydra_train_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base_root = Path(tmpdir) / 'canonical500_hydra'
            run_root = (
                base_root
                / 'osft'
                / 'osft_canonical500_hydra'
            )
            log_path = run_root / 'hydra' / 'train.log'
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(
                '\n'.join(
                    [
                        'step:101 critic/score/mean:0.25',
                        'step:102 critic/score/mean:0.30',
                    ]
                ),
                encoding='utf-8',
            )
            status, output = self.run_audit(
                [
                    '--base-root',
                    str(base_root),
                    '--label',
                    'canonical500_hydra',
                ]
            )
            self.assertEqual(status, 0)
            self.assertIn('latest_step=102', output)


if __name__ == '__main__':
    unittest.main()
