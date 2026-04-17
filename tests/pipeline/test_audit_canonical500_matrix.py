from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from tools.audit.audit_canonical500_matrix import main as audit_main
from tools.prepare.prepare_canonical500_matrix import main as prepare_main


class AuditCanonical500MatrixTest(unittest.TestCase):
    def run_prepare(self, argv: list[str]) -> int:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            return prepare_main(argv)

    def run_audit(self, argv: list[str]) -> int:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            return audit_main(argv)

    def test_audit_prepared_matrix_passes_for_selected_methods(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = Path(tmpdir) / 'canonical500_test'
            self.assertEqual(
                self.run_prepare(
                    [
                        '--output-root',
                        str(output_root),
                        '--label',
                        'canonical500_test',
                        '--gpu-count',
                        '8',
                        '--cpu-count',
                        '128',
                        '--method',
                        'osft',
                        '--method',
                        'muon',
                    ]
                ),
                0,
            )
            self.assertEqual(
                self.run_audit(
                    [
                        '--base-root',
                        str(output_root),
                        '--label',
                        'canonical500_test',
                        '--gpu-count',
                        '8',
                        '--cpu-count',
                        '128',
                        '--method',
                        'osft',
                        '--method',
                        'muon',
                    ]
                ),
                0,
            )

    def test_audit_autodetects_methods_for_partial_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = Path(tmpdir) / 'canonical500_partial'
            self.assertEqual(
                self.run_prepare(
                    [
                        '--output-root',
                        str(output_root),
                        '--label',
                        'canonical500_partial',
                        '--method',
                        'splitlora',
                    ]
                ),
                0,
            )
            self.assertEqual(
                self.run_audit(
                    [
                        '--base-root',
                        str(output_root),
                        '--label',
                        'canonical500_partial',
                    ]
                ),
                0,
            )

    def test_audit_fails_when_effective_runtime_override_drifts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = Path(tmpdir) / 'canonical500_bad'
            self.assertEqual(
                self.run_prepare(
                    [
                        '--output-root',
                        str(output_root),
                        '--label',
                        'canonical500_bad',
                        '--method',
                        'prompt_replay',
                    ]
                ),
                0,
            )
            launch_path = (
                output_root
                / 'prompt_replay'
                / 'prompt_replay_canonical500_bad'
                / 'manifests'
                / 'launch.json'
            )
            launch_manifest = json.loads(
                launch_path.read_text(encoding='utf-8')
            )
            overrides = list(launch_manifest['hydra_overrides'])
            overrides.append('trainer.n_gpus_per_node=99')
            launch_manifest['hydra_overrides'] = overrides
            launch_path.write_text(
                json.dumps(launch_manifest, ensure_ascii=False, indent=2),
                encoding='utf-8',
            )

            with self.assertRaisesRegex(
                ValueError,
                'effective GPU count',
            ):
                self.run_audit(
                    [
                        '--base-root',
                        str(output_root),
                        '--label',
                        'canonical500_bad',
                        '--method',
                        'prompt_replay',
                    ]
                )


if __name__ == '__main__':
    unittest.main()
