from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from continual_reasoning_gym.evaluation import (
    audit_live_task_curves,
    build_task_curve_segments,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / 'tools' / 'audit' / 'audit_live_task_curves.py'


OSFT_LIKE_LOG = """
step:1 - critic/score/mean:0.60 - training/global_step:1
step:2 - critic/score/mean:0.75 - training/global_step:2
step:3 - critic/score/mean:0.95 - training/global_step:3
step:3 - val-core/reasoning_gym/acc/mean@1:0.96 - training/global_step:3
[CRL] step 3: switch task task_a -> task_b (2/10)
step:4 - critic/score/mean:0.10 - training/global_step:4
step:5 - critic/score/mean:0.18 - training/global_step:5
step:6 - critic/score/mean:0.31 - training/global_step:6
step:6 - val-core/reasoning_gym/acc/mean@1:0.32 - training/global_step:6
"""

FLAT_LOG = """
step:11 - critic/score/mean:0.502 - training/global_step:11
step:12 - critic/score/mean:0.504 - training/global_step:12
step:13 - critic/score/mean:0.503 - training/global_step:13
"""


class LiveCurveAuditTest(unittest.TestCase):
    def test_build_task_curve_segments_tracks_switch_boundaries(self) -> None:
        segments = build_task_curve_segments(text=OSFT_LIKE_LOG)
        self.assertEqual(
            [segment.task_name for segment in segments],
            ['task_a', 'task_b'],
        )
        self.assertEqual(
            (segments[0].start_step, segments[0].end_step),
            (1, 3),
        )
        self.assertEqual(
            (segments[1].start_step, segments[1].end_step),
            (4, 6),
        )
        self.assertEqual(segments[0].latest_val_acc, 0.96)
        self.assertEqual(segments[1].latest_val_acc, 0.32)
        self.assertEqual(segments[0].assessment, 'rising')
        self.assertEqual(segments[1].assessment, 'rising')

    def test_audit_live_task_curves_flags_near_flat_segments(self) -> None:
        payload = audit_live_task_curves(text=FLAT_LOG)
        self.assertEqual(payload['latest_step'], 13)
        self.assertEqual(payload['near_flat_tasks'], ['unknown'])
        self.assertEqual(payload['segments'][0]['assessment'], 'near_flat')

    def test_script_outputs_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_path = Path(tmp_dir) / 'run.log'
            log_path.write_text(OSFT_LIKE_LOG, encoding='utf-8')
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    '--log',
                    str(log_path),
                    '--json',
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        self.assertIn('"task_name": "task_a"', proc.stdout)
        self.assertIn('"near_flat_tasks": []', proc.stdout)


if __name__ == '__main__':
    unittest.main()
