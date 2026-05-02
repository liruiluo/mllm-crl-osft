from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from continual_reasoning_gym.external_backends.lm_eval_harness import (
    find_lm_eval_results_payload,
)


class LMEvalHarnessResultsMergeTest(unittest.TestCase):
    def test_find_results_payload_merges_disjoint_task_jsons(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / 'hellaswag').mkdir()
            (root / 'mmlu').mkdir()
            (root / 'hellaswag' / 'results.json').write_text(
                json.dumps({'results': {'hellaswag': {'acc_norm,none': 0.5}}}),
                encoding='utf-8',
            )
            (root / 'mmlu' / 'results.json').write_text(
                json.dumps({'results': {'mmlu': {'acc,none': 0.6}}}),
                encoding='utf-8',
            )

            payload = find_lm_eval_results_payload(root)

            self.assertEqual(
                sorted(payload['results'].keys()),
                ['hellaswag', 'mmlu'],
            )
            self.assertEqual(len(payload['_merged_from']), 2)

    def test_find_results_payload_rejects_overlapping_task_jsons(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / 'a').mkdir()
            (root / 'b').mkdir()
            same = {'results': {'hellaswag': {'acc_norm,none': 0.5}}}
            (root / 'a' / 'results.json').write_text(
                json.dumps(same),
                encoding='utf-8',
            )
            (root / 'b' / 'results.json').write_text(
                json.dumps(same),
                encoding='utf-8',
            )

            with self.assertRaises(ValueError):
                find_lm_eval_results_payload(root)


if __name__ == '__main__':
    unittest.main()
