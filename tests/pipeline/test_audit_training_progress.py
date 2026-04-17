from __future__ import annotations

import unittest

from tools.audit.audit_training_progress import extract_training_progress


class ExtractTrainingProgressTest(unittest.TestCase):
    def test_prefers_real_step_over_timing_step(self) -> None:
        log = '\n'.join(
            [
                (
                    '\x1b[36m(OSFTReasoningGymRunner pid=1)\x1b[0m '
                    'step:581 - global_seqlen/min:744 - timing_s/step:11.37'
                ),
                (
                    '\x1b[36m(OSFTReasoningGymRunner pid=1)\x1b[0m '
                    'Training Progress:  19%|█▉        | 581/3000 '
                    '[1:46:19<7:30:08, 11.17s/it]'
                ),
                'timing_s/step:12.44',
            ]
        ) + '\n'
        payload = extract_training_progress(log)
        self.assertEqual(payload['latest_real_step'], 581)
        self.assertEqual(payload['latest_progress_current'], 581)
        self.assertEqual(payload['latest_progress_total'], 3000)

    def test_handles_missing_progress(self) -> None:
        payload = extract_training_progress('timing_s/step:10.1 only\n')
        self.assertIsNone(payload['latest_real_step'])
        self.assertIsNone(payload['latest_progress_current'])
        self.assertIsNone(payload['latest_progress_total'])


if __name__ == '__main__':
    unittest.main()
