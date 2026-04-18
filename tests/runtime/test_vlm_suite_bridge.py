from __future__ import annotations

import unittest

from continual_reasoning_gym.integration.vlm_suite_bridge import (
    build_vlm_suite_bridge_payload,
    build_vlm_suite_stage_specs,
)


class VlmSuiteBridgeTest(unittest.TestCase):
    def test_stage_specs_follow_frozen_first_wave(self) -> None:
        stages = build_vlm_suite_stage_specs()
        self.assertEqual(
            [stage.stage_id for stage in stages],
            [
                'quantitative_reasoning',
                'spatial_reasoning',
                'positional_reasoning',
            ],
        )
        self.assertEqual(
            [stage.external_task_names for stage in stages],
            [
                ('Quantitative Reasoning',),
                ('Spatial Reasoning',),
                ('Positional Reasoning',),
            ],
        )

    def test_bridge_payload_surfaces_selected_and_deferred_groups(self) -> None:
        payload = build_vlm_suite_bridge_payload()
        self.assertEqual(payload['suite_id'], 'vlm')
        self.assertEqual(
            payload['selected_task_group_ids'],
            [
                'quantitative_reasoning',
                'spatial_reasoning',
                'positional_reasoning',
            ],
        )
        self.assertEqual(
            payload['deferred_task_group_ids'],
            ['attribute_reasoning', 'stylistic_reasoning', 'other'],
        )
        self.assertEqual(
            payload['primary_metrics'],
            [
                'current_task_success',
                'seen_task_retention',
                'eval_overall_accuracy',
            ],
        )
        self.assertEqual(
            payload['stage_stream']['stage_order'],
            [
                'quantitative_reasoning',
                'spatial_reasoning',
                'positional_reasoning',
            ],
        )


if __name__ == '__main__':
    unittest.main()
