from __future__ import annotations

import unittest

from continual_reasoning_gym.integration.agent_suite_bridge import (
    build_agent_suite_bridge_payload,
    build_agent_suite_stage_specs,
)


class AgentSuiteBridgeTest(unittest.TestCase):
    def test_stage_specs_follow_frozen_first_wave(self) -> None:
        stages = build_agent_suite_stage_specs()
        self.assertEqual(
            [stage.stage_id for stage in stages],
            ['web_navigation', 'deep_search', 'scientific_tasks'],
        )
        self.assertEqual(
            [stage.external_task_names for stage in stages],
            [('webarena',), ('searchqa',), ('sciworld',)],
        )

    def test_bridge_payload_surfaces_selected_and_deferred_groups(self) -> None:
        payload = build_agent_suite_bridge_payload()
        self.assertEqual(payload['suite_id'], 'agent')
        self.assertEqual(
            payload['selected_task_group_ids'],
            ['web_navigation', 'deep_search', 'scientific_tasks'],
        )
        self.assertEqual(
            payload['deferred_task_group_ids'],
            ['digital_games', 'embodied_tasks'],
        )
        self.assertEqual(
            payload['primary_metrics'],
            [
                'current_task_success',
                'seen_task_retention',
                'trajectory_reward',
                'workflow_quality',
            ],
        )
        self.assertEqual(
            payload['stage_stream']['stage_order'],
            ['web_navigation', 'deep_search', 'scientific_tasks'],
        )
        self.assertEqual(
            [stage['stage_id'] for stage in payload['stage_stream']['stages']],
            ['web_navigation', 'deep_search', 'scientific_tasks'],
        )
