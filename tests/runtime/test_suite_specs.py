from __future__ import annotations

import unittest

from continual_reasoning_gym.core.suites import (
    resolve_suite_spec,
    resolve_suite_task_groups,
)


class SuiteSpecsTest(unittest.TestCase):
    def test_agent_suite_selected_groups_match_frozen_first_wave(self) -> None:
        selected = resolve_suite_task_groups('agent', selected_only=True)
        self.assertEqual(
            [group.group_id for group in selected],
            ['web_navigation', 'deep_search', 'scientific_tasks'],
        )
        self.assertEqual(
            [group.external_task_names for group in selected],
            [('webarena',), ('searchqa',), ('sciworld',)],
        )

    def test_agent_suite_deferred_groups_remain_visible(self) -> None:
        all_groups = resolve_suite_task_groups('agent')
        deferred = [
            group.group_id
            for group in all_groups
            if not group.selected_for_initial_crl_wave
        ]
        self.assertEqual(deferred, ['digital_games', 'embodied_tasks'])

    def test_vlm_suite_tracks_eval_reference_root(self) -> None:
        vlm = resolve_suite_spec('vlm')
        self.assertEqual(vlm.external_code_root, 'VisuLogic-Train')
        self.assertEqual(vlm.eval_reference_root, 'VisuLogic-Eval')
