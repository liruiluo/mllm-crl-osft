from __future__ import annotations

from continual_reasoning_gym._lazy_exports import build_lazy_exports

EXPORT_MAP = {
    'DEFAULT_BASE_ABILITY_TASKS': (
        'continual_reasoning_gym.base_ability.summary',
        'DEFAULT_BASE_ABILITY_TASKS',
    ),
    'safe_mean': (
        'continual_reasoning_gym.base_ability.summary',
        'safe_mean',
    ),
    'average_base_ability_score': (
        'continual_reasoning_gym.base_ability.summary',
        'average_base_ability_score',
    ),
    'base_ability_retention': (
        'continual_reasoning_gym.base_ability.summary',
        'base_ability_retention',
    ),
    'BaseAbilitySummary': (
        'continual_reasoning_gym.base_ability.summary',
        'BaseAbilitySummary',
    ),
    'summarize_base_ability': (
        'continual_reasoning_gym.base_ability.summary',
        'summarize_base_ability',
    ),
    'ExternalAbilitySuiteSpec': (
        'continual_reasoning_gym.base_ability.suites',
        'ExternalAbilitySuiteSpec',
    ),
    'EXTERNAL_ABILITY_SUITES': (
        'continual_reasoning_gym.base_ability.suites',
        'EXTERNAL_ABILITY_SUITES',
    ),
    'DEFAULT_EXTERNAL_SUITE_IDS': (
        'continual_reasoning_gym.base_ability.suites',
        'DEFAULT_EXTERNAL_SUITE_IDS',
    ),
    'suite_spec_map': (
        'continual_reasoning_gym.base_ability.suites',
        'suite_spec_map',
    ),
    'normalize_suite_id': (
        'continual_reasoning_gym.base_ability.suites',
        'normalize_suite_id',
    ),
    'get_suite_spec': (
        'continual_reasoning_gym.base_ability.suites',
        'get_suite_spec',
    ),
    'resolve_lm_eval_task_name': (
        'continual_reasoning_gym.base_ability.suites',
        'resolve_lm_eval_task_name',
    ),
    'resolve_lm_eval_metric_keys': (
        'continual_reasoning_gym.base_ability.suites',
        'resolve_lm_eval_metric_keys',
    ),
    'resolve_suite_ids': (
        'continual_reasoning_gym.base_ability.suites',
        'resolve_suite_ids',
    ),
    'ordered_score_vector': (
        'continual_reasoning_gym.base_ability.suites',
        'ordered_score_vector',
    ),
    'build_external_score_template': (
        'continual_reasoning_gym.base_ability.suites',
        'build_external_score_template',
    ),
    'build_external_base_ability_template': (
        'continual_reasoning_gym.base_ability.suites',
        'build_external_base_ability_template',
    ),
    'BaseProbeTask': (
        'continual_reasoning_gym.base_ability.probes',
        'BaseProbeTask',
    ),
    'BASE_PROBE_TASKS': (
        'continual_reasoning_gym.base_ability.probes',
        'BASE_PROBE_TASKS',
    ),
    'parse_hydra_override_value': (
        'continual_reasoning_gym.base_ability.external_eval',
        'parse_hydra_override_value',
    ),
    'ExternalCheckpointSpec': (
        'continual_reasoning_gym.base_ability.external_eval',
        'ExternalCheckpointSpec',
    ),
    'ExternalBaseAbilityRunSpec': (
        'continual_reasoning_gym.base_ability.external_eval',
        'ExternalBaseAbilityRunSpec',
    ),
    'checkpoint_label_sort_key': (
        'continual_reasoning_gym.base_ability.external_eval',
        'checkpoint_label_sort_key',
    ),
    'canonicalize_checkpoint_scores': (
        'continual_reasoning_gym.base_ability.external_eval',
        'canonicalize_checkpoint_scores',
    ),
    'list_checkpoint_dirs': (
        'continual_reasoning_gym.base_ability.external_eval',
        'list_checkpoint_dirs',
    ),
    'is_loadable_hf_model_dir': (
        'continual_reasoning_gym.base_ability.external_eval',
        'is_loadable_hf_model_dir',
    ),
    'resolve_external_checkpoint_root': (
        'continual_reasoning_gym.base_ability.external_eval',
        'resolve_external_checkpoint_root',
    ),
    'list_checkpoint_entries': (
        'continual_reasoning_gym.base_ability.external_eval',
        'list_checkpoint_entries',
    ),
    'build_external_base_ability_run_spec': (
        'continual_reasoning_gym.base_ability.external_eval',
        'build_external_base_ability_run_spec',
    ),
    'write_external_base_ability_run_spec': (
        'continual_reasoning_gym.base_ability.external_eval',
        'write_external_base_ability_run_spec',
    ),
    'build_external_base_ability_payload': (
        'continual_reasoning_gym.base_ability.external_eval',
        'build_external_base_ability_payload',
    ),
    'collect_lm_eval_harness_checkpoint_scores': (
        'continual_reasoning_gym.base_ability.external_eval',
        'collect_lm_eval_harness_checkpoint_scores',
    ),
    'materialize_external_base_ability_from_lm_eval_harness': (
        'continual_reasoning_gym.base_ability.external_eval',
        'materialize_external_base_ability_from_lm_eval_harness',
    ),
}

__all__, __getattr__, __dir__ = build_lazy_exports(
    __name__,
    globals(),
    EXPORT_MAP,
)
