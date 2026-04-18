from __future__ import annotations

from continual_reasoning_gym._lazy_exports import build_lazy_exports

EXPORT_MAP = {
    'ReasoningGymDataset': (
        'continual_reasoning_gym.integration.substrate_bridge',
        'ReasoningGymDataset',
    ),
    'ReasoningGymRunner': (
        'continual_reasoning_gym.integration.substrate_bridge',
        'ReasoningGymRunner',
    ),
    'build_hydra_runtime_context': (
        'continual_reasoning_gym.integration.runtime_paths',
        'build_hydra_runtime_context',
    ),
    'build_model_runtime_context': (
        'continual_reasoning_gym.integration.runtime_paths',
        'build_model_runtime_context',
    ),
    'compare_tree_contents': (
        'continual_reasoning_gym.integration.upstream_guard',
        'compare_tree_contents',
    ),
    'compute_content_correctness': (
        'continual_reasoning_gym.integration.reward_bridge',
        'compute_content_correctness',
    ),
    'compute_format_correctness': (
        'continual_reasoning_gym.integration.reward_bridge',
        'compute_format_correctness',
    ),
    'compute_score': (
        'continual_reasoning_gym.integration.reward_bridge',
        'compute_score',
    ),
    'ensure_harmony_runtime_ready': (
        'continual_reasoning_gym.integration.harmony_bootstrap',
        'ensure_harmony_runtime_ready',
    ),
    'prepare_upstream_datasets': (
        'continual_reasoning_gym.integration.substrate_bridge',
        'prepare_upstream_datasets',
    ),
    'install_runtime_context': (
        'continual_reasoning_gym.integration.runtime_context',
        'install_runtime_context',
    ),
    'build_agent_family_result_payload': (
        'continual_reasoning_gym.integration.agent_suite_bridge',
        'build_agent_family_result_payload',
    ),
    'build_agent_suite_lane_manifest': (
        'continual_reasoning_gym.integration.agent_suite_lane',
        'build_agent_suite_lane_manifest',
    ),
    'build_agent_stage_end_eval_payload': (
        'continual_reasoning_gym.integration.agent_suite_bridge',
        'build_agent_stage_end_eval_payload',
    ),
    'build_agent_stage_end_eval_payload_from_rollout_logs': (
        'continual_reasoning_gym.integration.agent_suite_bridge',
        'build_agent_stage_end_eval_payload_from_rollout_logs',
    ),
    'build_agent_suite_live_contract': (
        'continual_reasoning_gym.integration.agent_suite_live',
        'build_agent_suite_live_contract',
    ),
    'build_agent_stage_end_eval_payload_from_artifacts': (
        'continual_reasoning_gym.integration.agent_suite_bridge',
        'build_agent_stage_end_eval_payload_from_artifacts',
    ),
    'build_vlm_family_result_payload': (
        'continual_reasoning_gym.integration.vlm_suite_bridge',
        'build_vlm_family_result_payload',
    ),
    'build_vlm_suite_benchmark_data_contract': (
        'continual_reasoning_gym.integration.vlm_suite_data',
        'build_vlm_suite_benchmark_data_contract',
    ),
    'build_vlm_stage_end_eval_payload_from_eval_artifacts': (
        'continual_reasoning_gym.integration.vlm_suite_bridge',
        'build_vlm_stage_end_eval_payload_from_eval_artifacts',
    ),
    'build_vlm_stage_end_eval_payload': (
        'continual_reasoning_gym.integration.vlm_suite_bridge',
        'build_vlm_stage_end_eval_payload',
    ),
    'build_vlm_suite_bridge_payload': (
        'continual_reasoning_gym.integration.vlm_suite_bridge',
        'build_vlm_suite_bridge_payload',
    ),
    'build_vlm_suite_lane_manifest': (
        'continual_reasoning_gym.integration.vlm_suite_lane',
        'build_vlm_suite_lane_manifest',
    ),
    'prepare_vlm_suite_stage_inputs': (
        'continual_reasoning_gym.integration.vlm_suite_lane',
        'prepare_vlm_suite_stage_inputs',
    ),
    'build_vlm_suite_live_contract': (
        'continual_reasoning_gym.integration.vlm_suite_live',
        'build_vlm_suite_live_contract',
    ),
    'build_vlm_suite_stage_stream_payload': (
        'continual_reasoning_gym.integration.vlm_suite_bridge',
        'build_vlm_suite_stage_stream_payload',
    ),
    'build_vlm_suite_stage_specs': (
        'continual_reasoning_gym.integration.vlm_suite_bridge',
        'build_vlm_suite_stage_specs',
    ),
    'audit_vlm_suite_lane_manifest': (
        'continual_reasoning_gym.integration.vlm_suite_lane',
        'validate_vlm_suite_lane_manifest',
    ),
    'validate_vlm_suite_lane_manifest': (
        'continual_reasoning_gym.integration.vlm_suite_lane',
        'validate_vlm_suite_lane_manifest',
    ),
    'write_vlm_suite_lane_manifest': (
        'continual_reasoning_gym.integration.vlm_suite_lane',
        'write_vlm_suite_lane_manifest',
    ),
    'audit_vlm_suite_live_prereqs': (
        'continual_reasoning_gym.integration.vlm_suite_live',
        'audit_vlm_suite_live_prereqs',
    ),
    'audit_vlm_suite_remote_handoff': (
        'continual_reasoning_gym.integration.vlm_suite_remote_handoff',
        'audit_vlm_suite_remote_handoff',
    ),
    'audit_vlm_suite_benchmark_data_root': (
        'continual_reasoning_gym.integration.vlm_suite_data',
        'audit_vlm_suite_benchmark_data_root',
    ),
    'bootstrap_vlm_suite_benchmark_data_root': (
        'continual_reasoning_gym.integration.vlm_suite_data',
        'bootstrap_vlm_suite_benchmark_data_root',
    ),
    'build_vlm_suite_train_data_contract': (
        'continual_reasoning_gym.integration.vlm_suite_train_data',
        'build_vlm_suite_train_data_contract',
    ),
    'audit_vlm_suite_train_data_root': (
        'continual_reasoning_gym.integration.vlm_suite_train_data',
        'audit_vlm_suite_train_data_root',
    ),
    'bootstrap_vlm_suite_train_data_root': (
        'continual_reasoning_gym.integration.vlm_suite_train_data',
        'bootstrap_vlm_suite_train_data_root',
    ),
    'sync_vlm_suite_train_data_links': (
        'continual_reasoning_gym.integration.vlm_suite_train_data',
        'sync_vlm_suite_train_data_links',
    ),
    'build_vlm_suite_local_ray_head_contract': (
        'continual_reasoning_gym.integration.vlm_suite_live',
        'build_vlm_suite_local_ray_head_contract',
    ),
    'build_vlm_suite_local_ray_head_command': (
        'continual_reasoning_gym.integration.vlm_suite_live',
        'build_vlm_suite_local_ray_head_command',
    ),
    'start_vlm_suite_local_ray_head': (
        'continual_reasoning_gym.integration.vlm_suite_live',
        'start_vlm_suite_local_ray_head',
    ),
    'build_agent_suite_bridge_payload': (
        'continual_reasoning_gym.integration.agent_suite_bridge',
        'build_agent_suite_bridge_payload',
    ),
    'build_agent_suite_stage_stream_payload': (
        'continual_reasoning_gym.integration.agent_suite_bridge',
        'build_agent_suite_stage_stream_payload',
    ),
    'build_agent_suite_stage_specs': (
        'continual_reasoning_gym.integration.agent_suite_bridge',
        'build_agent_suite_stage_specs',
    ),
    'audit_agent_suite_live_prereqs': (
        'continual_reasoning_gym.integration.agent_suite_live',
        'audit_agent_suite_live_prereqs',
    ),
    'audit_agent_suite_remote_handoff': (
        'continual_reasoning_gym.integration.agent_suite_remote_handoff',
        'audit_agent_suite_remote_handoff',
    ),
    'extract_agent_stage_metrics': (
        'continual_reasoning_gym.integration.agent_suite_extractors',
        'extract_agent_stage_metrics',
    ),
    'load_agent_rollout_records': (
        'continual_reasoning_gym.integration.agent_suite_bridge',
        'load_agent_rollout_records',
    ),
    'materialize_agent_suite_lane': (
        'continual_reasoning_gym.integration.agent_suite_lane',
        'materialize_agent_suite_lane',
    ),
    'materialize_vlm_suite_lane': (
        'continual_reasoning_gym.integration.vlm_suite_lane',
        'materialize_vlm_suite_lane',
    ),
    'run_vlm_suite_external_eval_stage': (
        'continual_reasoning_gym.integration.vlm_suite_lane',
        'run_vlm_suite_external_eval_stage',
    ),
    'run_vlm_suite_external_eval_lane': (
        'continual_reasoning_gym.integration.vlm_suite_lane',
        'run_vlm_suite_external_eval_lane',
    ),
    'run_agent_suite_external_eval_lane': (
        'continual_reasoning_gym.integration.agent_suite_lane',
        'run_agent_suite_external_eval_lane',
    ),
    'run_agent_suite_external_eval_stage': (
        'continual_reasoning_gym.integration.agent_suite_lane',
        'run_agent_suite_external_eval_stage',
    ),
    'validate_agent_suite_lane_manifest': (
        'continual_reasoning_gym.integration.agent_suite_lane',
        'validate_agent_suite_lane_manifest',
    ),
    'resolve_agent_rollout_step_dirs': (
        'continual_reasoning_gym.integration.agent_suite_bridge',
        'resolve_agent_rollout_step_dirs',
    ),
    'resolve_agent_stage_extractor_spec': (
        'continual_reasoning_gym.integration.agent_suite_extractors',
        'resolve_agent_stage_extractor_spec',
    ),
    'summarize_agent_rollout_records': (
        'continual_reasoning_gym.integration.agent_suite_bridge',
        'summarize_agent_rollout_records',
    ),
    'parse_agent_generation_eval_log': (
        'continual_reasoning_gym.integration.agent_suite_bridge',
        'parse_agent_generation_eval_log',
    ),
    'write_agent_family_result_outputs': (
        'continual_reasoning_gym.integration.agent_suite_bridge',
        'write_agent_family_result_outputs',
    ),
    'write_vlm_family_result_outputs': (
        'continual_reasoning_gym.integration.vlm_suite_bridge',
        'write_vlm_family_result_outputs',
    ),
    'load_vlm_eval_records': (
        'continual_reasoning_gym.integration.vlm_suite_bridge',
        'load_vlm_eval_records',
    ),
    'summarize_vlm_eval_records': (
        'continual_reasoning_gym.integration.vlm_suite_bridge',
        'summarize_vlm_eval_records',
    ),
    'AgentSuiteStageSpec': (
        'continual_reasoning_gym.integration.agent_suite_bridge',
        'AgentSuiteStageSpec',
    ),
    'AgentRolloutRecord': (
        'continual_reasoning_gym.integration.agent_suite_bridge',
        'AgentRolloutRecord',
    ),
    'AgentEvalSummary': (
        'continual_reasoning_gym.integration.agent_suite_bridge',
        'AgentEvalSummary',
    ),
    'AgentSuiteStageLiveContract': (
        'continual_reasoning_gym.integration.agent_suite_live',
        'AgentSuiteStageLiveContract',
    ),
    'AgentStageExtractorSpec': (
        'continual_reasoning_gym.integration.agent_suite_extractors',
        'AgentStageExtractorSpec',
    ),
    'VlmSuiteStageSpec': (
        'continual_reasoning_gym.integration.vlm_suite_bridge',
        'VlmSuiteStageSpec',
    ),
    'VlmSuiteBenchmarkDataContract': (
        'continual_reasoning_gym.integration.vlm_suite_data',
        'VlmSuiteBenchmarkDataContract',
    ),
    'VlmSuiteTrainDataContract': (
        'continual_reasoning_gym.integration.vlm_suite_train_data',
        'VlmSuiteTrainDataContract',
    ),
    'VlmSuiteRayHeadContract': (
        'continual_reasoning_gym.integration.vlm_suite_live',
        'VlmSuiteRayHeadContract',
    ),
    'VlmEvalRecord': (
        'continual_reasoning_gym.integration.vlm_suite_bridge',
        'VlmEvalRecord',
    ),
    'VlmSuiteLaneStage': (
        'continual_reasoning_gym.integration.vlm_suite_lane',
        'VlmSuiteLaneStage',
    ),
    'VlmSuiteTrainProfileContract': (
        'continual_reasoning_gym.integration.vlm_suite_live',
        'VlmSuiteTrainProfileContract',
    ),
    'remap_path_into_repo': (
        'continual_reasoning_gym.integration.runtime_paths',
        'remap_path_into_repo',
    ),
    'resolve_runtime_hooks': (
        'continual_reasoning_gym.integration.runtime_context',
        'resolve_runtime_hooks',
    ),
    'resolve_default_hydra_searchpath': (
        'continual_reasoning_gym.integration.runtime_paths',
        'resolve_default_hydra_searchpath',
    ),
}

__all__, __getattr__, __dir__ = build_lazy_exports(
    __name__,
    globals(),
    EXPORT_MAP,
)
