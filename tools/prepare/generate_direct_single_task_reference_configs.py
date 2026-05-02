#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Generate direct-single-task reference configs from a canonical CRL task config.'
    )
    parser.add_argument('--source-config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = yaml.safe_load(args.source_config.read_text())
    datasets = payload['reasoning_gym']['datasets']
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest_tasks = []
    for task_name, task_payload in datasets.items():
        task_config = {
            'reasoning_gym': {
                'dataset_size': payload['reasoning_gym'].get('dataset_size', 20000),
                'developer_prompt': payload['reasoning_gym'].get('developer_prompt', 'DeepSeekZero'),
                'datasets': {task_name: task_payload},
            },
            'curriculum': payload.get('curriculum', {'enabled': False}),
            'crl': {
                **payload.get('crl', {}),
                'enabled': False,
            },
            'reference_suite': {
                'reference_type': 'direct_single_task',
                'source_task_config': str(args.source_config),
                'task_name': task_name,
            },
        }
        config_path = args.output_dir / f'{task_name}.yaml'
        config_path.write_text(yaml.safe_dump(task_config, sort_keys=False, allow_unicode=True))
        manifest_tasks.append({
            'task_name': task_name,
            'config_path': str(config_path),
            'status': 'not_started',
        })

    manifest = {
        'suite_type': 'direct_single_task_reference',
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'source_config': str(args.source_config),
        'crl_enabled': False,
        'tasks': manifest_tasks,
    }
    (args.output_dir / '_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
