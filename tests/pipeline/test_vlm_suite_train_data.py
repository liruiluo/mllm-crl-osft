from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from continual_reasoning_gym.integration.vlm_suite_train_data import (
    audit_vlm_suite_train_data_root,
    bootstrap_vlm_suite_train_data_root,
    sync_vlm_suite_train_data_links,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class VlmSuiteTrainDataTest(unittest.TestCase):
    def test_bootstrap_and_audit_ready_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            fixture_root = tmp_root / 'fixture'
            fixture_root.mkdir(parents=True, exist_ok=True)
            data_root = tmp_root / 'VisuLogic-Train-data'
            qwen_path = fixture_root / 'visulogic_train_qwen.jsonl'
            internvl_path = fixture_root / 'visulogic_train_internvl.jsonl'
            solution_path = fixture_root / 'visulogic_train_solution.jsonl'
            images_zip_path = fixture_root / 'images.zip'
            qwen_path.write_text('{"answer": "A"}\n', encoding='utf-8')
            internvl_path.write_text('{"answer": "B"}\n', encoding='utf-8')
            solution_path.write_text('{"answer": "C"}\n', encoding='utf-8')
            with zipfile.ZipFile(images_zip_path, 'w') as archive:
                archive.writestr('images/00000.png', b'png')
            result = bootstrap_vlm_suite_train_data_root(
                data_root=data_root,
                url_map={
                    'visulogic_train_qwen.jsonl': qwen_path.as_uri(),
                    'visulogic_train_internvl.jsonl': internvl_path.as_uri(),
                    'visulogic_train_solution.jsonl': solution_path.as_uri(),
                    'images.zip': images_zip_path.as_uri(),
                },
            )
            self.assertTrue(result['ready'])
            self.assertEqual(result['qwen_row_count'], 1)
            self.assertEqual(result['internvl_row_count'], 1)
            self.assertEqual(result['image_file_count'], 1)
            audit_payload = audit_vlm_suite_train_data_root(data_root=data_root)
            self.assertTrue(audit_payload['ready'])

    def test_sync_train_data_links_into_vlm_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            data_root = tmp_root / 'train-data'
            vlm_root = tmp_root / 'VisuLogic-Train'
            examples_root = vlm_root / 'examples' / 'visulogic'
            examples_root.mkdir(parents=True, exist_ok=True)
            (data_root / 'images').mkdir(parents=True, exist_ok=True)
            (data_root / 'images' / '00000.png').write_bytes(b'png')
            (data_root / 'visulogic_train_qwen.jsonl').write_text('[]\n', encoding='utf-8')
            (data_root / 'visulogic_train_internvl.jsonl').write_text('[]\n', encoding='utf-8')
            result = sync_vlm_suite_train_data_links(
                vlm_root=vlm_root,
                data_root=data_root,
            )
            self.assertTrue(result['ready'])
            self.assertTrue((examples_root / 'visulogic_train_qwen.jsonl').is_symlink())
            self.assertTrue((examples_root / 'visulogic_train_internvl.jsonl').is_symlink())
            self.assertTrue((examples_root / 'images').is_symlink())

    def test_bootstrap_cli_can_link_into_vlm_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            fixture_root = tmp_root / 'fixture'
            fixture_root.mkdir(parents=True, exist_ok=True)
            data_root = tmp_root / 'train-data'
            vlm_root = tmp_root / 'VisuLogic-Train'
            (vlm_root / 'examples' / 'visulogic').mkdir(parents=True, exist_ok=True)
            qwen_path = fixture_root / 'visulogic_train_qwen.jsonl'
            internvl_path = fixture_root / 'visulogic_train_internvl.jsonl'
            solution_path = fixture_root / 'visulogic_train_solution.jsonl'
            images_zip_path = fixture_root / 'images.zip'
            qwen_path.write_text('[]\n', encoding='utf-8')
            internvl_path.write_text('[]\n', encoding='utf-8')
            solution_path.write_text('[]\n', encoding='utf-8')
            with zipfile.ZipFile(images_zip_path, 'w') as archive:
                archive.writestr('images/00000.png', b'png')
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/prepare/bootstrap_vlm_suite_train_data.py'),
                    '--data-root', str(data_root),
                    '--vlm-root', str(vlm_root),
                    '--qwen-url', qwen_path.as_uri(),
                    '--internvl-url', internvl_path.as_uri(),
                    '--solution-url', solution_path.as_uri(),
                    '--images-url', images_zip_path.as_uri(),
                    '--link-into-vlm-root',
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertTrue(payload['bootstrap']['ready'])
            self.assertTrue(payload['links']['ready'])


if __name__ == '__main__':
    unittest.main()
