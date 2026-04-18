from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from continual_reasoning_gym.integration.vlm_suite_data import (
    audit_vlm_suite_benchmark_data_root,
    bootstrap_vlm_suite_benchmark_data_root,
)


class VlmSuiteBenchmarkDataTest(unittest.TestCase):
    def test_bootstrap_and_audit_benchmark_data_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source_root = root / 'source'
            source_root.mkdir(parents=True, exist_ok=True)
            data_jsonl = source_root / 'data.jsonl'
            data_jsonl.write_text(
                '\n'.join(
                    json.dumps(row, ensure_ascii=False)
                    for row in [
                        {
                            'tag': 'Quantitative Reasoning',
                            'image_path': 'images/00000.png',
                            'question': 'q',
                            'label': 'A',
                        },
                        {
                            'tag': 'Spatial Reasoning',
                            'image_path': 'images/00001.png',
                            'question': 'q',
                            'label': 'B',
                        },
                    ]
                )
                + '\n',
                encoding='utf-8',
            )
            images_root = source_root / 'images'
            images_root.mkdir(parents=True, exist_ok=True)
            (images_root / '00000.png').write_text('fake-image', encoding='utf-8')
            (images_root / '00001.png').write_text('fake-image', encoding='utf-8')
            images_zip = source_root / 'images.zip'
            with zipfile.ZipFile(images_zip, 'w') as archive:
                archive.write(images_root / '00000.png', arcname='images/00000.png')
                archive.write(images_root / '00001.png', arcname='images/00001.png')

            data_root = root / 'benchmark_data'
            result = bootstrap_vlm_suite_benchmark_data_root(
                data_root=data_root,
                url_map={
                    'data.jsonl': data_jsonl.as_uri(),
                    'images.zip': images_zip.as_uri(),
                },
            )
            self.assertTrue(result['ready'])
            self.assertEqual(result['data_row_count'], 2)
            self.assertEqual(result['image_file_count'], 2)
            audit_payload = audit_vlm_suite_benchmark_data_root(data_root=data_root)
            self.assertTrue(audit_payload['ready'])
            self.assertTrue(audit_payload['data_jsonl_exists'])
            self.assertTrue(audit_payload['images_dir_exists'])


if __name__ == '__main__':
    unittest.main()
