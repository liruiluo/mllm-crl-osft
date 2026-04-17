from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

from continual_reasoning_gym.core.methods import (
    METHOD_SPECS,
    method_ids_by_family,
    method_spec_map,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestMethodsRegistry(unittest.TestCase):
    def test_method_spec_map_is_consistent_and_returns_copy(self):
        method_specs = method_spec_map()
        expected_ids = [spec.method_id for spec in METHOD_SPECS]

        self.assertEqual(sorted(method_specs), sorted(expected_ids))
        removed = method_specs.pop('osft')
        self.assertEqual(removed.method_id, 'osft')
        self.assertIn('osft', method_spec_map())

    def test_method_ids_by_family_matches_specs(self):
        expected: dict[str, list[str]] = {}
        for spec in METHOD_SPECS:
            expected.setdefault(spec.family, []).append(spec.method_id)
        self.assertEqual(method_ids_by_family(), expected)

    def test_root_package_lists_export_without_loading_methods(self):
        code = '\n'.join(
            [
                'import importlib, sys',
                (
                    'module = importlib.import_module('
                    '"continual_reasoning_gym"'
                    ')'
                ),
                (
                    'print("methods_loaded_before", '
                    '"continual_reasoning_gym.core.methods" in sys.modules)'
                ),
                'exports = dir(module)',
                (
                    'print("dir_has_method_spec_map", '
                    '"method_spec_map" in exports)'
                ),
                (
                    'print("methods_loaded_after_dir", '
                    '"continual_reasoning_gym.core.methods" in sys.modules)'
                ),
                'registry = module.method_spec_map()',
                (
                    'print("methods_loaded_after_attr", '
                    '"continual_reasoning_gym.core.methods" in sys.modules)'
                ),
                'print("has_osft", "osft" in registry)',
            ]
        )
        result = subprocess.run(
            [sys.executable, '-c', code],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('methods_loaded_before False', result.stdout)
        self.assertIn('dir_has_method_spec_map True', result.stdout)
        self.assertIn('methods_loaded_after_dir False', result.stdout)
        self.assertIn('methods_loaded_after_attr True', result.stdout)
        self.assertIn('has_osft True', result.stdout)


if __name__ == '__main__':
    unittest.main()
