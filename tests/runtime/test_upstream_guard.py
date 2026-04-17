from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from continual_reasoning_gym.integration.upstream_guard import compare_tree_contents


class TestCompareTreeContents(unittest.TestCase):
    def test_reports_diff_missing_and_local_only(self):
        with (
            tempfile.TemporaryDirectory() as upstream_dir,
            tempfile.TemporaryDirectory() as local_dir,
        ):
            upstream_root = Path(upstream_dir)
            local_root = Path(local_dir)

            (upstream_root / 'same.py').write_text('same')
            (local_root / 'same.py').write_text('same')

            (upstream_root / 'diff.py').write_text('upstream')
            (local_root / 'diff.py').write_text('local')

            (upstream_root / 'missing.py').write_text('upstream-only')
            (local_root / 'local_only.py').write_text('local-only')

            (local_root / '__pycache__').mkdir()
            (local_root / '__pycache__' / 'ignored.pyc').write_bytes(b'x')

            summary = compare_tree_contents(
                upstream_root=upstream_root,
                local_root=local_root,
            )

            self.assertFalse(summary.is_clean)
            self.assertEqual(summary.differing, ('diff.py',))
            self.assertEqual(summary.missing_local, ('missing.py',))
            self.assertEqual(summary.local_only, ('local_only.py',))


if __name__ == '__main__':
    unittest.main()
