from __future__ import annotations

import subprocess
import sys
import unittest


class MLXCliTest(unittest.TestCase):
    def test_help_is_torch_free(self):
        proc = subprocess.run(
            [sys.executable, "-m", "freetoken.cli", "generate", "--help"],
            check=False, capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--backend {mlx}", proc.stdout)
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
