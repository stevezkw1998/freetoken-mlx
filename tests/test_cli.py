import os
import subprocess
import sys
import unittest
import json


class CLITest(unittest.TestCase):
    def test_help_without_mlx(self):
        env = dict(os.environ, PYTHONPATH="src")
        result = subprocess.run([sys.executable, "-m", "freetoken_mlx.cli", "--help"], env=env, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0)
        self.assertIn("--expert-cache", result.stdout)

    def test_demo_is_executable(self):
        env = dict(os.environ, PYTHONPATH="src")
        result = subprocess.run([sys.executable, "-m", "freetoken_mlx.cli", "--demo", "--json", "--expert-cache", "2"], env=env, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["mode"], "demo")
        self.assertGreater(report["generated_tokens"], 0)
        self.assertGreater(report["expert_cache"]["hits"], 0)
        self.assertGreater(report["expert_cache"]["evictions"], 0)


if __name__ == "__main__":
    unittest.main()
