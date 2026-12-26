import ast
from pathlib import Path
import unittest


HERE = Path(__file__).resolve().parents[1]


class RouteExtractorStaticTests(unittest.TestCase):
    def test_module_is_stdlib_importable_without_mlx(self):
        tree = ast.parse((HERE / "routes.py").read_text())
        imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
        names = {alias.name.split(".")[0] for node in imports for alias in node.names}
        self.assertNotIn("mlx", names)
        self.assertNotIn("mlx_lm", names)

    def test_prompts_are_fixed_and_extract_contract_is_32_tokens(self):
        namespace = {}
        code = compile((HERE / "routes.py").read_text(), "routes.py", "exec")
        exec(code, namespace)
        self.assertEqual(set(namespace["PROMPTS"]), {"en", "zh", "code"})
        self.assertEqual(namespace["TOKENS"], 32)
        self.assertTrue(all(isinstance(text, str) and text for text in namespace["PROMPTS"].values()))

    def test_no_full_model_loader_or_expert_execution(self):
        source = (HERE / "routes.py").read_text()
        self.assertNotIn("mlx_lm.load", source)
        self.assertIn("os.pread", source)
        self.assertIn("model.embed_tokens.weight", source)
        self.assertIn('linear(post, "mlp.gate")', source)


if __name__ == "__main__":
    unittest.main()
