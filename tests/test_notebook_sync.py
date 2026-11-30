"""Checks that the PRD appendix safely reproduces the active notebook source."""
import ast
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BUILDER = ROOT / "build_notebook.py"
PRD = ROOT / "PRD.md"
NOTEBOOK = ROOT / "main.ipynb"


class TestNotebookSync(unittest.TestCase):
    def test_builder_refuses_to_overwrite_existing_notebook(self):
        before = NOTEBOOK.read_bytes()
        result = subprocess.run(
            [sys.executable, str(BUILDER), str(PRD), str(NOTEBOOK)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Tujuan sudah ada", result.stderr)
        self.assertEqual(NOTEBOOK.read_bytes(), before)

    def test_appendix_reproduces_active_cells_and_python_syntax(self):
        active = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "generated.ipynb"
            result = subprocess.run(
                [sys.executable, str(BUILDER), str(PRD), str(output)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            generated = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(len(generated["cells"]), 53)
        self.assertEqual(
            [c["id"] for c in generated["cells"]],
            [c["id"] for c in active["cells"]],
        )
        for expected, actual in zip(active["cells"], generated["cells"]):
            self.assertEqual(expected["source"], actual["source"], expected["id"])
            if actual["cell_type"] != "code":
                continue
            source = "".join(actual["source"])
            source = re.sub(r"(?m)^(\s*)!.*$", r"\1pass", source)
            ast.parse(source, filename=f"cell-{actual['id']}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
