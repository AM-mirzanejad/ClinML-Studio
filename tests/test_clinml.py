"""Unit tests for ClinML Studio preprocessing, models, metrics, benchmark, and CLI."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from clinml.benchmark import run_benchmark  # noqa: E402
from clinml.cli import main as cli_main  # noqa: E402
from clinml.datasets import load_clinical_dataset  # noqa: E402
from clinml.reporters import render_html, render_json, render_markdown  # noqa: E402


class TestClinMLStudio(unittest.TestCase):
    def test_heart_failure_benchmark_achieves_strong_auc(self) -> None:
        df, target = load_clinical_dataset("heart_failure")
        suite = run_benchmark(df, target, dataset_name="heart_failure", n_splits=5)
        self.assertGreaterEqual(len(suite.results), 4)
        self.assertGreater(suite.results[0].metrics.roc_auc, 0.72)
        self.assertTrue(len(suite.feature_importance) > 0)

    def test_stroke_risk_with_categorical_encoding(self) -> None:
        df, target = load_clinical_dataset("stroke_risk")
        suite = run_benchmark(df, target, dataset_name="stroke_risk", n_splits=3)
        self.assertGreater(suite.results[0].metrics.roc_auc, 0.68)
        self.assertIn("ClinML Studio", render_markdown(suite))
        self.assertIn("<!doctype html>", render_html(suite).lower())
        parsed = json.loads(render_json(suite))
        self.assertEqual(parsed["dataset_name"], "stroke_risk")

    def test_cli_custom_csv_and_html_output(self) -> None:
        df, target = load_clinical_dataset("heart_failure")
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "sample.csv"
            html_path = Path(tmp) / "report.html"
            df.to_csv(csv_path, index=False)
            rc = cli_main(["benchmark", "--csv", str(csv_path), "--target", target, "--format", "html", "--output", str(html_path)])
            self.assertEqual(rc, 0)
            self.assertTrue(html_path.is_file())

    def test_web_studio_assets_syntax_and_security(self) -> None:
        root = Path(__file__).resolve().parent.parent
        for rel in ("docs/index.html", "docs/styles.css", "docs/app.js"):
            self.assertTrue((root / rel).is_file(), f"Missing {rel}")
        js = (root / "docs" / "app.js").read_text(encoding="utf-8")
        self.assertNotIn(".innerHTML", js)
        self.assertIn("UI_I18N", js)
        self.assertIn("runSuite", js)
        self.assertIn("renderPredictor", js)
        self.assertIn("hr_churn", js)
        html = (root / "docs" / "index.html").read_text(encoding="utf-8")
        self.assertIn("predictForm", html)
        self.assertIn("btnExportScoredCsv", html)
        proc = subprocess.run(["node", "--check", str(root / "docs" / "app.js")], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
