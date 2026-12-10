"""Reporters for ClinML Studio: Markdown, JSON, and Interactive HTML Explainability Dashboard."""

from __future__ import annotations

import html
import json
from dataclasses import asdict

from .benchmark import BenchmarkSuiteResult


def render_markdown(suite: BenchmarkSuiteResult) -> str:
    rows = "\n".join(
        f"| **{r.name}** | **{r.metrics.roc_auc:.4f}** | {r.metrics.f1:.4f} | {r.metrics.accuracy:.4f} | {r.metrics.precision:.4f} | {r.metrics.recall:.4f} |"
        for r in suite.results
    )
    imp_rows = "\n".join(
        f"| `{name}` | {score:.4f} |" for name, score in suite.feature_importance[:8]
    )
    return "\n".join(
        [
            f"# 🫀 ClinML Studio Benchmark — `{suite.dataset_name}`",
            "",
            f"**Samples:** `{suite.n_samples}` • **Features:** `{suite.n_features}` • **Positive Rate:** `{suite.positive_rate * 100:.1f}%` • **Champion:** **{suite.champion_model}**",
            "",
            "## Model Leaderboard (5-Fold Stratified CV)",
            "| Model | ROC-AUC | F1 | Accuracy | Precision | Recall |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            rows,
            "",
            "## Permutation Feature Importance (Champion)",
            "| Feature | Mean AUC Drop |",
            "| :--- | :---: |",
            imp_rows,
            "",
        ]
    )


def render_json(suite: BenchmarkSuiteResult) -> str:
    data = asdict(suite)
    for r in data["results"]:
        r.pop("oof_probs", None)
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def render_html(suite: BenchmarkSuiteResult) -> str:
    champ = suite.results[0].metrics
    max_imp = max((v for _, v in suite.feature_importance), default=0.01) or 0.01

    roc_pts = " ".join(
        f"{20 + x * 240:.1f},{240 - y * 220:.1f}"
        for x, y in zip(suite.roc_fpr, suite.roc_tpr)
    )
    leaderboard = "\n".join(
        f'<tr><td><b>{html.escape(r.name)}</b></td><td><b>{r.metrics.roc_auc:.4f}</b></td><td>{r.metrics.f1:.4f}</td><td>{r.metrics.accuracy:.4f}</td><td>{r.metrics.precision:.4f}</td><td>{r.metrics.recall:.4f}</td></tr>'
        for r in suite.results
    )
    imp_bars = "\n".join(
        f'''<div style="margin-bottom:10px;">
          <div style="display:flex;justify-content:space-between;font-size:0.84rem;"><span>{html.escape(name)}</span><b>{val:.4f}</b></div>
          <div style="height:8px;background:#1e293b;border-radius:999px;overflow:hidden;margin-top:4px;">
            <div style="height:100%;width:{min(100, (val / max_imp) * 100):.1f}%;background:#38bdf8;border-radius:999px;"></div>
          </div>
        </div>'''
        for name, val in suite.feature_importance[:8]
    )

    return f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ClinML Studio — {html.escape(suite.dataset_name)}</title>
  <style>
    body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#050D1A; color:#F8FAFC; }}
    .wrap {{ max-width:1040px; margin:0 auto; padding:28px 20px; }}
    .hero {{ background:linear-gradient(135deg,#081428,#0F294A); border:1px solid #1E3A8A; border-radius:18px; padding:24px; margin-bottom:20px; }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:16px; margin:20px 0; }}
    .card {{ background:#0B1C36; border:1px solid #1E3A8A; border-radius:14px; padding:18px; }}
    table {{ width:100%; border-collapse:collapse; background:#0B1C36; border:1px solid #1E3A8A; border-radius:14px; overflow:hidden; }}
    th, td {{ padding:11px 14px; border-bottom:1px solid #1E3A8A; text-align:left; font-size:0.86rem; }}
    th {{ background:#0F294A; color:#94A3B8; font-size:0.75rem; text-transform:uppercase; }}
    .cm {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; text-align:center; margin-top:12px; }}
    .cm div {{ background:#0F294A; padding:14px; border-radius:10px; border:1px solid #1E3A8A; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <h1 style="margin:0;">🫀 ClinML Studio — {html.escape(suite.dataset_name)}</h1>
      <p style="color:#94A3B8;margin-top:6px;">{suite.n_samples} samples • {suite.n_features} features • Champion: <b style="color:#38BDF8;">{html.escape(suite.champion_model)}</b> (ROC-AUC {champ.roc_auc:.4f})</p>
    </div>

    <table>
      <thead><tr><th>Model</th><th>ROC-AUC</th><th>F1</th><th>Accuracy</th><th>Precision</th><th>Recall</th></tr></thead>
      <tbody>{leaderboard}</tbody>
    </table>

    <div class="grid">
      <div class="card">
        <h3 style="margin-top:0;">📈 Champion ROC Curve (AUC = {champ.roc_auc:.4f})</h3>
        <svg width="280" height="260" viewBox="0 0 280 260">
          <rect x="20" y="20" width="240" height="220" fill="#061021" stroke="#1E3A8A"/>
          <line x1="20" y1="240" x2="260" y2="20" stroke="#475569" stroke-dasharray="4 4"/>
          <polyline points="{roc_pts}" fill="none" stroke="#38BDF8" stroke-width="2.5"/>
        </svg>
      </div>

      <div class="card">
        <h3 style="margin-top:0;">🧬 Permutation Feature Importance</h3>
        {imp_bars}
        <h4>Confusion Matrix (Champion)</h4>
        <div class="cm">
          <div><b>TN: {champ.tn}</b><br/><small>True Neg</small></div>
          <div><b>FP: {champ.fp}</b><br/><small>False Pos</small></div>
          <div><b>FN: {champ.fn}</b><br/><small>False Neg</small></div>
          <div><b>TP: {champ.tp}</b><br/><small>True Pos</small></div>
        </div>
      </div>
    </div>
  </div>
</body>
</html>'''
