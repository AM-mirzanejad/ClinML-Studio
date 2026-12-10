"""CLI entry point for ClinML Studio."""

from __future__ import annotations

import argparse
from pathlib import Path

from .benchmark import run_benchmark
from .datasets import load_clinical_dataset
from .reporters import render_html, render_json, render_markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="clinml", description="ClinML Studio — Clinical & Tabular ML Benchmark CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("benchmark", help="Run 5-fold Stratified CV benchmark and explainability")
    p_bench.add_argument("--dataset", choices=["heart_failure", "stroke_risk"], default="heart_failure")
    p_bench.add_argument("--csv", default="", help="Optional path to custom CSV file")
    p_bench.add_argument("--target", default="target", help="Target column name for custom CSV")
    p_bench.add_argument("--folds", type=int, default=5, help="Number of stratified folds")
    p_bench.add_argument("--format", choices=["markdown", "json", "html"], default="markdown")
    p_bench.add_argument("--output", default="", help="Output file path")

    args = parser.parse_args(argv)
    if args.command == "benchmark":
        df, target_col = load_clinical_dataset(args.dataset, args.csv, args.target)
        ds_name = Path(args.csv).stem if args.csv else args.dataset
        suite = run_benchmark(df, target_col, dataset_name=ds_name, n_splits=args.folds)

        if args.format == "json":
            out = render_json(suite)
        elif args.format == "html":
            out = render_html(suite)
        else:
            out = render_markdown(suite)

        if args.output:
            Path(args.output).write_text(out, encoding="utf-8")
        else:
            print(out)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
