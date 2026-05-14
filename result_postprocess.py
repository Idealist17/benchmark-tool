from __future__ import annotations

import csv
from datetime import datetime
import json
import sys
from argparse import ArgumentParser
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "out"
VERSION_PREFIX = "BFCL_v4"

BFCL_SHOW_FIELD_MAPPING = {
    "simple_python": ("non_live", "Python Simple AST"),
    "simple_java": ("non_live", "Java Simple AST"),
    "simple_javascript": ("non_live", "JavaScript Simple AST"),
    "multiple": ("non_live", "Multiple AST"),
    "parallel": ("non_live", "Parallel AST"),
    "parallel_multiple": ("non_live", "Parallel Multiple AST"),
    "irrelevance": ("non_live", "Irrelevance Detection"),
    "live_simple": ("live", "Python Simple AST"),
    "live_multiple": ("live", "Python Multiple AST"),
    "live_parallel": ("live", "Python Parallel AST"),
    "live_parallel_multiple": ("live", "Python Parallel Multiple AST"),
    "live_irrelevance": ("live", "Irrelevance Detection"),
    "live_relevance": ("live", "Relevance Detection"),
    "multi_turn_base": ("multi_turn", "Base"),
}

BFCL_SHOW_LABELS = {
    "simple_python": "单轮单工具调用（Python schema）",
    "simple_java": "单轮单工具调用（Java schema）",
    "simple_javascript": "单轮单工具调用（JavaScript schema）",
    "multiple": "单轮顺序多工具调用",
    "parallel": "单轮并行多工具调用",
    "parallel_multiple": "单轮并行+顺序混合调用",
    "irrelevance": "无关工具识别",
    "live_simple": "真实场景用例下单轮单工具调用",
    "live_multiple": "真实场景用例下单轮顺序多工具调用",
    "live_parallel": "真实场景用例下单轮并行多工具调用",
    "live_parallel_multiple": "真实场景用例下并行+顺序混合调用",
    "live_irrelevance": "真实场景用例下无关工具识别",
    "live_relevance": "真实场景用例下相关工具调用",
    "multi_turn_base": "标准多轮工具调用",
}

BFCL_CATEGORY_FILE_LAYOUT = {
    "simple_python": ("non_live", f"{VERSION_PREFIX}_simple_python_result.json"),
    "simple_java": ("non_live", f"{VERSION_PREFIX}_simple_java_result.json"),
    "simple_javascript": ("non_live", f"{VERSION_PREFIX}_simple_javascript_result.json"),
    "multiple": ("non_live", f"{VERSION_PREFIX}_multiple_result.json"),
    "parallel": ("non_live", f"{VERSION_PREFIX}_parallel_result.json"),
    "parallel_multiple": ("non_live", f"{VERSION_PREFIX}_parallel_multiple_result.json"),
    "irrelevance": ("non_live", f"{VERSION_PREFIX}_irrelevance_result.json"),
    "live_simple": ("live", f"{VERSION_PREFIX}_live_simple_result.json"),
    "live_multiple": ("live", f"{VERSION_PREFIX}_live_multiple_result.json"),
    "live_parallel": ("live", f"{VERSION_PREFIX}_live_parallel_result.json"),
    "live_parallel_multiple": ("live", f"{VERSION_PREFIX}_live_parallel_multiple_result.json"),
    "live_irrelevance": ("live", f"{VERSION_PREFIX}_live_irrelevance_result.json"),
    "live_relevance": ("live", f"{VERSION_PREFIX}_live_relevance_result.json"),
    "multi_turn_base": ("multi_turn", f"{VERSION_PREFIX}_multi_turn_base_result.json"),
}


def _parse_percentage(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.endswith("%"):
            stripped = stripped[:-1]
        try:
            return float(stripped)
        except ValueError:
            return None
    return None


def _format_percentage(value: float) -> str:
    return f"{value:.2f}%"


def _flatten_numeric_values(value: Any) -> list[float]:
    if value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, list):
        flattened: list[float] = []
        for item in value:
            flattened.extend(_flatten_numeric_values(item))
        return flattened
    return []


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def get_output_path(run_id: str) -> Path:
    return OUT_DIR / run_id / "result.json"


def get_bfcl_show_path(run_id: str) -> Path:
    return OUT_DIR / run_id / "result_show_bfcl.json"


def get_report_root(timestamp: str | None = None) -> Path:
    return OUT_DIR / "reports" / (timestamp or datetime.now().strftime("%Y%m%d_%H%M%S"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        entries.append(json.loads(line))
    return entries


def _collect_bfcl_category_tokens(bfcl: dict[str, Any], category: str) -> tuple[int, int]:
    result_dir = Path(bfcl["artifacts"]["result_dir"]) / str(bfcl.get("model"))
    if category not in BFCL_CATEGORY_FILE_LAYOUT:
        return 0, 0

    subdir, filename = BFCL_CATEGORY_FILE_LAYOUT[category]
    path = result_dir / subdir / filename
    if not path.exists():
        return 0, 0

    total_input = 0
    total_output = 0
    for entry in _read_jsonl(path):
        total_input += int(sum(_flatten_numeric_values(entry.get("input_token_count"))))
        total_output += int(sum(_flatten_numeric_values(entry.get("output_token_count"))))
    return total_input, total_output


def build_bfcl_show_report(report: dict[str, Any]) -> dict[str, Any] | None:
    bfcl = report.get("benchmarks", {}).get("bfcl_v4")
    if not isinstance(bfcl, dict) or "overall" not in bfcl:
        return None

    measured_categories: dict[str, Any] = {}
    measured_values: list[float] = []
    total_input_tokens = 0
    total_output_tokens = 0
    configured_categories = bfcl.get("categories")
    included_categories = set(configured_categories) if isinstance(configured_categories, list) else set(BFCL_SHOW_FIELD_MAPPING)

    for category, (section_name, field_name) in BFCL_SHOW_FIELD_MAPPING.items():
        if category not in included_categories:
            continue
        section = bfcl.get(section_name, {})
        accuracy = section.get(field_name)
        parsed_accuracy = _parse_percentage(accuracy)
        if parsed_accuracy is not None:
            measured_values.append(parsed_accuracy)
        input_tokens, output_tokens = _collect_bfcl_category_tokens(bfcl, category)
        total_input_tokens += input_tokens
        total_output_tokens += output_tokens
        measured_categories[category] = {
            "label": BFCL_SHOW_LABELS[category],
            "section": section_name,
            "field": field_name,
            "accuracy": accuracy,
            "token_input": input_tokens,
            "token_output": output_tokens,
        }

    overall_accuracy = None
    if measured_values:
        overall_accuracy = _format_percentage(sum(measured_values) / len(measured_values))

    return {
        "run_id": report.get("run_id"),
        "target": report.get("target"),
        "source_result": report.get("output_path"),
        "benchmark": "bfcl_v4",
        "model": bfcl.get("model"),
        "summary": {
            "overall_accuracy": overall_accuracy,
            "total_token_input": total_input_tokens,
            "total_token_output": total_output_tokens,
        },
        "measured_categories": measured_categories,
    }


def process_run(run_id: str) -> dict[str, str]:
    result_path = get_output_path(run_id)
    if not result_path.exists():
        raise FileNotFoundError(f"Result file not found: {result_path}")

    report = _read_json(result_path)
    written: dict[str, str] = {"result": str(result_path)}

    bfcl_show = build_bfcl_show_report(report)
    if bfcl_show is not None:
        bfcl_show_path = get_bfcl_show_path(run_id)
        _write_json(bfcl_show_path, bfcl_show)
        written["result_show_bfcl"] = str(bfcl_show_path)

    return written


def _load_show_or_build(report: dict[str, Any]) -> dict[str, Any] | None:
    run_id = report.get("run_id")
    if isinstance(run_id, str):
        show_path = get_bfcl_show_path(run_id)
        if show_path.exists():
            return _read_json(show_path)
    return build_bfcl_show_report(report)


def _report_row(report: dict[str, Any]) -> dict[str, Any]:
    bfcl = report.get("benchmarks", {}).get("bfcl_v4") if isinstance(report.get("benchmarks"), dict) else None
    show = _load_show_or_build(report)
    summary = report.get("summary", {}) if isinstance(report.get("summary"), dict) else {}
    row: dict[str, Any] = {
        "run_id": report.get("run_id"),
        "model": report.get("input", {}).get("model") if isinstance(report.get("input"), dict) else None,
        "target": report.get("target"),
        "bfcl_overall_acc": summary.get("bfcl_overall_acc"),
        "show_overall_accuracy": None,
        "total_token_input": None,
        "total_token_output": None,
        "error": None,
    }
    if isinstance(bfcl, dict) and "error" in bfcl:
        row["error"] = bfcl.get("error")
    if show:
        row["model"] = show.get("model") or row["model"]
        show_summary = show.get("summary", {})
        row["show_overall_accuracy"] = show_summary.get("overall_accuracy")
        row["total_token_input"] = show_summary.get("total_token_input")
        row["total_token_output"] = show_summary.get("total_token_output")
        for category, payload in show.get("measured_categories", {}).items():
            if isinstance(payload, dict):
                row[f"{category}_accuracy"] = payload.get("accuracy")
    return row


def build_comparison_report(run_ids: list[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for run_id in run_ids:
        result_path = get_output_path(run_id)
        if not result_path.exists():
            warnings.append(f"missing result.json for run_id={run_id}: {result_path}")
            continue
        report = _read_json(result_path)
        rows.append(_report_row(report))
    return {"run_ids": run_ids, "rows": rows, "warnings": warnings}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_id",
        "model",
        "target",
        "bfcl_overall_acc",
        "show_overall_accuracy",
        "total_token_input",
        "total_token_output",
        "error",
    ]
    extra_fields = sorted({key for row in rows for key in row if key not in fieldnames})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames + extra_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _markdown_table(rows: list[dict[str, Any]], fields: list[str]) -> str:
    if not rows:
        return "_No rows._\n"
    header = "| " + " | ".join(fields) + " |"
    sep = "| " + " | ".join("---" for _ in fields) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(str(row.get(field, "")) for field in fields) + " |")
    return "\n".join([header, sep, *body]) + "\n"


def _build_markdown(payload: dict[str, Any]) -> str:
    rows = payload["rows"]
    lines = ["# LLM Bench Comparison Report", ""]
    if payload["warnings"]:
        lines.extend(["## Warnings", ""])
        lines.extend(f"- {warning}" for warning in payload["warnings"])
        lines.append("")
    lines.extend([
        "## Summary",
        "",
        _markdown_table(rows, ["run_id", "model", "target", "bfcl_overall_acc", "show_overall_accuracy", "total_token_input", "total_token_output", "error"]),
    ])
    category_fields = sorted({key for row in rows for key in row if key.endswith("_accuracy")})
    if category_fields:
        lines.extend(["", "## BFCL Category Accuracy", "", _markdown_table(rows, ["run_id", *category_fields])])
    return "\n".join(lines).rstrip() + "\n"


def write_comparison_report(run_ids: list[str], report_root: Path | None = None) -> dict[str, str]:
    payload = build_comparison_report(run_ids)
    root = report_root or get_report_root()
    summary_json = root / "summary.json"
    summary_csv = root / "summary.csv"
    report_md = root / "report.md"
    _write_json(summary_json, payload)
    _write_csv(summary_csv, payload["rows"])
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text(_build_markdown(payload), encoding="utf-8")
    return {"summary_json": str(summary_json), "summary_csv": str(summary_csv), "report_md": str(report_md)}


def parse_args() -> str:
    parser = ArgumentParser(description="Post-process out/<runid>/result.json into display-friendly files.")
    parser.add_argument("runid")
    args = parser.parse_args()
    return args.runid


def main() -> None:
    run_id = parse_args()
    written = process_run(run_id)
    sys.stdout.write(json.dumps(written, ensure_ascii=False, indent=2) + "\n")


def report_main() -> None:
    parser = ArgumentParser(description="Build JSON/CSV/Markdown comparison reports for one or more run IDs.")
    parser.add_argument("runids", nargs="+")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    written = write_comparison_report(args.runids, args.output_dir)
    sys.stdout.write(json.dumps(written, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
