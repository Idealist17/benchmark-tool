from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import result_postprocess


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _write_jsonl(path: Path, entries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(entry, ensure_ascii=False) for entry in entries) + "\n",
        encoding="utf-8",
    )


@pytest.fixture()
def bfcl_result_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    out_dir = tmp_path / "out"
    result_dir = tmp_path / "artifacts" / "run-token" / "bfcl" / "result"
    monkeypatch.setattr(result_postprocess, "OUT_DIR", out_dir)

    model = "fixture-model"
    _write_jsonl(
        result_dir / model / "non_live" / "BFCL_v4_simple_python_result.json",
        [
            {"input_token_count": 10, "output_token_count": 2},
            {"input_token_count": [1, [2, 3]], "output_token_count": [4, 5]},
        ],
    )
    _write_jsonl(
        result_dir / model / "live" / "BFCL_v4_live_simple_result.json",
        [
            {"input_token_count": [7.0], "output_token_count": None},
            {"input_token_count": "ignored", "output_token_count": [8]},
        ],
    )

    report = {
        "run_id": "run-token",
        "target": "bfcl",
        "output_path": str(out_dir / "run-token" / "result.json"),
        "benchmarks": {
            "bfcl_v4": {
                "model": model,
                "categories": ["simple_python", "live_simple"],
                "artifacts": {"result_dir": str(result_dir)},
                "overall": {"Overall Acc": "50.00%"},
                "non_live": {"Python Simple AST": "80%"},
                "live": {"Python Simple AST": 40},
                "multi_turn": {},
                "agentic": {},
            }
        },
        "summary": {"bfcl_overall_acc": "50.00%"},
    }
    _write_json(out_dir / "run-token" / "result.json", report)
    return report


def test_bfcl_show_report_aggregates_category_tokens(bfcl_result_fixture: dict[str, Any]) -> None:
    show = result_postprocess.build_bfcl_show_report(bfcl_result_fixture)

    assert show is not None
    assert show["summary"]["total_token_input"] == 23
    assert show["summary"]["total_token_output"] == 19
    assert show["summary"]["overall_accuracy"] == "60.00%"
    assert set(show["measured_categories"]) == {"simple_python", "live_simple"}
    assert show["measured_categories"]["simple_python"]["token_input"] == 16
    assert show["measured_categories"]["simple_python"]["token_output"] == 11
    assert show["measured_categories"]["live_simple"]["token_input"] == 7
    assert show["measured_categories"]["live_simple"]["token_output"] == 8


def test_process_run_writes_bfcl_show_output(bfcl_result_fixture: dict[str, Any]) -> None:
    run_id = bfcl_result_fixture["run_id"]

    written = result_postprocess.process_run(run_id)

    assert set(written) == {"result", "result_show_bfcl"}
    show_path = Path(written["result_show_bfcl"])
    assert show_path.name == "result_show_bfcl.json"
    assert json.loads(show_path.read_text(encoding="utf-8"))["run_id"] == run_id


def test_write_comparison_report_outputs_json_csv_markdown(
    bfcl_result_fixture: dict[str, Any], tmp_path: Path
) -> None:
    report_dir = tmp_path / "report"
    result_postprocess.process_run(bfcl_result_fixture["run_id"])

    written = result_postprocess.write_comparison_report([bfcl_result_fixture["run_id"]], report_dir)

    assert set(written) == {"summary_json", "summary_csv", "report_md"}
    assert Path(written["summary_json"]).exists()
    assert Path(written["summary_csv"]).read_text(encoding="utf-8").startswith("run_id,model,target")
    assert "LLM Bench Comparison Report" in Path(written["report_md"]).read_text(encoding="utf-8")
