from __future__ import annotations

import pytest

import bench_runner


def test_cli_parse_args_defaults_to_bfcl() -> None:
    config = bench_runner.parse_args(["http://endpoint", "test-key", "test-model"])

    assert config.base_url == "http://endpoint"
    assert config.api_key == "test-key"
    assert config.model == "test-model"
    assert config.run_id is None
    assert config.target == "bfcl"


def test_cli_parse_args_accepts_explicit_bfcl_target() -> None:
    config = bench_runner.parse_args(["http://endpoint", "test-key", "test-model", "bfcl"])

    assert config.base_url == "http://endpoint"
    assert config.api_key == "test-key"
    assert config.model == "test-model"
    assert config.run_id is None
    assert config.target == "bfcl"


def test_cli_parse_args_accepts_flag_style_and_categories() -> None:
    config = bench_runner.parse_args([
        "--base-url", "http://endpoint",
        "--api-key", "test-key",
        "--model", "test-model",
        "--target", "bfcl",
        "--categories", "simple_python,parallel",
        "--threads", "2",
        "--fail-on-error",
    ])

    assert config.categories == ["simple_python", "parallel"]
    assert config.threads == 2
    assert config.fail_on_error is True


def test_cli_parse_args_rejects_unknown_category() -> None:
    with pytest.raises(SystemExit):
        bench_runner.parse_args([
            "--base-url", "http://endpoint",
            "--api-key", "test-key",
            "--model", "test-model",
            "--categories", "not_a_category",
        ])
