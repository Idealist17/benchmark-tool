from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import traceback
from argparse import ArgumentParser, Namespace
from copy import deepcopy
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from result_postprocess import process_run


ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
OUT_DIR = ROOT / "out"
TAU_DATA_DIR = ROOT / "tau2-bench" / "data"
BFCL_QUICK_TEST_CATEGORIES = [
    "simple_python",
    "parallel",
    "irrelevance",
]
BFCL_STANDARD_TEST_CATEGORIES = [
    "simple_python",  # 单轮单工具调用，Python 风格 schema；测最基础的函数名和参数抽取
    "simple_java",  # 单轮单工具调用，Java 风格 schema；测跨语言工具定义下的基础调用能力
    "simple_javascript",  # 单轮单工具调用，JavaScript 风格 schema；测跨语言工具定义下的基础调用能力
    "multiple",  # 单轮顺序多工具调用；测是否能把一个请求拆成多个串行函数调用
    "parallel",  # 单轮并行多工具调用；测是否能一次返回多个彼此独立的函数调用
    "parallel_multiple",  # 单轮里同时有并行和顺序调用；测复杂一点的工具编排能力
    "irrelevance",  # 提供无关工具文档；测是否能判断“不该调用工具”
    "live_simple",  # 社区真实分布数据下的单轮单工具调用；测真实场景基础调用能力
    "live_multiple",  # 社区真实分布数据下的单轮顺序多调用；测真实场景的多工具拆解能力
    "live_parallel",  # 社区真实分布数据下的并行调用能力
    "live_parallel_multiple",  # 社区真实分布数据下的并行+顺序混合调用能力
    "live_irrelevance",  # 社区真实分布数据下的无关工具文档；测真实场景里会不会误调工具
    "live_relevance",  # 社区真实分布数据下的相关工具文档；测能否选中并正确调用相关工具
    "multi_turn_base",  # 标准多轮工具调用；测跨轮状态延续、结果承接和多步执行能力
]
BFCL_FULL_TEST_CATEGORIES = BFCL_STANDARD_TEST_CATEGORIES + [
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
    "memory_kv",
    "memory_vector",
    "memory_rec_sum",
    "web_search_base",
    "web_search_no_snippet",
]
BFCL_PRESETS = {
    "quick": BFCL_QUICK_TEST_CATEGORIES,
    "standard": BFCL_STANDARD_TEST_CATEGORIES,
    "full": BFCL_FULL_TEST_CATEGORIES,
}
BFCL_SCORING_TEST_CATEGORIES = BFCL_STANDARD_TEST_CATEGORIES
DEFAULT_BFCL_THREADS = 8
DEFAULT_TAU_CONCURRENCY = 4
VALID_BENCHMARK_TARGETS = {"all", "bfcl", "tau"}
VALID_BFCL_CATEGORIES = set(BFCL_FULL_TEST_CATEGORIES)


@dataclass(frozen=True)
class BenchConfig:
    base_url: str
    api_key: str
    model: str
    run_id: str | None = None
    target: str = "bfcl"
    preset: str = "standard"
    categories: list[str] | None = None
    threads: int | None = None
    fail_on_error: bool = False
    dry_run: bool = False


def _normalize_openai_base_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    if trimmed.endswith("/v1"):
        return trimmed
    return f"{trimmed}/v1"


def _make_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _get_env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(1, value)


def _get_run_root(run_id: str) -> Path:
    return ARTIFACTS_DIR / run_id


def _get_bfcl_run_root(run_id: str) -> Path:
    return _get_run_root(run_id) / "bfcl"


def _get_tau_run_root(run_id: str) -> Path:
    return _get_run_root(run_id) / "tau"


def _get_output_path(run_id: str) -> Path:
    return OUT_DIR / run_id / "result.json"


def _require_existing_run_id(run_id: str) -> Path:
    run_root = _get_run_root(run_id)
    if not run_root.exists():
        raise FileNotFoundError(f"Run ID '{run_id}' does not exist: {run_root}")
    return run_root


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if hasattr(value, "model_dump"):
        return _json_safe(value.model_dump())
    return str(value)


def _patch_bfcl_web_search() -> None:
    from duckduckgo_search import DDGS
    from bfcl_eval.eval_checker.multi_turn_eval.func_source_code.web_search import (
        WebSearchAPI,
    )

    def search_engine_query(self, keywords: str, max_results: int = 10, region: str = "wt-wt") -> list[dict]:
        region_map = {
            "wt-wt": "wt-wt",
            "us-en": "us-en",
            "uk-en": "uk-en",
            "cn-zh": "cn-zh",
            "jp-jp": "jp-jp",
        }
        results: list[dict] = []
        with DDGS() as ddgs:
            for item in ddgs.text(
                keywords,
                region=region_map.get(region, "wt-wt"),
                max_results=max_results,
            ):
                row = {
                    "title": item.get("title") or "",
                    "href": item.get("href") or item.get("url") or "",
                }
                if self.show_snippet:
                    row["body"] = item.get("body") or item.get("snippet") or ""
                results.append(row)
        if not results:
            return {"error": "Failed to retrieve the search results from DuckDuckGo."}
        return results

    WebSearchAPI.search_engine_query = search_engine_query


def _register_bfcl_model(model: str) -> None:
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
    from bfcl_eval.model_handler.api_inference.openai_completion import (
        OpenAICompletionsHandler,
    )

    MODEL_CONFIG_MAPPING[model] = ModelConfig(
        model_name=model,
        display_name=model,
        url="",
        org="custom",
        license="unknown",
        model_handler=OpenAICompletionsHandler,
        input_price=None,
        output_price=None,
        is_fc_model=True,
        underscore_to_dot=False,
    )


def _read_bfcl_csv_row(csv_path: Path, key_column: str, key_value: str) -> dict[str, Any]:
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get(key_column) == key_value:
                cleaned: dict[str, Any] = {}
                for key, value in row.items():
                    if value is None or value == "":
                        cleaned[key] = value
                        continue
                    try:
                        numeric = float(value)
                    except ValueError:
                        cleaned[key] = value
                        continue
                    cleaned[key] = int(numeric) if numeric.is_integer() else numeric
                return cleaned
    raise ValueError(f"Could not find row with {key_column}={key_value} in {csv_path}")


def _resolve_bfcl_categories(preset: str = "standard", categories: list[str] | None = None) -> list[str]:
    if categories:
        unknown = sorted(set(categories) - VALID_BFCL_CATEGORIES)
        if unknown:
            raise ValueError(f"Unknown BFCL categories: {unknown}")
        return list(dict.fromkeys(categories))
    if preset not in BFCL_PRESETS:
        raise ValueError(f"Unknown BFCL preset '{preset}'. Expected one of {sorted(BFCL_PRESETS)}")
    return list(BFCL_PRESETS[preset])


def run_bfcl(
    base_url: str,
    api_key: str,
    model: str,
    run_id: str,
    resume: bool = False,
    categories: list[str] | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    bfcl_run_root = _get_bfcl_run_root(run_id)
    bfcl_run_root.mkdir(parents=True, exist_ok=True)
    os.environ["BFCL_PROJECT_ROOT"] = str(bfcl_run_root)
    os.environ["OPENAI_BASE_URL"] = _normalize_openai_base_url(base_url)
    os.environ["OPENAI_API_KEY"] = api_key
    bfcl_threads = threads or _get_env_int("BENCH_BFCL_THREADS", DEFAULT_BFCL_THREADS)
    test_categories = categories or list(BFCL_SCORING_TEST_CATEGORIES)

    from bfcl_eval._llm_response_generation import main as generation_main
    from bfcl_eval.eval_checker.eval_runner import main as evaluation_main

    _patch_bfcl_web_search()
    _register_bfcl_model(model)

    generation_args = SimpleNamespace(
        model=[model],
        test_category=test_categories,
        temperature=0.001,
        include_input_log=False,
        exclude_state_log=False,
        num_gpus=1,
        num_threads=bfcl_threads,
        gpu_memory_utilization=0.9,
        backend="sglang",
        skip_server_setup=False,
        local_model_path=None,
        result_dir=None,
        allow_overwrite=False,
        run_ids=False,
        enable_lora=False,
        max_lora_rank=None,
        lora_modules=None,
    )
    generation_main(generation_args)
    evaluation_main([model], test_categories, None, None, False)

    score_dir = bfcl_run_root / "score"
    overall = _read_bfcl_csv_row(score_dir / "data_overall.csv", "Model", model)
    non_live = _read_bfcl_csv_row(score_dir / "data_non_live.csv", "Model", model)
    live = _read_bfcl_csv_row(score_dir / "data_live.csv", "Model", model)
    multi_turn = _read_bfcl_csv_row(score_dir / "data_multi_turn.csv", "Model", model)
    agentic = _read_bfcl_csv_row(score_dir / "data_agentic.csv", "Model", model)

    format_sensitivity_path = score_dir / "data_format_sensitivity.csv"
    format_sensitivity = None
    if format_sensitivity_path.exists():
        try:
            format_sensitivity = _read_bfcl_csv_row(format_sensitivity_path, "Model", model)
        except ValueError:
            format_sensitivity = None

    return {
        "benchmark": "BFCL_v4",
        "model": model,
        "mode": "function_calling",
        "run_id": run_id,
        "categories": test_categories,
        "concurrency": {"generation_threads": bfcl_threads},
        "artifacts": {
            "run_root": str(_get_run_root(run_id)),
            "project_root": str(bfcl_run_root),
            "score_dir": str(score_dir),
            "result_dir": str(bfcl_run_root / "result"),
        },
        "overall": overall,
        "non_live": non_live,
        "live": live,
        "multi_turn": multi_turn,
        "agentic": agentic,
        "format_sensitivity": format_sensitivity,
    }


def _tau_model_name(model: str) -> str:
    if "/" in model:
        return model
    return f"openai/{model}"


def _tau_llm_args(base_url: str, api_key: str) -> dict[str, Any]:
    return {
        "temperature": 0.0,
        "api_base": _normalize_openai_base_url(base_url),
        "api_key": api_key,
        "drop_params": True,
    }


def run_tau(base_url: str, api_key: str, model: str, run_id: str, resume: bool = False) -> dict[str, Any]:
    os.environ["TAU2_DATA_DIR"] = str(TAU_DATA_DIR)
    tau_concurrency = _get_env_int("BENCH_TAU_CONCURRENCY", DEFAULT_TAU_CONCURRENCY)

    from tau2.data_model.simulation import Results, TextRunConfig
    from tau2.metrics.agent_metrics import compute_metrics
    from tau2.run import run_domain

    tau_run_root = _get_tau_run_root(run_id)
    tau_run_root.mkdir(parents=True, exist_ok=True)

    model_name = _tau_model_name(model)
    llm_args = _tau_llm_args(base_url, api_key)
    domains = ["airline", "retail", "telecom", "mock", "banking_knowledge"]

    per_domain: dict[str, Any] = {}
    combined_results: Results | None = None

    for domain in domains:
        save_to = f"{domain}_{model.replace('/', '__')}"
        config_kwargs: dict[str, Any] = {
            "domain": domain,
            "agent": "llm_agent",
            "user": "user_simulator",
            "llm_agent": model_name,
            "llm_args_agent": deepcopy(llm_args),
            "llm_user": model_name,
            "llm_args_user": deepcopy(llm_args),
            "num_trials": 1,
            "max_steps": 200,
            "max_errors": 10,
            "max_concurrency": tau_concurrency,
            "seed": 300,
            "log_level": "ERROR",
            "save_to": str(tau_run_root / save_to),
            "auto_resume": bool(resume),
            "auto_review": False,
            "verbose_logs": False,
        }
        if domain == "banking_knowledge":
            config_kwargs["retrieval_config"] = "bm25"

        results = run_domain(TextRunConfig(**config_kwargs))
        metrics = compute_metrics(results)
        per_domain[domain] = {
            "metrics": _json_safe(metrics),
            "artifacts": {
                "save_to": save_to,
                "results_path": str(tau_run_root / save_to / "results.json"),
            },
        }
        if combined_results is None:
            combined_results = results
        else:
            combined_results.simulations.extend(results.simulations)
            combined_results.tasks.extend(results.tasks)

    assert combined_results is not None
    overall_metrics = compute_metrics(combined_results)
    return {
        "benchmark": "tau",
        "model": model_name,
        "run_id": run_id,
        "concurrency": {"max_concurrency": tau_concurrency},
        "artifacts": {"run_root": str(_get_run_root(run_id)), "tau_root": str(tau_run_root)},
        "domains": per_domain,
        "overall": _json_safe(overall_metrics),
    }


def run_all(
    base_url: str,
    api_key: str,
    model: str,
    run_id: str | None = None,
    target: str = "bfcl",
    preset: str = "standard",
    categories: list[str] | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if target not in VALID_BENCHMARK_TARGETS:
        raise ValueError(f"Invalid benchmark target '{target}'. Expected one of: {sorted(VALID_BENCHMARK_TARGETS)}")
    bfcl_categories = _resolve_bfcl_categories(preset, categories)
    resume = run_id is not None
    if resume:
        _require_existing_run_id(run_id)
    else:
        run_id = _make_run_id()
        _get_run_root(run_id).mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {
        "input": {
            "base_url": base_url,
            "model": model,
            "preset": preset,
            "categories": bfcl_categories if target in {"all", "bfcl"} else None,
        },
        "run_id": run_id,
        "resume": resume,
        "target": target,
        "output_path": str(_get_output_path(run_id)),
        "benchmarks": {},
    }

    if target in {"all", "bfcl"}:
        try:
            result["benchmarks"]["bfcl_v4"] = run_bfcl(
                base_url, api_key, model, run_id, resume=resume, categories=bfcl_categories, threads=threads
            )
        except Exception as exc:
            result["benchmarks"]["bfcl_v4"] = {"error": str(exc), "traceback": traceback.format_exc()}

    if target in {"all", "tau"}:
        try:
            result["benchmarks"]["tau"] = run_tau(base_url, api_key, model, run_id, resume=resume)
        except Exception as exc:
            result["benchmarks"]["tau"] = {"error": str(exc), "traceback": traceback.format_exc()}

    summary = {}
    bfcl = result["benchmarks"].get("bfcl_v4", {})
    tau = result["benchmarks"].get("tau", {})

    if "overall" in bfcl:
        summary["bfcl_overall_acc"] = bfcl["overall"].get("Overall Acc")
    if "overall" in tau:
        summary["tau_avg_reward"] = tau["overall"].get("avg_reward")
        summary["tau_pass_hat_1"] = tau["overall"].get("pass_hat_ks", {}).get("1")

    result["summary"] = summary
    return result


def _split_categories(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    return [item.strip() for item in raw.split(",") if item.strip()]


def _build_run_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Run BFCL v4 and tau benchmarks against an OpenAI-compatible endpoint.")
    parser.add_argument("--base-url")
    parser.add_argument("--api-key")
    parser.add_argument("--model")
    parser.add_argument("--runid", dest="run_id")
    parser.add_argument("--target", choices=sorted(VALID_BENCHMARK_TARGETS), default=None)
    parser.add_argument("--preset", choices=sorted(BFCL_PRESETS), default="standard")
    parser.add_argument("--categories", help="Comma-separated BFCL categories. Overrides --preset for BFCL runs.")
    parser.add_argument("--threads", type=int, help="BFCL generation threads. Overrides BENCH_BFCL_THREADS.")
    parser.add_argument("--fail-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("positional", nargs="*", help="Legacy form: <base_url> <api_key> <model> [runid] [target]")
    return parser


def parse_args(argv: list[str] | None = None) -> BenchConfig:
    parser = _build_run_parser()
    args = parser.parse_args(argv)

    positional = list(args.positional)
    using_flags = any([args.base_url, args.api_key, args.model, args.run_id, args.target])
    if using_flags and positional:
        parser.error("Do not mix flag-based arguments with legacy positional arguments.")

    base_url = args.base_url
    api_key = args.api_key
    model = args.model
    run_id = args.run_id
    target = args.target or "bfcl"

    if positional:
        if len(positional) < 3 or len(positional) > 5:
            parser.error("Legacy form expects: <base_url> <api_key> <model> [runid] [target]")
        base_url, api_key, model = positional[:3]
        extras = positional[3:]
        if len(extras) == 1:
            if extras[0] in VALID_BENCHMARK_TARGETS:
                target = extras[0]
            else:
                run_id = extras[0]
        elif len(extras) == 2:
            run_id, target = extras

    missing = [name for name, value in [("base_url", base_url), ("api_key", api_key), ("model", model)] if not value]
    if missing:
        parser.error(f"Missing required arguments: {', '.join(missing)}")
    if target not in VALID_BENCHMARK_TARGETS:
        parser.error(f"Invalid target '{target}'. Expected one of: {sorted(VALID_BENCHMARK_TARGETS)}")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be >= 1")

    categories = _split_categories(args.categories)
    if categories:
        unknown = sorted(set(categories) - VALID_BFCL_CATEGORIES)
        if unknown:
            parser.error(f"Unknown BFCL categories: {unknown}")

    return BenchConfig(
        base_url=str(base_url),
        api_key=str(api_key),
        model=str(model),
        run_id=run_id,
        target=target,
        preset=args.preset,
        categories=categories,
        threads=args.threads,
        fail_on_error=args.fail_on_error,
        dry_run=args.dry_run,
    )


def _has_benchmark_errors(report: dict[str, Any]) -> bool:
    return any(isinstance(value, dict) and "error" in value for value in report.get("benchmarks", {}).values())


def _write_report(report: dict[str, Any]) -> Path:
    output_path = _get_output_path(report["run_id"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(_json_safe(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    process_run(report["run_id"])
    return output_path


def _dry_run_payload(config: BenchConfig) -> dict[str, Any]:
    run_id = config.run_id or "<generated timestamp>"
    categories = _resolve_bfcl_categories(config.preset, config.categories)
    return {
        "mode": "dry_run",
        "input": {
            "base_url": config.base_url,
            "normalized_base_url": _normalize_openai_base_url(config.base_url),
            "model": config.model,
            "target": config.target,
            "run_id": run_id,
            "preset": config.preset,
            "categories": categories if config.target in {"all", "bfcl"} else None,
            "threads": config.threads or _get_env_int("BENCH_BFCL_THREADS", DEFAULT_BFCL_THREADS),
        },
        "would_write": {
            "artifacts": str(_get_run_root(run_id)) if config.run_id else str(ARTIFACTS_DIR / run_id),
            "result": str(_get_output_path(run_id)) if config.run_id else str(OUT_DIR / run_id / "result.json"),
        },
    }


def main() -> None:
    config = parse_args()
    if config.dry_run:
        sys.stdout.write(json.dumps(_dry_run_payload(config), ensure_ascii=False, indent=2) + "\n")
        return

    report = run_all(
        config.base_url,
        config.api_key,
        config.model,
        run_id=config.run_id,
        target=config.target,
        preset=config.preset,
        categories=config.categories,
        threads=config.threads,
    )
    output_path = _write_report(report)
    sys.stdout.write(str(output_path) + "\n")
    if config.fail_on_error and _has_benchmark_errors(report):
        raise SystemExit(1)


def _http_json_post(url: str, api_key: str, payload: dict[str, Any], timeout: int = 60) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    request = Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8")
        return response.status, json.loads(body)


def _validate_chat_response(payload: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("response.choices is missing or empty")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        raise ValueError("response.choices[0].message is missing")
    if "usage" not in payload:
        warnings.append("response.usage is missing; token accounting may be incomplete")
    return warnings


def _validate_tool_response(payload: dict[str, Any]) -> list[str]:
    warnings = _validate_chat_response(payload)
    message = payload["choices"][0]["message"]
    tool_calls = message.get("tool_calls")
    function_call = message.get("function_call")
    if not tool_calls and not function_call:
        raise ValueError("tool/function calling response did not include tool_calls or function_call")
    return warnings


def run_smoke(base_url: str, api_key: str, model: str) -> dict[str, Any]:
    endpoint = f"{_normalize_openai_base_url(base_url)}/chat/completions"
    checks: list[dict[str, Any]] = []
    warnings: list[str] = []

    chat_payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: pong"}],
        "temperature": 0,
        "max_tokens": 16,
    }
    status, response = _http_json_post(endpoint, api_key, chat_payload)
    warnings.extend(_validate_chat_response(response))
    checks.append({"name": "chat_completion", "status": "ok", "http_status": status})

    tool_payload = {
        "model": model,
        "messages": [{"role": "user", "content": "What is the weather in Shanghai? Use the provided tool."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        "temperature": 0,
        "max_tokens": 128,
    }
    status, response = _http_json_post(endpoint, api_key, tool_payload)
    warnings.extend(_validate_tool_response(response))
    checks.append({"name": "tool_calling", "status": "ok", "http_status": status})

    return {"ok": True, "endpoint": endpoint, "model": model, "checks": checks, "warnings": warnings}


def smoke_main() -> None:
    parser = ArgumentParser(description="Run a minimal OpenAI-compatible chat/tool-calling smoke test.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    try:
        result = run_smoke(args.base_url, args.api_key, args.model)
    except (HTTPError, URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2) + "\n")
        raise SystemExit(1)
    sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


def _doctor_check_path(path: Path) -> dict[str, Any]:
    return {"path": str(path), "exists": path.exists(), "is_dir": path.is_dir()}


def _doctor_check_import(module_name: str) -> dict[str, Any]:
    spec = importlib.util.find_spec(module_name)
    return {"module": module_name, "ok": spec is not None, "origin": getattr(spec, "origin", None) if spec else None}


def run_doctor() -> dict[str, Any]:
    checks = {
        "python": {"version": sys.version.split()[0], "executable": sys.executable},
        "paths": {
            "bfcl_submodule": _doctor_check_path(ROOT / "gorilla" / "berkeley-function-call-leaderboard"),
            "tau2_submodule": _doctor_check_path(ROOT / "tau2-bench"),
        },
        "imports": {
            "bfcl_eval": _doctor_check_import("bfcl_eval"),
            "tau2": _doctor_check_import("tau2"),
            "duckduckgo_search": _doctor_check_import("duckduckgo_search"),
        },
    }
    ok = all(item["exists"] and item["is_dir"] for item in checks["paths"].values()) and all(
        item["ok"] for item in checks["imports"].values()
    )
    return {"ok": ok, "checks": checks, "hint": None if ok else "Run: git submodule update --init --recursive && uv sync, or use scripts/bootstrap.sh sync to clone missing local dependencies"}


def doctor_main() -> None:
    result = run_doctor()
    sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
