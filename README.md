# LLM Bench Runner

本项目用于对 OpenAI-compatible 的 AI 路由 / 中转接口运行 benchmark。当前主路径是 **BFCL v4**，用于评测 function calling / tool use；`tau` 作为可选多轮 agent benchmark 保留，不默认运行。

## 目录与依赖

```text
bench-main/
├── bench_runner.py              # llm-bench / doctor / smoke 入口
├── result_postprocess.py        # 后处理与多 run 报告
├── pyproject.toml               # uv 项目配置，本地 path 依赖
├── scripts/bootstrap.sh         # 常用命令薄封装
├── docs/bench-operations.md     # 操作备忘
├── gorilla/berkeley-function-call-leaderboard/  # BFCL 本地依赖
├── tau2-bench/                  # tau2 本地依赖
├── artifacts/<runid>/           # benchmark 原始产物
└── out/<runid>/                 # 汇总与展示结果
```

`pyproject.toml` 使用本地 path source：

- `bfcl-eval = gorilla/berkeley-function-call-leaderboard`
- `tau2 = tau2-bench`

首次初始化：

```bash
git submodule update --init --recursive
uv sync
uv run llm-bench-doctor
```

如果当前目录没有 git 元数据，可运行 `scripts/bootstrap.sh sync`，它会对缺失的本地依赖使用 `git clone` fallback；也可以手动放置上述两个目录后再执行 `uv sync`。

## 推荐运行流程

先做最小接口验证：

```bash
uv run llm-bench-smoke --base-url <base_url> --api-key <api_key> --model <model>
```

再跑 BFCL：

```bash
uv run llm-bench --base-url <base_url> --api-key <api_key> --model <model> --target bfcl
```

也兼容旧 positional 写法：

```bash
uv run llm-bench <base_url> <api_key> <model> [runid] [target]
```

默认 target 已改为 `bfcl`。如果需要同时跑 BFCL 和 tau，显式传：

```bash
uv run llm-bench --base-url <base_url> --api-key <api_key> --model <model> --target all
```

## CLI 参数

`llm-bench` 支持：

- `--base-url`：OpenAI-compatible 接口地址，自动规范到 `/v1`。
- `--api-key`：接口 Key。
- `--model`：待测模型 / 路由名。
- `--target {bfcl,tau,all}`：默认 `bfcl`。
- `--runid`：续跑已有 run；要求 `artifacts/<runid>` 已存在。
- `--preset {quick,standard,full}`：BFCL 分类预设，默认 `standard`。
- `--categories a,b,c`：只跑指定 BFCL 分类，覆盖 `--preset`。
- `--threads N`：BFCL generation 并发，覆盖 `BENCH_BFCL_THREADS`。
- `--fail-on-error`：任一 benchmark 失败时以非 0 状态退出。
- `--dry-run`：只打印解析后的配置和预计输出路径，不请求模型。

旧 positional 解析规则：只传一个额外参数时，如果是 `all/bfcl/tau` 则按 target 解释，否则按 runid；传两个额外参数时按 `[runid] [target]`。

## BFCL 分类

预设：

- `quick`：`simple_python, parallel, irrelevance`
- `standard`：日常默认集合
- `full`：包含更多 BFCL 原生多轮、memory、web_search 分类，耗时和外部依赖更多

`standard` 当前包含：

```text
simple_python, simple_java, simple_javascript,
multiple, parallel, parallel_multiple, irrelevance,
live_simple, live_multiple, live_parallel, live_parallel_multiple,
live_irrelevance, live_relevance, multi_turn_base
```

## 输出

一次运行会写：

```text
artifacts/<runid>/...
out/<runid>/result.json
out/<runid>/result_show_bfcl.json   # BFCL 成功时生成
```

`result.json` 是完整汇总，包含输入、run id、target、各 benchmark 原始结果和错误信息。

`result_show_bfcl.json` 是人工展示版，包含：

- `summary.overall_accuracy`：按当前展示分类重新等权平均，不等同于 BFCL 官方 `Overall Acc`。
- `summary.total_token_input / total_token_output`：从 BFCL 原始 jsonl 逐条累加。
- `measured_categories`：每个分类的中文说明、准确率、token 输入 / 输出。

## 后处理与多 run 报告

重新生成单个 run 的展示文件：

```bash
uv run llm-bench-postprocess <runid>
```

生成多 run 对比报告：

```bash
uv run llm-bench-report <runid1> <runid2> ...
```

输出：

```text
out/reports/<timestamp>/summary.json
out/reports/<timestamp>/summary.csv
out/reports/<timestamp>/report.md
```

报告包含总览、BFCL 官方准确率、展示版准确率、token 消耗和各分类准确率。

## 辅助脚本

`scripts/bootstrap.sh` 是薄封装：

```bash
scripts/bootstrap.sh sync
scripts/bootstrap.sh doctor
scripts/bootstrap.sh smoke --base-url <url> --api-key <key> --model <model>
scripts/bootstrap.sh bench --base-url <url> --api-key <key> --model <model> --target bfcl
scripts/bootstrap.sh postprocess <runid>
scripts/bootstrap.sh report <runid1> <runid2>
```

自动化里推荐直接使用 `uv run ...`。
