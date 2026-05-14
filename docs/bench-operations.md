# Bench 操作备忘

## 初始化

```bash
git submodule update --init --recursive
uv sync
uv run llm-bench-doctor
```

本项目使用两个本地路径依赖：

- `gorilla/berkeley-function-call-leaderboard`
- `tau2-bench`

如果当前目录没有 git 元数据，可运行 `scripts/bootstrap.sh sync` 让脚本 clone 缺失依赖；也可以手动把这两个目录放到对应路径，再执行 `uv sync`。

## 常用命令

```bash
# 环境检查
uv run llm-bench-doctor

# 最小接口验证：普通 chat + tool calling
uv run llm-bench-smoke --base-url <url> --api-key <key> --model <model>

# 推荐主路径：只跑 BFCL
uv run llm-bench --base-url <url> --api-key <key> --model <model> --target bfcl

# 快速小集合
uv run llm-bench --base-url <url> --api-key <key> --model <model> --preset quick

# 只跑指定 BFCL 分类
uv run llm-bench --base-url <url> --api-key <key> --model <model> --categories simple_python,parallel

# 对已有 run 重新生成展示文件
uv run llm-bench-postprocess <runid>

# 多 run 对比报告
uv run llm-bench-report <runid1> <runid2>
```

`scripts/bootstrap.sh` 只是上述命令的薄封装，适合手工操作；自动化里建议直接调用 `uv run ...`。
