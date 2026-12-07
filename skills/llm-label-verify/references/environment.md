# 环境与服务

## 为什么不能直接用 `python -m vllm...`

本机（DSW，A10 单卡）三层坑，`scripts/start_vllm.sh` 已固化：

- 系统默认 Python 的 vllm 是 **ROCm 版**（`0.28.0+rocm723`），NVIDIA A10 上跑不起来。
- conda `py312` 里是 CUDA 版 vLLM 0.10.1，但它的 **transformers 5.x** 与 vLLM 0.10.1 的 API 冲突（启动即报不存在的符号）。
- ms-swift 往 vLLM 注册了插件，**导入即崩** → 必须 `VLLM_PLUGINS=""`。

解法：`venv-serve/` = `py312` 的 `--system-site-packages` venv，只额外装 `transformers>=4.55,<5`，
用它的 `bin/python` 起服务，从而复用 py312 的 CUDA vLLM。

重建（`venv-serve` 丢失时）：

```bash
cd /mnt/workspace/work_dir/my_scripts/skills/llm-label-verify
/root/miniconda3/envs/py312/bin/python -m venv venv-serve --system-site-packages
./venv-serve/bin/pip install "transformers>=4.55,<5"
```

## 服务生命周期

```bash
./scripts/start_vllm.sh              # 后台启动（幂等：已就绪会直接返回）
./scripts/start_vllm.sh --status     # 进程 + /health
./scripts/start_vllm.sh --stop       # 停止 vllm api_server
./scripts/start_vllm.sh --foreground # 前台看日志
tail -f ../../../out/llm_verify/logs/vllm_server.log
```

4B 权重加载 + 显存预分配约 60-90s。`--served-model-name` 取自 `MODEL_PATH` 的目录名，
`run_verify.py --model` 必须与它一致，否则报 model not found。

## 实测口径（Qwen3-4B-Instruct-2507 / 单卡 A10 / max-model-len 8192）

- 64 并发 ≈ **155 句/秒**；全量 125,368 句 **13.3 分钟，0 错误**。
- 显存占用 ~21GB（`--gpu-memory-utilization 0.90`），峰值 GPU util 95-100%。
- 约 2.2k token 的 system prompt 被 vLLM 前缀缓存复用（服务日志 prompt 吞吐 ~28k tok/s），
  所以瓶颈在生成侧；`--concurrency` 加到 96 收益很小，`max-tokens=24` 足够输出 1-2 个标签。
- `temperature=0` 仍有批处理抖动：同一 200 句两次运行标签 **97% 一致**（±2pt 内的小差异不要当结论）。

## 可调环境变量

| 变量 | 作用 | 默认 |
|---|---|---|
| `MODEL_PATH` `SERVED_NAME` `PORT` `PY` `MAX_MODEL_LEN` `GPU_MEM_UTIL` `LOG` | 服务侧 | 见 `start_vllm.sh` |
| `VLLM_BASE_URL` `VLLM_MODEL` | `run_verify.py` 指向的服务 | `http://127.0.0.1:8000/v1` |
| `LABEL_CSV` `LABEL_COL` `ROW_ID_COL` `VERIFY_OUT` `PROMPT_MODULE` | 输入/产物/prompt | repo `out/sentences_labeled.csv`、`labels`、`out/llm_verify`、`prompts` |
| `LLM_API_KEY` `LLM_EVAL_BASE` `LLM_EVAL_MODEL` | 远程 judge | key 缺失时回退解析 repo 根 `AGENTS.md` |

## 远程 judge

- OpenAI 兼容 API，默认 `qwen3.8-flash`，`temperature=0` + `extra_body={"thinking":{"type":"disabled"}}`。
- **不在 skill 里存明文密钥**：优先 `LLM_API_KEY`，否则从 repo 根 `AGENTS.md` 的 `api_key: "..."` 解析。
- 并发 10、max_tokens 900（输出 JSON），200 句约 1-2 分钟；断点 `eval_checkpoint_<tag>.jsonl`，
  只跳过判定成功（`ok`）的行，失败行自动重试。

## 故障排查

| 现象 | 处理 |
|---|---|
| 连接被拒 / health 不通 | 服务还在加载，`start_vllm.sh --status`；换 `VLLM_BASE_URL` 前先确认端口 |
| `The model ... does not exist` | `--model` 与 `SERVED_NAME` 不一致 |
| 启动即崩、栈里有 swift/plugin | `VLLM_PLUGINS=""` 没生效（被 shell 覆盖） |
| transformers/vLLM 符号错误 | 用了 conda/系统 python 起服务，改用 `venv-serve/bin/python` |
| CUDA OOM | 降 `GPU_MEM_UTIL` 或 `MAX_MODEL_LEN` |
| 标签大量落到 `other`、输出像被截断 | `enable_thinking=False` 未生效或 `--max-tokens` 太小；确认 `parse_labels` 白名单来自当前 `prompts.py` |
| 想重跑新版本却跳过了句子 | 那是**同 tag 续跑**语义；换 tag，或删除该 tag 的 `checkpoint_<tag>.jsonl` |
