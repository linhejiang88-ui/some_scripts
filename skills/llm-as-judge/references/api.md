# judge API、参数与排查

## 端点与鉴权

- OpenAI 兼容协议，默认 `https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1` + `qwen3.8-flash`。
- key 解析顺序（`judge_lib.api_key()`）：`LLM_API_KEY` → `LLM_JUDGE_API_KEY` → repo 根
  `/mnt/workspace/work_dir/my_scripts/AGENTS.md` 里的 `api_key: "..."` → 当前目录 `AGENTS.md`。
  都拿不到就直接退出并提示，**skill 目录内不存明文密钥**（要换 key 改 AGENTS.md 或 export 环境变量）。
- 客户端 `AsyncOpenAI(max_retries=1)`，业务侧重试见下。

## 环境变量

| 变量 | 作用 | 默认 |
|---|---|---|
| `LLM_API_KEY` / `LLM_JUDGE_API_KEY` | 鉴权 | 回退解析 AGENTS.md |
| `LLM_JUDGE_BASE` / `LLM_EVAL_BASE` | 端点 | 上面那个 qianwen 地址 |
| `LLM_JUDGE_MODEL` / `LLM_EVAL_MODEL` | 裁判模型 | `qwen3.8-flash` |
| `JUDGE_OUT` | 产物根目录 | `<repo>/out/llm_judge` |

CLI 同名参数（`--model` `--out-dir` `--concurrency` `--temperature` `--max-tokens` `--timeout`）优先级最高。

## 请求参数（已固化在 judge_lib）

- `extra_body={"thinking": {"type": "disabled"}}`：**必须**。qwen3.8-flash 不关思考会把推理文本混进回复，
  JSON 解析失败率和 token 消耗都会涨。换别的裁判模型报 `extra_body` 不支持时，改 `judge_lib.EXTRA_BODY`。
- `temperature=0`（`--temperature` 可改）；`timeout=120s`（`--timeout`）。
- `max_tokens` 默认按 mode：pointwise 700 / pairwise 800 / reference 400。输出被截断会表现为
  `judge_error=PARSE_FAILED` 且 `judge_raw` 是没有收尾的 JSON → 调大 `--max-tokens`。
- 重试：单条最多 5 次，退避 2/4/6/8s；仍失败标记 `__ERROR__ ...` 写进 `judge_error`，
  **不写 checkpoint**，所以下次重跑同一命令只补失败行。

## 并发与实测吞吐

瓶颈在生成侧（回复越长越慢），不在网络：

| 场景 | 并发 | 实测 |
|---|---|---|
| `reference`，短输出（≈40 completion tok/条） | 16 | 60 条 / 13s ≈ **4.6 条/秒** |
| `pointwise`，长 rubric + 详细中文理由（≈170 tok/条） | 16 | 40 条 / 37s ≈ **1.1 条/秒** |
| 同上 | 32 | 40 条 / 25s ≈ **1.6 条/秒**（亚线性，再加收益不大） |
| 单次调用（短输出，服务已热） | — | 中位 ≈0.8s；冷启动首次可达 15-20s |

经验：1000 条按 4-15 分钟估；要更快就把 rubric 的 `language` 设成 `en`、`reason` 限定一句话、
或去掉 `few_shot`（每条示例都会重复进 prompt）。并发别超 32，429 会变多。

## 抖动与可比性

- `temperature=0` 仍有批处理抖动：同批两次运行结论约 97% 一致（口径沿用 llm-label-verify 实测）。
  ±2pt 内的均分差、个位数样本的胜负差，不要当结论。
- 可比的前提：同 `rubric_hash` + 同裁判模型 + 同温度 + 同 mode。`run_meta_<tag>.json` 里全都有，
  跨轮对比前先 diff 这几个字段。
- pairwise 的双位置均值和 flip 率是**降抖动的手段**，不是消除：flip 率高说明 rubric 不够可操作。

## token 记账

`summary_<tag>.md` 与 `run_meta_<tag>.json` 都记 `prompt_tokens + completion_tokens`（含缓存命中的历史统计），
逐行 token 在 `judge_tokens` 列。长 rubric 的 pointwise 每条约 550 prompt tok + 170 completion tok，
`few_shot` 每加一条按同样量级叠加。

## 排查

| 现象 | 处理 |
|---|---|
| `缺少 API key` | `export LLM_API_KEY=...`，或确认 repo 根 AGENTS.md 有 `api_key: "..."` |
| 401 / 403 / invalid api key | key 过期或端点换了：核对 `LLM_JUDGE_BASE` 与 key 是否同一套 |
| `model ... does not exist` | `--model` / `LLM_JUDGE_MODEL` 名字不对，或该端点没开这个模型 |
| 大面积 `judge_error=PARSE_FAILED` | 先看 `judge_raw`：夹推理文本 = `EXTRA_BODY` 没生效；JSON 半截 = `--max-tokens` 太小 |
| 429 / rate limit | 降 `--concurrency`（16→8），重跑同一命令会自动补失败行 |
| 超时 | 升 `--timeout`；确认不是 `--sample` 忘了加导致在跑全量 |
| 分数全挤在 4-5 | 加 `scale.anchors` 和 `fail_if`，把"什么算 3 分"写清楚 |
| pairwise 全是 tie | 看 flip 率：高 = 标准判不动（补 criteria）；低 = 两版真的差不多 |
| 重跑没调 API 但结果想更新 | 那是命中缓存：改 rubric（hash 变即失效）或删掉该 tag 的 `ckpt_<tag>.jsonl` |
| 列名猜错（把 `question` 当文本列等） | 显式 `--text-col/--text-col-b/--context-col/--reference-col`；pairwise 认 `x_a`/`x_b` 同词干对 |
| 从 `~/.codex/skills` 软链路径调用报错找不到 repo | `judge_lib` 用 `realpath` 定位，正常不会；确认软链指向 `/mnt/workspace/work_dir/my_scripts/skills/llm-as-judge` |
