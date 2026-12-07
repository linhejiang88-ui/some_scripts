---
name: llm-as-judge
description: 用远程 LLM（默认 qwen3.8-flash）当裁判批量评判文本：pointwise 逐条按 rubric 打分、pairwise A/B 对比（双位置交换量化位置偏置）、reference 对照 gold 判对错。输入 CSV/JSONL，逐条出分数+理由，产出 judged CSV、summary md、run_meta json，支持随机/分层抽样、并发、断点续跑，改 rubric 后旧判定自动失效。用于模型或 prompt 输出评测、标注质量抽检、A/B 选型、批量打分蒸馏前的体检；不用于给文本打业务标签或训分类模型（那用 llm-label-verify / bert-text-classifier / text-label-analysis）。
metadata:
  short-description: LLM 裁判批量评分（打分 / AB / 对错）
---

# LLM-as-judge

把"这批输出好不好 / A 和 B 哪个好 / 跟 gold 对不对"交给远程裁判模型逐条判，产出可复现的分数、理由和汇总。
判定标准（rubric）由你给，skill 只负责：拼 prompt → 并发调用 → 解析 JSON → 摊平成列 → 出汇总。

## 三种模式

| mode | 判什么 | 需要的列 | 主要输出列 |
|---|---|---|---|
| `pointwise` | 单条按 criteria 打分 | 文本列（+ 可选 context/reference） | `judge_score_<criterion>` `judge_overall` `judge_verdict` `judge_issues` `judge_reason` |
| `pairwise` | A/B 两版谁更好 | A 列 + B 列（+ 可选 context） | `judge_winner`(a/b/tie) `judge_flip` `judge_score_<criterion>_a/_b` |
| `reference` | 与 gold 是否一致 | 候选列 + gold 列 | `judge_correct` `judge_error_type` `judge_score` `judge_reason` |

## 上手

```bash
cd /mnt/workspace/work_dir/my_scripts/skills/llm-as-judge/scripts
PY=/root/miniconda3/envs/py312/bin/python

# 先只看 prompt，不花 token（列名自动猜，也可 --text-col/--context-col 指定）
$PY judge.py --input items.csv --rubric ../assets/rubric_answer_quality.json --print-prompt

# 打分：200 条抽检
$PY judge.py --input items.csv --rubric ../assets/rubric_answer_quality.json --sample 20 --tag v1

# A/B：prompt 或模型两版对比（列名 x_a/x_b 可自动配对）
$PY judge.py --input ab.csv --rubric ../assets/rubric_ab_answer.json --tag prompt_v3_vs_v2

# 对照 gold：标签/答案是否正确（每类抽 20 条）
$PY judge.py --input pred.csv --rubric ../assets/rubric_label_match.json \
    --text-col prediction --reference-col gold --group-col gold --sample-per-group 20 --tag label_check

# 即席判一条，结果直接打 stdout
$PY judge.py --mode pointwise --text "待评文本" --criteria "correctness: 事实是否准确 | clarity: 是否好读"
```

换裁判模型/端点：`LLM_JUDGE_MODEL` `LLM_JUDGE_BASE` 或 `--model`；产物目录：`--out-dir` 或 `JUDGE_OUT`。

## 四条不变量

- **rubric 是唯一裁判标准，且它的 hash 写进 checkpoint key**：改一个字，旧判定自动作废、重新调用，
  不需要手动清缓存（这点和 text-label-analysis 的手工改名留档不同）。反过来——**两轮结果可比的前提是
  rubric hash 相同**，`summary_*.md` 和 `run_meta_*.json` 头部都印着 hash，对比前先核对。
- **pairwise 默认双位置判定**（正序 + A/B 交换），结论翻转就记 `tie` 并在 summary 报 flip 率。
  flip 率 > 20% 说明标准判不动这批数据，先补 criteria 定义再谈谁赢；`--no-swap` 省一半调用但测不出偏置。
- **judge 分数是相对量，不是真值**：跨 rubric、跨裁判模型、跨温度都不可比；`temperature=0` 仍有批处理抖动
  （同批两次约 97% 一致），±2pt 内的差异不要当结论。裁判模型与被评模型同源时，结论要在报告里注明。
- **判定失败不进缓存**：`judge_error` 列非空即失败（API 错误或 `PARSE_FAILED`），重跑同一命令只补这些行；
  原始回复留在 `judge_raw`，排查解析问题先看它。

## 写 rubric

三种写法，任选（模板见 `assets/`，字段与 schema 详见 `references/rubrics.md`）：

- **结构化** `.json` / `.yaml`：`criteria`（name + definition + weight + 可选 `fail_if` 硬否决）、
  `scale`（min/max/anchors）、`verdict.pass_threshold`、`instructions`、`language`（`zh` 让理由用中文写）、
  `few_shot`（≤4 条，每条都进 prompt，会涨 token）。
- **散文** `.md` / `.txt`：整段原文进 system prompt 当评分标准（适合已有的人写评分细则），
  输出仍按 mode 的固定 JSON schema，分数落在 `judge_overall`。
- **内联** `--criteria "name: definition | name2: definition2"`：一次性判定，别用来做跨轮对比。

criteria 要写成可操作、互斥、带反例的判据（"出现 X 词但无 Y 要素不给 4 分以上"这种），
模糊标准（"质量好"）会让 flip 率和 issues 噪声一起涨。

## 产物

默认 `/mnt/workspace/work_dir/my_scripts/out/llm_judge/<tag>/`（`--tag` 默认取输入文件名）：

- `judged_<tag>.csv` — 原始列 + `judge_*` 列（逐条分数/理由/原始回复/token）
- `summary_<tag>.md` — 人看的结论：分数分布、pass 率或胜负、error_type、问题归因、最差样例
- `run_meta_<tag>.json` — 可复现凭据：完整 rubric + hash、模型、参数、列映射、抽样种子、调用统计、argv
- `ckpt_<tag>.jsonl` — 断点续跑（按 `行标识::rubric_hash` 认 key）

## 环境

- 一律 `/root/miniconda3/envs/py312/bin/python`（只需 pandas + numpy + openai，不碰 torch/vLLM）。
- 裁判走远程 OpenAI 兼容 API：默认 `qwen3.8-flash` @ `https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1`。
  key 取环境变量 `LLM_API_KEY`，否则解析 repo 根 `AGENTS.md` 的 `api_key: "..."` —— **skill 内不落明文密钥**。
- 必须带 `extra_body={"thinking": {"type": "disabled"}}`，否则回复会夹推理文本、JSON 解析失败率上升（`judge_lib` 已固化）。
- 实测吞吐（瓶颈在生成侧，理由写得越长越慢）：`reference` 短输出 ≈ 4-5 条/秒；`pointwise` 带详细中文理由
  ≈ 1.1 条/秒（并发 16）/ 1.6 条/秒（并发 32，亚线性）。冷启动首次调用可能 15-20s。1000 条按 4-15 分钟估。
  参数、token 记账与故障排查见 `references/api.md`。

## 参考

- `references/rubrics.md` — rubric 字段全表、三模式 JSON schema、偏差控制清单、常见抽检配方、什么时候别用 judge
- `references/api.md` — 端点/密钥解析顺序、环境变量、并发与吞吐口径、重试策略、故障排查表

## 安装 / 复用

skill 本体随 repo 走（本目录），Codex 侧软链一次即可被自动发现：

```bash
ln -sfn /mnt/workspace/work_dir/my_scripts/skills/llm-as-judge "${CODEX_HOME:-$HOME/.codex}/skills/llm-as-judge"
```

别的脚本要复用调用层：`sys.path.insert(0, "<skill>/scripts"); import judge_lib`，
直接用 `judge_lib.load_rubric / build_messages / run_llm`（并发 + 重试 + 断点都在 `run_llm` 里）。
