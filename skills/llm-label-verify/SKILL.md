---
name: llm-label-verify
description: 用本地 vLLM 模型复核规则/正则打的文本分类标签，再用远程 LLM-as-judge 严格抽检、迭代分类 prompt、产出对比报告。用于 MaritimEmails 询盘标签校验及同类"规则标签 vs 模型标签"的 prompt 迭代闭环；不用于模型训练或蒸馏。
metadata:
  short-description: vLLM 标签校验 + prompt 迭代闭环
---

# LLM 标签校验 & prompt 迭代

手上有一份规则（正则）打标签的句子 CSV，需要：判断规则标签可信度 → 用本地小模型出第二套标签 →
按 judge 反馈迭代 prompt 并留档对比。标签体系是 MaritimEmails 的 18 类海运干散货询盘标签
（规则来源 `../../process_MaritimEmails.ipynb`），换数据集时用 `--input/--labels-col/--prompt-module` 覆盖。

## 只审规则标签（最快，只用远程 API）

只想回答"规则标签到底有多少是对的"（不需要第二套模型标签、不用起 vLLM）：

```bash
cd /mnt/workspace/work_dir/my_scripts/skills/llm-label-verify/scripts
PY=/root/miniconda3/envs/py312/bin/python
$PY audit_labels.py --tag rule_v3                     # 默认 out/sentences_labeled.csv，按主标签每类抽 20 条
$PY audit_labels.py --input other.csv --labels-col rule_labels --tag foo
$PY audit_labels.py --n 200 --tag rule_rand           # 随机抽样（总体口径，无分层）
```

产出 `audit_<tag>.csv`（逐条 gold / 错标 / 漏标）+ `audit_summary_<tag>.md`
（严格通过率、逐类精确率与召回、主标签混淆 top15、错标理由样例）。
句子去重后按出现次数加权，分层结果再按全量主标签分布做 post-stratification，
所以报告里的「加权列」才是 125,368 行层面的估计；单类 ±20 条只能看相对高低。

## 完整闭环（一轮 = 一个 prompt tag，含本地模型出第二套标签 + prompt 迭代对比）

```bash
cd /mnt/workspace/work_dir/my_scripts/skills/llm-label-verify/scripts
./start_vllm.sh --status                              # 未就绪则 ./start_vllm.sh（4B/A10 约 60-90s）
./run_verify.py --full --tag v3                        # 断点续跑 → checkpoint_v3.jsonl / verified_v3.csv
./eval_verify.py --n 200 --tag v3                      # 远程 judge → eval_v3_200.csv / eval_summary_v3.md
./compare_runs.py                                      # 默认比较最新两轮 checkpoint（总体/逐标签/迁移）
./make_report.py                                       # 取最新一轮 + 上一轮对比 → report_v3.html
```

## 四条不变量

- **prompt 只有一个来源** `scripts/prompts.py`（`LABEL_DEFS` + `SYSTEM_PROMPT` + `PROMPT_VERSION`）。
  `run_verify.py`（分类）与 `eval_verify.py`（judge）都 import 它，改一处两边同步；迭代时**必须**递增 `PROMPT_VERSION`。
- **产物一律带 tag**：`verified_<tag>.csv`、`eval_<tag>_n.csv`、`report_<tag>.html`。换 prompt 版本靠换 tag 留档，
  不要去删上一轮 checkpoint —— 同 tag 重跑才是续跑语义（`llm_labels=ERROR` 的行不算已完成会自动重试；
  服务不可达时 `run_verify.py` 先自检退出，不会写一堆 ERROR）。
- **judge 指标只在同一 judge 定义版本内可比**。定义一改规则侧数字也会跟着变（v1→v3 规则标签没变，
  严格通过率仍 50.5%→48.0%，这就是证据）；跨轮只能看趋势，严格对比要按 `references/prompt-iteration.md` 的 A/B 协议。
- **一致率 ≠ 准确率**：模型与正则的分歧可能正是正则的误判。收紧定义后与规则一致度下降是预期结果，
  判断好坏以 judge 给的 gold 为准。

## 环境与口径

- 必须走 `venv-serve/bin/python` + `VLLM_PLUGINS=""`：系统 python 的 vllm 是 ROCm 版（A10 不可用），
  conda py312 的 transformers 5.x 与 vLLM 0.10.1 冲突。重建/排查见 `references/environment.md`。
- 实测（Qwen3-4B-Instruct-2507 / 单卡 A10 / 64 并发）：≈155 句/秒，125,368 句全量 13.3 分钟、0 错误。
  `temperature=0` 仍有批处理抖动：同一 200 句两次运行标签 97% 一致。
- 输入 CSV 需要 `sentence` 列和标签列（默认 `labels`，缺省回退 `rule_labels`；值形如 `rate_quote|cargo_spec`，第一个为主标签）。
- judge 走远程 OpenAI 兼容 API（默认 `qwen3.8-flash`）：key 取环境变量 `LLM_API_KEY`，否则解析 repo 根 `AGENTS.md`，
  skill 内不落明文密钥。

## 产物位置

默认 `../../../out/llm_verify/`（可用 `VERIFY_OUT` 覆盖）：`checkpoint_<tag>.jsonl`、`verified_<tag>.csv`、
`audit_<tag>.csv`、`audit_summary_<tag>.md`、`audit_ckpt_<tag>.jsonl`、`audit_meta_<tag>.json`、
`eval_<tag>_<n>.csv`、`eval_summary_<tag>.md`、`report_<tag>.html`、`logs/vllm_server.log`（run/eval 日志自行重定向）。

## 参考

- `references/prompt-iteration.md` — A/B 协议、归档命名、judge 可比性、当前版本已知短板与下一步
- `references/environment.md` — venv-serve 重建、服务生命周期、显存/并发、故障排查
- `references/history.md` — v1→v2→v3 完整迭代记录与数字（原始工作日志）
- `notebooks/llm_verify_labels.ipynb` — 交互式版本（prompt 实验、人工裁决混淆样本），import 同一 `prompts.py`

## 安装 / 复用

skill 本体随 repo 走（本目录），Codex 侧软链一次即可被自动发现：

```bash
ln -sfn /mnt/workspace/work_dir/my_scripts/skills/llm-label-verify "${CODEX_HOME:-$HOME/.codex}/skills/llm-label-verify"
```
