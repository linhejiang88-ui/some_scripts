# 迭代记录（原始 README，prompt_verify 时期）

> 本文是逐轮 prompt 迭代（v1→v3）的原始工作日志与完整数字存档；运行方式与约定见 `../SKILL.md`，
> 迭代协议见 `prompt-iteration.md`。文中 `prompt_verify/…` 路径即现在的 `skills/llm-label-verify/…`。

---

## 原始 README 正文

用 vLLM 部署的 `Qwen3-4B-Instruct-2507` 复核 `out/sentences_labeled.csv` 的规则标签
（规则见 `../process_MaritimEmails.ipynb`）。

## 文件
- `start_vllm.sh`        启动 vLLM 服务（conda env py312 + venv-serve 兼容层，端口 8000）
- `llm_verify_labels.ipynb`  校验流水线 notebook（抽样 → prompt → 并发推理 → 一致性统计）
- `run_verify.py`        notebook 的命令行等价版本，共享 checkpoint
- `make_report.py`       由 verified.csv 生成自包含 HTML 可视化报告 report.html（图表内嵌 base64）
- `compare_runs.py`      两轮 checkpoint 对比（总体一致率 / 逐标签 recall·precision / 主标签迁移）
- `report.html`          最新报告（prompt v3 全量 125,368 句，2026-11-27 14:15）
- `report_v1.html`       上一轮（prompt v1）报告存档
- `eval_verify.py`       严格校验 eval：远程 API（qwen3.8-flash）逐标签审查 rule_labels/llm_labels 并给出 gold，随机抽检（默认 200 条）
- `venv-serve/`          transformers 4.57 覆盖层（py312 的 system-site-packages venv），规避 transformers 5 与 vLLM 0.10.1 的 API 冲突

## 快速使用
```bash
./start_vllm.sh                                   # 起服务
python3 run_verify.py --full                      # 全量 125,368 句（约 13 分钟，A10）
python3 run_verify.py --n 3000 --concurrency 64   # 分层抽样
python3 make_report.py                            # 重新生成可视化报告
python3 eval_verify.py --n 200                    # 远程 API 严格抽检（LLM-as-judge）
PROMPT_VER=v3 python3 make_report.py              # 报告标注 prompt 版本
python3 compare_runs.py                           # 对比两轮 checkpoint（默认 v1 vs 当前）
```

## 输出
- `../out/llm_verify/verified.csv`      每句 rule_labels vs llm_labels + 一致性字段
- `../out/llm_verify/checkpoint.jsonl`  断点文件（重跑自动续；全新校验先删除它）
- `../out/llm_verify/eval_200.csv`      eval 明细（gold、逐标签判定理由、head-to-head）
- `../out/llm_verify/eval_summary.md`   eval 汇总报告
- `../out/llm_verify/{verified,checkpoint}_v1.*` / `eval_200_v1.csv` / `eval_summary_v1.md`  prompt v1 轮次存档
- `prompt_verify/full_run_v3.log`  本轮全量运行日志

## eval 说明
- 审查走远程 OpenAI 兼容 API（`qwen3.8-flash`，`extra_body={"thinking":{"type":"disabled"}}`，temperature=0）
- key 优先读环境变量 `LLM_API_KEY`，未设置时用脚本内置默认值；可用 `LLM_EVAL_MODEL` 换模型
- 判定标准：标签需被句子语义明确支持（触发词出上下文不算），且不得遗漏最具体主题；程序按 gold 重算 all_ok / Jaccard / winner

## 环境注意
- 系统默认 Python 的 vllm 是 ROCm 版（A10 不可用）；必须走 `start_vllm.sh` 的 venv-serve 路径
- 服务启动必须 `VLLM_PLUGINS=""`，否则 ms-swift 的 vLLM 插件导入即崩
- 停止服务：`pkill -f vllm.entrypoints`

## Prompt v2（2026-11-27，依据 judge 抽检修正）
针对 eval 暴露的系统性偏差收紧定义并加消歧规则（notebook / run_verify.py / eval_verify.py 三处同步）：
- generic_followup：句子含任何具体主题时禁用（judge 拒 29 次 → 15）
- port_ops：限港口操作/港口费本身；港口名→route_port，报价内含费→incoterm（20 → 11）
- rate_quote vs counter_offer：议价语境（closer to/too high）主标签归 counter_offer（9→2、7→2）
- cargo_spec：仅当货量/品种是主语，"per MT" 作价格单位不算
- closing_confirm：仅说话人自己接受/敲定；询问对方是否继续算 followup
- schedule_availability：明示 laycan/窗口/日期优先检查该标签（漏标 9 次的主因）
A/B（同 200 句、同一 v2 judge）：主标签=gold 78.5%→81.5%，严格通过率 43.5%→57.0%，Jaccard 0.655→0.703。
遗留：social_admin 被拒 12→17，v2 定义下反而过度使用，待下轮迭代。
明细：out/llm_verify/ab_prompt_v2_200.csv（含 llm_labels_v2）。

重跑 v2 全量校验前需先清断点：`rm out/llm_verify/checkpoint.jsonl`（否则 run_verify.py 会跳过已跑句子）。

## Prompt v3（2026-11-27，针对 social_admin 迭代）
v2 遗留问题：`social_admin` 吸收了 'let me know your thoughts / don't hesitate to contact' 类纯跟进句，并作为主题句副标签滥用。
v3 修改（notebook / run_verify.py / eval_verify.py 已同步）：
- generic_followup 定义显式收入这些模式（'let me know your thoughts'、'if this works for your team'、'could you handle this?' 等）
- social_admin 收窄为"不索取业务信息的社交/行政句"，并禁止与主题标签共用作副标签
- SYSTEM_PROMPT 消歧规则新增对应边界

A/B（同 200 句、v3 judge，明细 out/llm_verify/ab_prompt_v3_200.csv）：
- social_admin 出现 25→15，被拒 19→10
- 主标签=gold 81.0%→82.5%，Jaccard 0.706→0.726，严格通过率 58.0%→57.5%（持平）
- 代价：generic_followup 被拒 14→20（模型把弱主题句归入 followup，如 shipping agencies→port_ops）
遗留：个别主题句仍带 social_admin 副标签；v4 可继续收紧 generic_followup 的"弱主题"判定。

## Prompt v3 全量重跑（2026-11-27 14:11）
`run_verify.py --full --concurrency 64`：125,368 句 / 13.3 分钟 / 0 错误（Qwen3-4B-Instruct-2507，A10，vLLM 0.10.1）。
v1 轮次已存档（`verified_v1.csv`、`checkpoint_v1.jsonl`、`eval_200_v1.csv`、`eval_summary_v1.md`、`report_v1.html`）。

与规则一致度（同一批句子，`python3 compare_runs.py`）：

| metric | v1 | v3 | Δ |
|---|---|---|---|
| 主标签一致 | 51.6% | 49.1% | −2.5pt |
| 完全一致 | 31.1% | 36.3% | +5.1pt |
| 任一标签重合 | 69.3% | 67.3% | −2.0pt |
| 平均 Jaccard | 0.481 | 0.497 | +0.016 |

44.0% 的句子标签发生变化，其中 54% 只动了副标签。标签出现次数主要迁移：
`counter_offer −8,107`、`port_ops −7,203`、`social_admin −5,116`、`docs_contract −1,813`；
`schedule_availability +2,759`、`other +2,517`、`route_port +1,324`。
主标签最大流向：`counter_offer→rate_quote 2,265`、`counter_offer→generic_followup 1,919`、
`laytime_terms→schedule_availability 1,738`、`route_port→cargo_spec 1,669`、`social_admin→other 1,666`。

judge 严格抽检（v3 judge，同一 200 句，`eval_200.csv`）：LLM 严格通过率 57.5%（rule 48.0%）、
主标签=gold 84.0%（rule 51.5%）、Jaccard 0.744（rule 0.564）；head-to-head llm 38.5% / rule 20.5% / both 38.0% / neither 3.0%。
- 全量重跑与 A/B 的 v3 标签 97% 一致（temperature=0，差异来自 vLLM 批处理抖动）。
- ⚠️ v1 轮 eval 用的是 v1 judge，定义已变，跨轮 judge 数字只能看趋势不能作差；规则侧标签未变而通过率 50.5%→48.0% 即是证据。
- 遗留短板：`port_ops` 通过率 29%（出现 25→17 但仍偏多）、`laytime_terms` 29%、`other` 25%、`social_admin` 50%；
  `generic_followup` 通过率 54%→65% 但仍是最大标签（35,854 次）。
- 与规则一致度下降是预期结果：v3 定义按 judge 判定标准收紧，而非向正则对齐。
