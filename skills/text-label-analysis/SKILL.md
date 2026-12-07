---
name: text-label-analysis
description: 文本分类数据分析四步走：确认文本/标签字段（人工确认门禁）→ 标签分布分析 + LLM 自动归纳标签定义 → 每标签抽 20 条用 LLM few-shot 复现分类、按错因归因判断标签定义是否合理 → train/test 切分与标签说明文档。默认 MaritimEmails 询盘（out/llm_verify/verified_v3.csv，text=sentence label=llm_labels group=thread_id），换数据集用 --input/--tag。不用于训练模型（那用 bert-text-classifier）或规则标签全量复核（那用 llm-label-verify）。
metadata:
  short-description: 标签定义体检 + 数据集切分
---

# 文本分类数据分析（标签定义体检）

回答一个问题：**这份标签体系值不值得拿去训练？**
字段是否选对（人工确认）→ 分布是否健康、定义长什么样 → LLM 按定义 few-shot 能不能复现标注、
错在定义/标注/模型哪一头 → 最后给出可复用的 train/test 和一份人读的标签说明 `labels.md`。

## 四步流水线

```bash
cd /mnt/workspace/work_dir/my_scripts/skills/text-label-analysis/scripts
PY=/root/miniconda3/envs/py312/bin/python

$PY check_fields.py --input ../../../out/llm_verify/verified_v3.csv    # ① 体检：候选列+样例
#   → 把 field_report.md 的候选给用户看，【人工确认后】才继续：
$PY check_fields.py --confirm --text-col sentence --label-col llm_labels --group-col thread_id
$PY analyze_labels.py                                                 # ② 分布 + LLM 归纳定义（≈ 标签数 次调用）
$PY analyze_labels.py --definitions ../../llm-label-verify/scripts/prompts.py   # 有现成定义时加对比
$PY fewshot_check.py --per-label 20                                   # ③ 每类 20 条 few-shot 复现 + 错因归因
$PY split_dataset.py --test-size 0.2                                  # ④ 切分 + splits/labels.md
$PY make_html_report.py                                               # ⑤ 单文件 HTML 结论报告（只读产物，不调 LLM）
```

顺序固定 ①→②→③→④：② 产出的 `label_definitions.json` 是 ③ 的 prompt 来源，③ 的指标/混淆会写进 ④ 的
`labels.md`；⑤ 汇总全部结论给人看（自动对比 `check_metrics_vN.json` 多轮版本）。换数据集加 `--input 路径 --tag 名字`（产物按 tag 隔离，互不覆盖）；不带 tag 的后续脚本
默认取最近更新过的分析目录。

## 四条不变量

- **字段必须人工确认**：`fields.json` 的 `confirmed=false` 时，②③④ 一律拒绝运行。确认前把
  `field_report.md` 的列画像、候选评分和标签值预览展示给用户；text/label 拿不准、或数据里其实
  没有分组列时，要当面问，不要默认往下跑。
- **标签定义只有一个来源** `label_definitions.json`：② 写入（LLM 归纳 + 与 `--definitions` 给定定义的
  agreement/divergence），③ 拼 prompt，④ 生成 `labels.md`。要改定义就重跑 ②，不要在脚本里另抄一份。
- **few-shot 复现不许泄漏**：示例池从评测样本之外抽（同文本示例剔除）；`accuracy` 永远与
  `majority_baseline` 并排打印，低于基线 = 定义不可用。所有 LLM 调用走 ckpt jsonl，可断点续跑。
  **改定义后重跑 ③ 必须先把 `fewshot_ckpt/diagnose_ckpt` 等产物改名留档（如 `*_v1.*`）或换 `--tag`**：
  续跑按 row_id 认 key，不清缓存会把旧 prompt 的结果原样端回来，对比全是假的。
  修订来源两种都合规：重跑 ②（--definitions 或换示例种子）或直接手改 `label_definitions.json`
  （建议在文件里留 `revision_log`，按 ③ 的混淆归因写互斥条款）。
- **切分沿用 bert-text-classifier 的防泄漏口径**：按 group（默认 `thread_id`）整组划分 +
  归一化句子去重，`group_no_overlap` / `text_no_overlap` 任一 FAIL 就报错不产出；数据按 split 分目录
  （`splits/train/data.csv`、`splits/test/data.csv`），全量元数据集中在 `splits/meta/`
  （manifest 含源文件 md5/参数/逐 split 统计/泄漏结果/产物清单）；根目录另有兼容软链
  `train.csv / test.csv / label_map.json`，列名（id,group,text,labels,primary）与 bert skill 一致，
  `train_bert.py --data-dir <splits目录>` 直接可用（选模需要 dev 时重跑加 `--dev-size 0.05`）。

## 怎么读结果（标签定义是否合理）

- 核心是 `check_report.md` 的错因占比：`definition_overlap` / `definition_gap` 高 → **改定义**
  （给混淆对互写 NOT for 排除条款）；`gold_error` 高 → **先修标注**（转 llm-label-verify 复核）；
  以 `model_limit` 为主 → 定义合理，可进入训练。
- 某标签 20 条零复现或 F1 显著低于其余类 → 该定义缺可操作锚点，优先重写。
- `definitions_report.md` 的可疑清单另给三个信号：小类（support < 50）、单类占比 > 50%、
  与给定定义 conflict。

## 产物

`/mnt/workspace/work_dir/my_scripts/out/text_classify/analysis/<tag>/`（默认 tag = 输入文件名）：
`fields.json` `field_report.md`｜`distribution.json` `label_definitions.json` `definitions_report.md`｜
`fewshot_predictions.csv` `check_metrics.json` `check_report.md`｜
`splits/{train,test}/data.csv+stats.json`（`--dev-size>0` 时另有 `dev/`）｜
`splits/meta/{manifest,label_map,fewshot_snapshot}.json` `splits/meta/{data_report,labels}.md`｜
`analysis_report.html`｜`*_ckpt.jsonl`（续跑用）。

## 环境

- 一律 `/root/miniconda3/envs/py312/bin/python`（pandas + numpy + openai；不需要 torch）。
- LLM 走远程 OpenAI 兼容 API（默认 `qwen3.8-flash`，可用 `LLM_EVAL_MODEL/LLM_EVAL_BASE` 覆盖）：
  key 取环境变量 `LLM_API_KEY`，否则解析 repo 根 `AGENTS.md`，skill 内不落明文密钥。
- 标签值大小写不敏感，`| , ; /` 都算分隔符，主标签 = 第一段（与另两个 skill 同口径）。

## 安装 / 复用

```bash
ln -sfn /mnt/workspace/work_dir/my_scripts/skills/text-label-analysis "${CODEX_HOME:-$HOME/.codex}/skills/text-label-analysis"
```
