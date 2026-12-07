---
name: bert-text-classifier
description: 把已标注的句子 CSV 训成离线 BERT 文本分类器——分组切分与句子去重防泄漏、类别加权、loss 可选 ce/bce/soft-ce/rlcd（含 label smoothing）、按 dev macro-F1 存 best、逐类 P/R/F1 与混淆错例、评测带 ECE/Brier 校准、单句/CSV 批量推理；产物按 out/text_classify/<project>/ 项目隔离。默认 MaritimEmails 询盘 17 类（out/llm_verify/verified_v3.csv，文本列 sentence，标签列 llm_labels）；换数据集用 --input/--text-col/--label-col/--group-col，已经用 text-label-analysis 切好分的直接 ingest_analysis.py --analysis <会话上下文里的分析目录>（可自动发现），底座按数据 CJK 占比自动选中/英文模型。用于标签蒸馏与批量打分，不用于给规则标签做校验或迭代分类 prompt（那用 llm-label-verify）。
metadata:
  short-description: BERT 文本分类训练/评测流水线
---

# BERT 文本分类（询盘问题类型）

`MaritimEmails_询盘分类.ipynb` 第 7 节的可执行版：输入一句请求句，输出 17 类询盘问题类型。
标签来自 `llm-label-verify` 迭代出的 `out/llm_verify/verified_v3.csv` 的 `llm_labels`
（形如 `rate_quote|generic_followup`，`|` 第一段是主标签），蒸馏成一个 110M 的离线分类器。

## 流水线

```bash
cd /mnt/workspace/work_dir/my_scripts/skills/bert-text-classifier/scripts
PY=/root/miniconda3/envs/py312/bin/python

$PY prepare_data.py                                             # CSV → data/{train,dev,test}.csv + 泄漏自检（≈3s）

# 替代路径：直接吃 text-label-analysis 的切分产物（自动补 dev + 泄漏复检；project 默认取 tag）
#   分析目录从当前会话上下文拿（text-label-analysis 刚写的 out/text_classify/analysis/<tag>）；
#   上下文里没有就不带参数重跑 ingest，它会自动选最新一个并打印候选供确认。
$PY ingest_analysis.py --analysis ../../../out/text_classify/analysis/<tag>
$PY train_bert.py --project <tag> --run-name emo_full --epochs 3
    # 底座/max-len 由 label_map 的语言建议自动定（中文→hfl/chinese-roberta-wwm-ext+48），--model 可覆盖
$PY eval_bert.py --model emo_full --project <tag> --split test
    # → out/text_classify/<tag>/runs/emo_full/eval_test.{json,html}（html 单文件报告，含 ECE/Brier 校准区块）

# 换损失函数（不传 --loss 就按 mode 自动：primary→ce / multilabel→bce，数值与旧版逐 epoch 一致）
$PY train_bert.py --project <tag> --run-name emo_ls05 --epochs 4 --label-smoothing 0.05  # 最便宜的校准提升
$PY train_bert.py --project <tag> --run-name emo_rlcd --epochs 4 --loss rlcd             # 有真·软目标才划算
    # 构造方式、公式、实测对比与选型顺序见 references/losses.md（soft-ce/rlcd 参照 NandhaKishorM/laya）
$PY eval_bert.py --model emo_ls05 --project <tag> --split test && \
$PY compare_runs.py --project <tag> --all        # 各 run 先 eval 完，再出一页 loss 对比（accuracy + ECE 同列）

$PY prepare_data.py --project maritim                               # CSV → <project>/data/{train,dev,test}.csv + 泄漏自检
$PY train_bert.py --project maritim --run-name smoke --per-class-limit 200 --epochs 1 --device cpu  # 冒烟，先证明标签可学
$PY train_bert.py --project maritim --run-name full --epochs 3 --batch-size 32    # 全量（要 GPU，先停 vLLM）
$PY eval_bert.py --model full --project maritim --split test        # 逐类 P/R+F1 + 混淆 + errors/eval_test.html
$PY predict_bert.py --model full --project maritim --text "Please advise your best freight rate for 12,000 MT from Rotterdam to Jakarta."
$PY analyze_errors.py --run full --project maritim --split test     # 错误归因报告（分型/切片/阈值）

`--project` 缺省时自动读 `label_map.json` 里的 project（prepare_data/ingest_analysis 写入），再回退
`$CLF_PROJECT` / `default`。**传了 `--project` 就只认该项目的 `data|runs|reports`**，缺 run 或缺数据直接报错，
绝不跨项目取模型/数据集（否则会用错权重出一份看着正常的报告）；只有完全不指定项目时才回退旧 MaritimEmails
平铺产物（`out/text_classify/data|runs|reports`），那些 run 无需迁移，报错信息会点名平铺目录里有什么。

## 五条不变量

- **标签口径只有一个来源** `scripts/common.py`：`split_labels()` 决定 primary（取 `|` 第一段）还是
  multilabel（取全部），`prepare_data`/`train`/`eval`/`predict` 四处共用；标签 id 存在
  `<project>/data/label_map.json` 并随模型复制到 `runs/<run>/model/label_map.json`。**不要**在任何一处重新
  `sorted(labels)`——id 错位时模型照样能跑，分数只是接近 1/K。
- **切分必须按 group（默认 `thread_id`）+ 句子去重**，`prepare_data.py` 的 `group_no_overlap` /
  `text_no_overlap` 任一 FAIL 就直接退出、不产出可用数据。本语料 38% 是逐字重复的模板句，
  不去重时 exact 会虚高到没有参考价值。
- **指标必须和 majority 基线一起看**：`prf_report()` 每次都带 `majority_baseline`，
  `exact_match ≤ 基线` 会打 `[warn]`（旧 notebook 那次 acc 0.167 就是这个形态）。
- **best checkpoint 按 dev macro-F1 存**，不是最后一个 epoch，也不是 accuracy；
  `history.json` 保留每个 epoch 的 loss/exact/macro-F1，用来判断是欠拟合还是过拟合。
- **错误必须分型再动手**：`analyze_errors.py` 把错误拆成
  `secondary_leak / rule_backed / junk_swap / low_confidence / confident_wrong / residual`，
  前两类是标注口径问题（不该靠训练解决），后几类才是模型问题。
- **产物按项目 + run 两级隔离**：一切写在 `out/text_classify/<project>/` 下；
  `runs/<run-name>/` 含 `model/ metrics.json history.json config.json eval_*.{json,html} errors_*.csv`。
  换配方就换 `--run-name`，换数据集就换 `--project`，换标签源加 `--tag`，不要覆盖旧的那份。

## 输入约定

- CSV 需要文本列与标签列：默认 `sentence` / `llm_labels`，分组列 `thread_id`（缺失则退化为逐行切分）。
  标签列找不到时按 `llm_labels → labels → rule_labels` 回退并打印提示。
- 数据集若已由 `text-label-analysis` 切好分：`ingest_analysis.py --analysis <分析目录|tag>` 替代
  `prepare_data.py`——**分析目录优先从会话上下文取**（刚跑完分析的那个路径），不确定就省略参数让它
  自动选最新并核对打印的候选；校验 fields 已确认/label_map/跨 split 泄漏，缺 dev 时按 group 补切
  （`--dev-size 0.05`）；语言检测（CJK 占比）结论写入 `label_map.json` 的 `language/base_model/max_len`。
  之后 `train_bert.py --project <tag>` 无需再传模型与长度——**底座由数据语言决定，显式 `--model` 仅用于覆盖**。
- 标签值大小写不敏感，`| , ; /` 都算分隔符；主标签命中 `--drop-labels`（默认 `noise,error`）整行丢弃；
  样本数 < `--min-class-count`（默认 50）的类别整体剔除并在报告里点名。
- 多标签要保副标签就 `prepare_data.py --label-mode multilabel`（BCE + pos_weight，
  此时 `exact_match` 是 subset accuracy，天然比 primary 模式低一个量级，别跨模式对比）。
- 换 loss 要**同时报 accuracy 和 ECE**：硬标签上 `soft-ce` 恒等于 `ce`、`rlcd` 反而更差且更过度自信，
  只比准确率会得出错误结论。四种 loss 的构造与实测见 `references/losses.md`。
- `eval_bert.py --model <目录>` 能直接评测任意 HF 分类 checkpoint（无 `label_map.json` 时回退读
  `config.json` 的 `id2label`），所以旧 `models/bert-inquiry` 也能拿来对拍；实测它在这份去重后的
  test 上 exact 0.099 / macro-F1 0.037，低于 0.183 基线，别当起点。

## 环境

- 一律用 `/root/miniconda3/envs/py312/bin/python`（torch 2.7.1+cu126、transformers 5.22.2、pandas 3.1.1；**没有 sklearn**，指标在 `common.py` 里手算）。
- 权重走 `HF_HOME=/mnt/workspace/work_dir/data/.cache/huggingface`，`bert-base-uncased` 已在缓存里，
  命中即 `local_files_only` 离线加载（直连 `hf-mirror.com` 偶发 429 退避）；
  中文底座 `hfl/chinese-roberta-wwm-ext` 也已入缓存；大权重被 mirror 掐断时单文件补拉：
  `HF_ENDPOINT=https://hf-mirror.com hf download hfl/chinese-roberta-wwm-ext pytorch_model.bin`。
  `data/bert-base-uncased/` 是 MindSpore ckpt，不能用。
- **A10 显存被 `llm-label-verify` 的 vLLM 常驻占掉 21GB**，跑 GPU 训练前先
  `../llm-label-verify/scripts/start_vllm.sh --stop`。`train_bert.py` 启动时会打印剩余显存并在 <4GB 时提示。
- 实测吞吐：CPU（8 核 fp32，batch 16/max_len 48）≈5-7 sent/s → 全量 61,893 句约 3-4 小时/epoch，
  所以冒烟用 `--per-class-limit`，全量请上 GPU。`max_len=64` 已覆盖本语料 99.7% 的句子（p99.9≈80 词）。

## 产物位置

默认根目录 `../../../out/text_classify/<project>/`（项目名 = `--project` > label_map.project > `$CLF_PROJECT` > `default`；
不指定项目时才回退旧平铺 `data|runs|reports`）：

| 路径 | 内容 |
|---|---|
| `data/` | `train.csv dev.csv test.csv label_map.json data_report.md`（`--tag` 时 `data_<tag>/`；`ingest_analysis.py` 也写这里） |
| `runs/<name>/model/` | 权重 + tokenizer + `label_map.json`（`--model <name>` 自动解析到这里） |
| `runs/<name>/{metrics,history,config}.json` | 训练超参、逐 epoch 指标、best 指标 |
| `runs/<name>/eval_<split>.json` | 汇总指标 + 混淆 Top-15 + 校准（ECE/Brier/分箱）+（可选）与 `--compare-col` 的一致率 |
| `runs/<name>/eval_<split>.html` | 单文件评测报告：指标卡 / 校准区块 / 训练历史 / 逐类条形表 / 混淆 / 错例折叠 |
| `runs/<name>/errors_<split>.csv` | 错例（gold/pred/text），送人工裁决用 |
| `reports/error_analysis_<run>_<split>.md` | 错误归因报告（分型 / 切片 / 阈值-覆盖率） |
| `reports/<run>_<split>_preds.csv` | 逐行预测 + 置信度 + 归因列，二次分析用 |
| `reports/loss_compare_<split>.{json,html}` | `compare_runs.py` 的跨 run loss/校准对比表 |

## 参考

- `references/recipes.md` — 模型选型、超参起点、常用 recipe、调参顺序、实测吞吐、标签蒸馏验收闭环
- `references/losses.md` — loss 构建方式：ce / bce / soft-ce / rlcd（公式、proper scoring rule、实测 accuracy-ECE 对照、选型顺序）
- `scripts/losses.py` — 上述 loss 的可运行实现，`train_bert.py --loss` 直接调
- `scripts/compare_runs.py` — 读各 run 的 `eval_<split>.json`，横向对比 loss/smoothing 的 accuracy 与校准
- `scripts/analyze_errors.py` — 错误归因：分型互斥 + 置信度阈值-覆盖率 + 模板重叠/截断/角色切片
- `scripts/ingest_analysis.py` — 接入 text-label-analysis 切分产物（校验 + 补 dev + 语言检测）
- `references/pitfalls.md` — 分数虚高、打不过基线、显存/版本坑、指标口径、数据卫生
- `notebooks/bert_text_classifier.ipynb` — 交互式版本，import 同一批 `scripts/` 函数，适合改超参与看错例

## 安装 / 复用

skill 本体随 repo 走（本目录），Codex 侧软链一次即可被自动发现：

```bash
ln -sfn /mnt/workspace/work_dir/my_scripts/skills/bert-text-classifier "${CODEX_HOME:-$HOME/.codex}/skills/bert-text-classifier"
```
