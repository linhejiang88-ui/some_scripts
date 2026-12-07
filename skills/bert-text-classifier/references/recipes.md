# 配方与实测口径

## 默认数据（MaritimEmails 询盘 17 类）

`prepare_data.py` 不带参数即读 `out/llm_verify/verified_v3.csv`（`sentence` / `llm_labels` / `thread_id`），
实测 3.1s 出结果：

| 步骤 | 行数 |
|---|---|
| 原始 | 125,368 |
| 剔除主标签 `noise` | 124,538 |
| 句子去重（−46,989 条模板句） | **77,549** |
| 切分（seed=42，按 thread 分组） | train 61,893 / dev 3,872 / test 11,784 |

17 类，最大类 `rate_quote` 18.6%、最小类 `quality_compliance` 1.0%；线程组 17,636 个。
每条句子的词数中位数 11、p99.9 ≈ 80 → `--max-len 64` 覆盖 99.7%（原 notebook 用 128，纯浪费）。

## 模型选型

不传 `--model` 时按数据语言自动定（`label_map.base_model` > CJK 占比现场检测）：中文走
`hfl/chinese-roberta-wwm-ext` + `max_len 48`，英文走 `bert-base-uncased` + `max_len 64`。

| `--model` | 参数量 | 说明 |
|---|---|---|
| 自动（英文默认 `bert-base-uncased`） | 110M | 本地缓存已就绪（`HF_HOME` 指向 `data/.cache/huggingface`），离线可加载 |
| 自动（中文默认 `hfl/chinese-roberta-wwm-ext`） | 102M | 纯中文/中英混合语料首选，缓存已就绪；`--max-len` 48 足够口语短句 |
| `distilbert-base-uncased` | 66M | 约快 1.6x，通常掉 1-2 点；要下载 |
| `microsoft/deberta-v3-base` | 184M | 常高 2-4 点，但 LR 要降到 `2e-5`，且需要外网下载 |
| `/mnt/workspace/work_dir/my_scripts/models/bert-inquiry` | 110M | 旧 notebook 产物，acc 0.167 / macro-F1 0.062，**低于基线，不要当起点** |

`/mnt/workspace/work_dir/data/bert-base-uncased/` 只有 `mindspore.ckpt`，transformers 读不了，别指过去。

## 吞吐与耗时（本机 A10 单卡 / 8 核 CPU）

| 场景 | 实测 |
|---|---|
| CPU fp32，batch 16，max_len 48 | **≈5-7 sent/s**（340 句 1 epoch 含评测 ≈55s） |
| CPU 全量 61,893 句 | ≈3-4 小时/epoch，不推荐 |
| GPU 全量 | vLLM 常驻占 21GB/23GB，先 `../llm-label-verify/scripts/start_vllm.sh --stop` 再训 |

GPU 起步建议 `--batch-size 32 --max-len 64`（bf16 autocast 已默认开），单卡 A10 足够；
`--per-class-limit` 是冒烟利器：每类 N 条，17×200=3,400 句就能判断链路和标签是否可学。

## 三个常用 recipe

```bash
# A. 冒烟：只证明链路通（权重能加载、能反向、能存 best、指标算得出来）。
#    实测每类 200 条 / 1 epoch / CPU：dev exact 0.244（基线 0.206），test exact 0.160（基线 0.180）
#    —— 冒烟分数低于基线是预期，别拿它判断标签质量或收敛情况。
./train_bert.py --run-name smoke --per-class-limit 200 --epochs 1 --device cpu --dev-limit 1200
./eval_bert.py --model smoke --split test --limit 500 --device cpu

# B. 中等：先确认收敛，再决定要不要跑全量（GPU）
./train_bert.py --run-name mid --limit 20000 --epochs 2 --batch-size 32

# C. 全量蒸馏（GPU，bf16）
./train_bert.py --run-name full --epochs 3 --batch-size 32 --max-len 64 --max-class-weight 5
./eval_bert.py --model full --split test
./eval_bert.py --model full --input ../../../out/llm_verify/verified_v3.csv --compare-col rule_labels
./predict_bert.py --model full --input ../../../out/test.csv --text-col sentence --out ../../../out/test_bert.csv
```

## 调参顺序（先便宜的后贵的）

1. **标签质量**：`llm-label-verify` 那边把 prompt 迭代好（模型学的是标签的上限）。
2. **剔除垃圾桶类**：`--drop-labels noise,error,other` 重跑一版数据，macro-F1 通常立刻好看且更可信。
3. **加权**：`--max-class-weight 2` → `5` → `0`（关掉）各跑一次，看稀有类 recall 与整体 macro-F1 的取舍。
4. **loss 与软化**：置信度不可信（要拒识/排序）先 `--label-smoothing 0.05`（实测 ECE 减半、只掉 0.24pt）；
   手上有 teacher 分布才换 `--loss soft-ce` / `--loss rlcd`，硬标签上它们不赚（见 `losses.md` 实测表）。
5. **序列长度**：`--max-len 64` 起步（中文底座默认 48）；错例里出现"句子被截断"再升。
6. **阈值**：multilabel 模式默认 0.5 偏保守，稀有类召回低就降到 0.35（`prepare_data` 时记进 label_map 的 threshold 由 `train_bert.py --threshold` 写入）。
7. **换模型**：以上都做完还差，再上 `deberta-v3-base`（记得 `--lr 2e-5`）。

## 验收闭环（跑完一定要做）

```bash
./eval_bert.py --model full --project maritim --split test        # → runs/full/eval_test.html 单文件报告
./analyze_errors.py --run full --project maritim --split test      # → 归因 md + errors csv（送人工裁决）
```

看结果的顺序：`eval_<split>.html` 顶部 verdict（必须先打过 majority 基线）→ 逐类 F1 找最差的类 →
翻 `runs/<run>/errors_<split>.csv` 抽 20 行人工判断"模型错"还是"标签错"。标签错就回
`text-label-analysis` 改标签定义（或 `llm-label-verify` 改 prompt）重做数据；模型错才回到上面的调参顺序。
指标别只看 `test` 总分：run `full` 的切片「与 train 的模板重叠」里 有/无同模板 差 5.5pt，
全新话术的真实期望约 0.83 —— 总分高可能只是在背模板句。

## 与 llm-label-verify 的分工

- `llm-label-verify`：规则标签 vs 模型标签、prompt 迭代、judge 抽检 → 产出 `verified_<tag>.csv`。
- 本 skill：把 `verified_<tag>.csv` 的标签蒸馏成离线 BERT（省推理成本、可批量打分），
  再反过来用 `predict_bert.py` 给全量句子打分，找 `rule_labels`/`llm_labels` 三方分歧句送人工。
