# Prompt 迭代协议

目标不是"让模型更像正则"，而是**让标签更符合定义**。判断依据只用 judge 给出的 gold；
与规则的一致率（`compare_runs.py`）用来看改动波及面，不当质量指标。

## 一轮迭代（v_next）

```bash
cd /mnt/workspace/work_dir/my_scripts/skills/llm-label-verify/scripts
# 1. 改 prompts.py：LABEL_DEFS / SYSTEM_PROMPT 消歧规则，并把 PROMPT_VERSION 递增
# 2. 先在同一批句子上小样本 A/B（固定 200 句，与上一轮 judge 完全同一集合）
./make_ab_set.py --n 200 --out /tmp/ab200.csv
./run_verify.py  --input /tmp/ab200.csv --full --tag v4ab --out-dir /tmp/ab   # 子集也保留全量 row_id
./eval_verify.py --input /tmp/ab/verified_v4ab.csv --tag v4ab --n 200
# 3. 三项指标都看：主标签=gold、严格通过率、Jaccard；n=200 时 ±2pt 内是噪声（temp=0 仍有批处理抖动）
# 4. 通过后再全量：
./run_verify.py  --full --tag v4
./eval_verify.py --tag v4 --n 200
./compare_runs.py --old checkpoint_v3.jsonl --new checkpoint_v4.jsonl
./make_report.py  --csv verified_v4.csv --prev-csv verified_v3.csv
# 5. 在 history.md 追加本轮：改了什么、judge 数字、遗留问题
```

## 可比性规则

- **同一批句子**：`make_ab_set.py` 与 `eval_verify.py` 都用 `random_state=seed`，但只对**同一份输入 CSV**成立。
  比较两轮前先确认 row_id 交集 = n（v1→v3 就是这么对齐的）。
- **同一 judge 定义版本**：judge 与 classifier 共用 `prompts.py`，所以定义一改，**跨轮 judge 数字全部作废**。
  证据：规则标签一次没变，v1→v3 的规则侧严格通过率仍从 50.5% 掉到 48.0%。
  同轮内的 A/B（旧标签 vs 新标签，同一 judge）才有效，例如 README 记录的 v1 vs v2：78.5% → 81.5%。
- **judge 只判"符合定义"**：被评 prompt 也是按同一份定义写的，judge 会系统性偏袒措辞贴合定义的版本。
  重要结论要人工复核 `winner=rule` 与 `winner=neither` 的样本（`eval_summary_<tag>.md` 末尾列了典型样例）。

## 归档约定

`<artifact>_<tag>`：`checkpoint_v4.jsonl`、`verified_v4.csv`、`eval_v4_200.csv`、`eval_summary_v4.md`、
`report_v4.html`。**不要**用删旧 checkpoint 的方式"重跑新版本"——换 tag 即可，旧轮次永远留着可比。
`make_report.py` 默认取最新一轮 + 次新一轮做对比区块，`--csv/--prev-csv/--eval-csv` 可显式指定。

## 当前状态（v3，2026-11-27 全量 125,368 句）

judge 严格抽检（v3 定义，同一 200 句）：

| | rule | LLM |
|---|---|---|
| 严格通过率 | 48.0% | **57.5%** |
| 主标签 = gold | 51.5% | **84.0%** |
| 平均 Jaccard | 0.564 | **0.744** |

head-to-head：LLM 胜 38.5% / 规则胜 20.5% / 都对 38.0% / 都错 3.0%。
与规则一致度（仅作波及面参考）：主标签 51.6%→49.1%、完全一致 31.1%→36.3%、Jaccard 0.481→0.497；
44.0% 的句子标签变了，其中 54% 只动副标签。标签出现次数：`counter_offer −8.1k`、`port_ops −7.2k`、
`social_admin −5.1k`；`schedule_availability +2.8k`、`other +2.5k`。

## 待办（v4 候选，按收益排序）

1. **`generic_followup` 过度吸收弱主题句**：出现 35,854 次（最大标签），judge 通过率仅 65%，
   典型误判 `shipping agencies → port_ops`、`please advise suitable candidates → rate_quote`。
2. **`port_ops` 仍偏多**：通过率 29%（出现 17），与 `route_port` / `incoterm_boundary` 边界没清干净。
3. **`laytime_terms` 与 `schedule_availability` 互抢**：laytime 通过率 29%，全量有 1,738 句主标签流向 schedule。
4. **规则侧 `other` 桶才是最大问题**：25,318 句（20.2%）只有 12.6% 被模型认可，主要流向
   generic_followup 22% / social_admin 16% / other 13% → 该扩充正则词表或对该桶单独二次处理，而不是继续调 prompt。
5. 主标签混淆 top（v1→v3 迁移）：`counter_offer→rate_quote 2,265`、`social_admin→other 1,666`、
   `closing_confirm→generic_followup 810`、`generic_followup→social_admin 704`。

完整逐轮数字与修正过程见 `history.md`。
