# rubric 与判定 schema

写 rubric 前先看这一页：字段怎么填、三种模式各自固定输出什么、哪些偏置必须防、常见配方。

## rubric 字段

结构化文件（`.json` / `.yaml`）字段全表；散文文件（`.md` / `.txt`）只有 `freeform` 生效，整段原文进 system prompt。

| 字段 | 适用 mode | 作用 | 缺省 |
|---|---|---|---|
| `name` | 全部 | summary / 产物里的标识 | 文件名，或 `default` |
| `mode` | 全部 | `pointwise` / `pairwise` / `reference`；CLI `--mode` 优先级更高 | `pointwise` |
| `task` | 全部 | 一句话说明"被评的是什么"，进 system prompt 开头 | 空 |
| `language` | 全部 | `zh` / `en`；不填则要求"理由跟随 TEXT 语言" | 跟随文本 |
| `scale.min` `scale.max` | 全部 | 打分区间（reference 用于 `score`） | 1 / 5 |
| `scale.anchors` | 全部 | `{"1": "...", "3": "...", "5": "..."}`，锚点描述直接进 prompt，是压住"分数全挤在 4-5"的最有效手段 | 空 |
| `criteria[].name` | pointwise / pairwise | 决定输出列名 `judge_score_<name>` | 内置 `relevance` / `correctness` / `clarity` |
| `criteria[].definition` | 同上 | 判据本身，要可操作 | — |
| `criteria[].weight` | pointwise | `overall` 的加权权重 | 1 |
| `criteria[].fail_if` | pointwise | 硬否决条件；命中则 `verdict` 必须 `fail` | 空 |
| `instructions` | 全部 | 追加判定规则（防长度偏置、忽略格式、缺信息怎么判…） | 空 |
| `verdict.pass_threshold` | pointwise | `overall ≥ 阈值` 才 pass | `(min+max)/2` |
| `few_shot[]` | 全部 | `{"input": {"text","text_b","context","reference"}, "verdict": {...}}`，最多取 4 条，**每条都进每次调用** → 明显涨 token，只在标准难以文字描述时用 | 空 |

reference 模式下 `criteria` 是可选的"附加审查点"（会拼进 prompt 影响 `error_type` 判定），不参与逐 criterion 打分。

## 三种模式的固定输出 schema

模型必须只回一个 JSON 对象（无 markdown 围栏）；`judge.py` 按 mode 解析，多余字段丢弃。

```jsonc
// pointwise
{"scores": {"<criterion>": 4}, "overall": 4.0, "verdict": "pass",
 "issues": ["<criterion>: 具体问题"], "reason": "一到两句"}

// pairwise（A/B 是槽位，交换位置跑第二遍时由脚本映射回原始 A/B）
{"scores": {"<criterion>": {"a": 4, "b": 3}}, "winner": "a", "reason": "决定性差异"}

// reference
{"correct": true, "score": 5, "error_type": "none", "reason": "一句话"}
// error_type ∈ none | partial | missing | wrong | extra | format
```

解析容错（不需要在 rubric 里重复约束）：分数一律 clamp 到 `scale` 区间；`overall` 缺失时按 weight 现算；
`verdict` 非法时按 `pass_threshold` 推；`error_type` 非法时按 `correct` 推；只有 rubric 声明过的 criterion
会被收进列（模型自作主张加的标准直接丢掉）；完全解析不出 JSON → `judge_error=PARSE_FAILED`，原文在 `judge_raw`。

## 输出列

| mode | 列 |
|---|---|
| 共有 | `judge_reason` `judge_error` `judge_tokens` `judge_raw`（`--no-raw` 可去掉） |
| pointwise | `judge_score_<criterion>` `judge_overall` `judge_verdict` `judge_issues`（多条用竖线拼接） |
| pairwise | `judge_winner`(a/b/tie) `judge_flip` `judge_score_<criterion>_a` `_b`（双位置取均值）`judge_raw_rev` |
| reference | `judge_correct` `judge_score` `judge_error_type` |

## 偏置控制清单

- **位置偏置**：pairwise 默认正序 + 交换各判一次，翻转记 `tie` 并报 flip 率。flip 率 > 20% = 标准判不动这批数据，
  先补 `criteria` 定义（尤其是"两者都对时看什么"），不要直接采信胜负。
- **长度 / 客气偏置**：`instructions` 里明写"不因更长、更自信、更礼貌而加分"（内置模板已带）；
  真在乎简洁就把 `conciseness` 单列一个 criterion，而不是靠一句叮嘱。
- **自我偏好**：裁判模型别和被评模型同源；无法避免时（都只有 qwen3.8-flash 可用）在结论里注明，
  并抽 20-30 条人工复核。
- **格式偏置**：markdown/emoji 会影响观感 → `instructions` 写"忽略排版，只看内容"。
- **严格度漂移**：同一轮对比必须锁同一 `rubric_hash`（summary/run_meta 头部有）；改标准就换 `--tag` 重跑，
  不要拿旧 tag 的数字和新 tag 比。
- **裁判也会错**：judge 的一致率/通过率是**信号不是真值**。第一次用某个 rubric，先人工看 20-30 条
  `judge_reason`，确认判据被正确理解，再去信汇总数字。

## 常见配方

- **prompt / 模型 A/B 选型**：`pairwise` + 双位置 + `correctness` 高权重 + `conciseness` 兜底 →
  看 summary 的 A/B/tie 与 flip 率，别只看胜场。
- **预测或标注质量抽检**：`reference` + `assets/rubric_label_match.json` +
  `--group-col <gold列> --sample-per-group 20` → `error_type` 分布告诉你错法（漏标 partial/missing、错标 wrong、
  多标 extra、格式不对 format）。
- **上线前门禁**：`pointwise` + 关键 criterion 写 `fail_if` + `verdict.pass_threshold` →
  把 `judge_verdict=fail` 的行捞出来人工过。
- **蒸馏前体检**：先 `pointwise` 抽 200 条看分数分布与问题归因，确认标签/输出值得学，再转 `bert-text-classifier` 训本地模型。
- **标签体系本身是否合理**：不是本 skill 的活，转 `text-label-analysis`；规则标签全量复核转 `llm-label-verify`。

## 什么时候别用 LLM judge

- 能用确定性规则判的（字符串相等、数值误差、JSON schema、正则）就别花 token，也更稳。
- 需要全量（>1 万条）打分：judge 只做抽样与迭代信号，全量交给蒸馏出来的本地模型。
- 需要跨月可比的线上指标：judge 有抖动，别当 KPI 源。
