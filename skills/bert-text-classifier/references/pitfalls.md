# 坑位清单（按"先怀疑哪个"排序）

## 1. 测试集分数虚高

- **同线程泄漏**：句子是逐条打标签的，同一 `thread_id` 里全是近重复话术。按行随机切分时 train/test
  会共享线程上下文，`accuracy` 直接上 0.9 但上线就崩。`prepare_data.py` 按 group 切分并断言
  `group_no_overlap: PASS`。
- **整句重复**：本语料 124,538 句里有 46,989 条是逐字重复的模板句（38%）。`sentence` 完全相同的行
  跨 split 比同线程泄漏更隐蔽——`leakage_check` 里 `text_no_overlap` 专查这个，别用 `--no-dedup` 绕过。
- 想复现"虚高"对照实验：`--no-dedup` + `--group-col ""`（group 列缺失时逐行切分），看 exact 涨多少。

## 2. exact 打不过 majority 基线（模型等于没学）

`eval_bert.py` 会打印基线并 `[warn]`。按顺序排查：

| 检查 | 怎么看 |
|---|---|
| label id 错位 | 训练与评测必须共用 `model/label_map.json`。三处各自 `sorted(labels)` 会得到不同 id，分数接近 1/K |
| 权重其实没加载 | `Loading weights` 之后应有 199 个张量；只有 `classifier.*` 是 MISSING（新建头，正常） |
| 类别权重炸了 | 纯逆频率在本数据上是 20x+。看训练日志 `class weights:`，超上限就用 `--max-class-weight 2` 或 `0`（不加权） |
| 训练太短 | `history.json` 里 loss 还在明显下降就加 `--epochs`；冒烟（每类 200 条）本来就学不到东西 |
| LR 不匹配 | `bert-base` 5e-5 可用；`deberta-v3` 要降到 2e-5，否则前几百步就训废 |
| 标签本身在抖 | 标签来自 LLM 时先回 `llm-label-verify` 抽检，别急着怪模型。judge 侧 v1→v3 严格通过率 50.5%→48.0%，同 prompt 两次跑标签 97% 一致 |

旧 `MaritimEmails_询盘分类.ipynb` 跑出的 `models/bert-inquiry/metrics.json` 是 acc=0.167 / macro-F1=0.062，
低于 dev/test 上多数类的占比——就是上面第 2/3 条的典型形态，别拿它当基线。

## 3. 显存 / 环境

- **A10 上 vLLM 常驻 21GB**（`../llm-label-verify/scripts/start_vllm.sh`），训练前先
  `./../llm-label-verify/scripts/start_vllm.sh --stop`，否则 CUDA OOM。`train_bert.py` 启动时会打印剩余显存并提示。
- 权重源：`HF_HOME=/mnt/workspace/work_dir/data/.cache/huggingface`，命中缓存自动 `local_files_only`。
  同目录下的 `data/bert-base-uncased/` 只有 `mindspore.ckpt`，**不能**给 transformers 用；
  直连 HF 会走 `hf-mirror.com`，偶发 429 退避重试（离线加载即绕过）。
- `transformers` 5.x 用 `dtype=`，4.x 用 `torch_dtype=`。脚本不做这个参数传递：权重按 fp32 载入，
  精度交给 `torch.autocast`，两个版本都能跑。
- `pandas` 3.x：`df.groupby("primary", group_keys=False).apply(...)` 会把分组列吞掉（KeyError: 'primary'）。
  `load_split()` 改成逐组 `sample()` 再 `concat`。
- `sklearn` 没装，指标全部在 `common.prf_report()` 里手算，不要 import sklearn。

## 4. 指标口径

- `llm_labels` 是多标签（60,600/125,368 行有两个）。**primary 模式**只学主标签（`|` 第一段），
  副标签信息被丢弃；要保副标签用 `prepare_data.py --label-mode multilabel`，此时
  `exact_match` 变成 subset accuracy（两套标签完全一致），另看 macro-F1。
- primary 模式别用 macro 指标下结论：`other` 是"无法归类"垃圾桶（本语料占 3.7% 去重后），
  会拉低 macro-F1。正式对比时把 `other` 单独列出，或直接 `--drop-labels noise,error,other` 重跑一版。
- 多标签的次类命中率要看 `eval_*.json` 的 `confusions`（primary 模式按主标签对齐），
  光看 accuracy 会漏掉"主类对、副类全丢"的情况。

## 5. 数据与产物卫生

- 标签列名回退顺序 `llm_labels → labels → rule_labels`（`common.resolve_label_col`），
  找不到会直接退出，不会静默用错列。
- 别用 Excel 打开/保存 `train.csv`：引号与空白会被改，去重键（NFKC+折叠空白）就对不上了。
- 换标签源就换 `--tag`（`prepare_data.py --tag v1rule` → `data_v1rule/`），两版数据并排留着对比，
  不要覆盖 `data/`。
- 每次训练一个新 `--run-name`；`runs/<name>/model/` 只存 best checkpoint，历史指标在同级 json 里。
