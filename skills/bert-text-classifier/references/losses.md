# Loss 构建方式（ce / bce / soft-ce / rlcd）

实现都在 `scripts/losses.py`，训练用 `train_bert.py --loss {ce,bce,soft-ce,rlcd}` 选择。
不传 `--loss` 时按 mode 自动：`primary→ce`、`multilabel→bce`，**默认路径数值与历史完全一致**
（`ce` 就是 `nn.CrossEntropyLoss(weight=...)`，已用张量对拍验证）。

参考来源：soft-ce / rlcd 取自 [NandhaKishorM/laya](https://github.com/NandhaKishorM/laya) 的
`laya/train.py`（`soft_ce_loss` / `rlcd_loss`）与 `laya/common.py::proper_reward`，
针对"单句 + 固定标签集"改了三处，读 laya 源码时注意对不上是正常的：

1. laya 的 option mask 恒为全 1（我们不是多选题版式，所有候选标签都参与 softmax）。
2. `qtype` 分支去掉，RPS 改由 `--w-rps` 控制（只有有序标签才开）。
3. advantage 按 **组内** std 归一（`adv.std(0)`，GRPO 惯例）；laya 用全局 `adv.std()`。
   这不改变每个样本的梯度方向，只改变不同样本之间的相对权重。

## 一览

| `--loss` | 目标形态 | 模式 | 关键参数 | 什么时候用 |
|---|---|---|---|---|
| `ce` | 类别 id | primary | `--max-class-weight`、`--label-smoothing` | 默认。单标签、标签较干净 |
| `bce` | 多热 0/1 | multilabel | `--max-class-weight`(→pos_weight)、`--label-smoothing` | 一句话多个标签，各维要独立判定 |
| `soft-ce` | **概率分布** [B,K] | primary | `--label-smoothing`、类别权重→RLCE | 手上有 teacher 分布 / 多标注员一致率 / 要蒸馏 |
| `rlcd` | **概率分布** [B,K] | primary | `--rl-samples`、`--sigma-start/end`、`--w-sph`、`--w-rps` | 想直接优化校准度，且目标本来就是软的 |

## 1. CE：加权 + label smoothing

```python
torch.nn.CrossEntropyLoss(weight=class_weight, label_smoothing=eps)   # (logits[B,K], ids[B])
```

- `weight` 由 `common.class_weights()` 按类频算，`--max-class-weight` 封顶（默认 5，`<=0` 关掉）。
- `--label-smoothing` 是**最便宜的校准手段**：目标变成 `(1-ε)·one_hot + ε/K`，
  逼着 logits 别把概率压到 1，实测把 ECE 砍掉一半（见下面实测表），代价 ~0.2pt exact。
- 类别加权和平滑可以叠，但稀有类的 weight 会放大该行梯度，ε 又压制置信度，
  两者同时开时先看逐类 recall 是否塌了。

## 2. BCE：多标签各维独立

```python
torch.nn.BCEWithLogitsLoss(pos_weight=class_weight)                   # (logits[B,K], 多热[B,K])
```

- 多标签**不要**softmax + CE：那会强制"各类互斥、概率和为 1"，副标签直接被抹掉。
- 判阈值默认 0.5（`--threshold` 写进 label_map，eval 自动读）；稀有类召回低就降到 0.35。
- `--label-smoothing` 在这里按全局正例率摊回去（`y·(1-ε) + ε·mean(y)`），
  因为多标签没有"K 个选项均分"这个自然先验。
- `exact_match` 在多标签下是 subset accuracy，天然低一个量级，**别和 primary 模式横比**。

## 3. soft-CE：对任意目标分布的交叉熵

```python
logp = torch.log_softmax(logits.float(), -1)
loss = -(target * logp).sum(-1).mean()          # target 行内和为 1
```

- `target` 是 one-hot 时它**恒等于 CE**（实测差 <0.2pt，属 run 间噪声），所以它的价值只在真软目标：
  teacher 的 token 概率、多个标注员/多个 prompt 的经验分布、LLM-as-judge 的一致率。
- 传 `weight` 时变成 **RLCE 的相对损失**（ICLR 2024：`Σw_y·L_y / Σw_y`，按目标质量加权），
  比"直接乘 CE"温和——稀有类不会因为一个大权重就把整个 batch 的 loss 顶起来。
- 软目标下 CE 的准确率上限来自目标质量本身（`--compare-col` 那次实测：标签体系才是天花板），
  所以先把目标分布做干净，再来调 loss。

## 4. RLCD：严格 proper scoring rule 的策略梯度

Laya 的 RLCD，按 README 的原话是 "trained with reinforcement learning against strictly proper
scoring rules"——**用严格 proper scoring rule 当奖励做强化学习**，仓库里没有展开这个缩写。
文献里还有别家用 RLCD 指完全不同的方法，读别人代码时先认 reward 的定义而不是缩写。
它的要点是把"模型报告出来的概率分布"本身当成被优化的对象，而不是只优化 argmax：

```python
base  = logits.detach()
noise = randn(S, B, K) * sigma; noise -= noise.mean(-1, keepdim=True)   # 零均值，S=--rl-samples
z     = base + noise
r     = proper_reward(softmax(z), target)              # log score + w_sph·spherical (- w_rps·RPS)
adv   = (r - r.mean(0)) / (r.std(0) + 1e-6)            # 组内标准化，GRPO 式，不额外学 value
logp  = -((z - logits) ** 2).sum(-1) / (2 * sigma ** 2)
loss  = -(adv * logp).mean() + soft_ce_loss(logits, target)   # 探索项 + 满权重锚定
```

- `proper_reward` 用的是**严格 proper scoring rule**：极大化它 ⇔ 报告分布 = 目标分布，
  所以校准度是被目标函数直接优化的，而不是像 CE 那样只在 argmax 上对齐。
  - log score：`Σ t_k·log p_k`
  - spherical：`Σ t_k·p_k / ‖p‖`（对过度自信惩罚更硬）
  - RPS：`Σ_k (cum_p - cum_t)² / (K-1)`，**只有标签有序（1–5 分、情绪强度）才有意义**，
    所以本项目默认 `--w-rps 0`；类间无序的类别标签集请保持 0。
- `sigma` 按 epoch 线性退火（默认 0.4→0.1）。太小 → 只剩 soft-ce 那半；太大 → loss 抖、前期学不动。
- bf16/fp16 下 `log` 要 clamp（`LOG_FLOOR = -9.21 ≈ ln 1e-4`），否则 -inf 直接把 adv 打没。
- 成本几乎可以忽略：K=8 时 4 次采样只多 ~2% 时间（实测 4.4s → 4.5s / epoch）。K 上百（选择题版式）才会变成"一次 epoch 换一次 ablation"。

## 实测（`simple_chinese_emo`：8 类中文情绪，train 3,155 / test 830，同 seed=42、4 epochs、`hfl/chinese-roberta-wwm-ext`、`max_len 48`）

| run | loss | smoothing | test exact | test macro-F1 | **ECE** | Brier | 平均置信度 |
|---|---|---|---|---|---|---|---|
| `emo_full` | ce | 0 | 0.9012 | **0.8980** | 0.0392 | 0.1556 | 0.940 |
| `emo_softce` | soft-ce | 0 | **0.9024** | **0.8990** | 0.0437 | 0.1559 | 0.941 |
| `emo_ce_sm` | ce | 0.05 | 0.8988 | 0.8953 | **0.0196** | 0.1538 | 0.905 |
| `emo_softce_sm` | soft-ce | 0.1 | 0.9012 | 0.8975 | 0.0458 | 0.1578 | 0.867 |
| `emo_rlcd` | rlcd | 0 | 0.8940 | 0.8903 | 0.0623 | 0.1700 | 0.956 |
| `emo_rlcd_sm` | rlcd | 0.1 | 0.9012 | 0.8985 | 0.0590 | **0.1513** | 0.865 |
| `emo_bce` | bce（multilabel） | — | 0.8602† | 0.8913 | 0.0276 | 0.1859 | 0.947 |

† `emo_bce` 用 `--label-mode multilabel` 训练（同一份 train/test 切分，`--data-dir data_ml`），
所以 `exact` 是 **subset accuracy**：金标每句只有 1 个标签，而 BCE 会同时 fire 多个类
（如 `平静` support 132 / pred 158），一行多 fire 就整行判错。它和前六行的 primary accuracy
不同量纲，**只和同列的 macro-F1 / ECE / Brier 比**，别看 exact 断定"BCE 差了 4 个点"。

读出来的结论（**全部只用人工标注这一列硬标签，`soft-ce`/`rlcd` 的目标是 one-hot 或平滑 one-hot；
`emo_bce` 是同一批硬标签换多标签头**）：

- `soft-ce` ≈ `ce`，和"one-hot 时两者恒等"的理论一致——**没软目标就别为此换 loss**。
- 要校准：先上 `--label-smoothing 0.05`，ECE 0.0392 → 0.0196（减半），只掉 0.24pt exact。
- **硬标签上 RLCD 是净亏**：exact −0.7pt、ECE 反而更差、且更过度自信（0.956 vs 命中 0.894）。
  它的探索项在"目标就是 one-hot"时没有可挖掘的信息，只引入方差。
- 目标一软（0.1）RLCD 就把准确率追平 CE，并拿到全场最好 Brier（0.1513）——
  但 ECE 仍不如 `ce+0.05`。**要真发挥 RLCD，得喂 teacher 的真实分布，而不是 smoothing 造出来的。**
- Laya 自己的结论同向：`docs/finetune.md` 的 typed-decisions 表里 `soft-ce` acc 0.790 > `rlcd` 0.7715（ECE 0.150 vs 0.157），
  他们在 issue #741 里明确写了"额外的 RL 项在该 split 上没测出收益"。
- `bce` 只在**真有多标签需求**时才换：单标签数据上 macro-F1 与 CE 相当（0.8913 vs 0.8980），
  但丢了"每句恰好一个类"的先验，Brier 明显更差（0.1859 vs 0.1556），且推理要自己定阈值
  （默认 0.5）而非 argmax。**不要为了"试试 BCE"把单标签数据集改成 multilabel。**

## 要把真软目标接进来

现在 `train_bert.py` 的 `targets()` 只产 one-hot，`soft-ce`/`rlcd` 因此只吃到平滑分布。
接 teacher 概率只需两步（`losses.soft_target` 已经支持 2-D 输入，`make_loss` 不用改）：

```python
# 1) 数据侧：train.csv 增加 probs 列，值是 JSON 的 [B,K]，或 "开心:0.82|平静:0.18"
# 2) targets() 里 primary 分支改成返回概率矩阵（soft-ce/rlcd 用），CE 分支保持返回 id
def targets(df, label2id, mode):
    if mode == "primary":
        return parse_probs(df["probs"]) if "probs" in df.columns else [label2id[l] for l in df["primary"]]
    ...
```

配套的 `make_loader` 会把 long / float 目标都按原 dtype 送进 batch，`losses.soft_target` 两路都认。
软目标来源按优先级：多个标注员/多 seed 的经验频率 > teacher 的 token logprob > 多 prompt 自一致率。

## 一行就能加、但本 skill 没实现的

```python
# Focal：压掉易分样本，稀有类召回低时试（γ=2 起）
ce = torch.nn.functional.cross_entropy(logits, y, reduction="none", weight=w)
loss = (((1 - ce.detach().exp()) ** 2) * ce).mean()

# Bootstrap：抗标签噪声（硬标签 0.9 + 自身预测 0.1），噪声标签比 ~10% 以上才划算
loss = (0.9 * L(logits, y) + 0.1 * L(logits, y_hat)).mean()   # y_hat 用 argmax(logits).detach()
```

- Focal 与类别加权**二选一**，都开会把稀有类的假阳性顶起来。
- Bootstrap / self-distillation 直接改的是"标签可信度"这一层，本 skill 的口径是
  把这类问题交回 `text-label-analysis`（改标签定义）和 `llm-label-verify`（改 prompt），
  不在 loss 里悄悄替标签做主。

## 选型顺序（先便宜的后贵的）

1. `ce`（默认）+ `--max-class-weight 5` → 拿 baseline，先确认打过 majority 基线。
2. 置信度不可信（要拒识 / 阈值 / 排序打分）→ 加 `--label-smoothing 0.05`，看 `eval_<split>.html` 的 ECE 卡。
3. 有 teacher 分布 / 多标注一致率 → 接上面的 probs 列，用 `soft-ce`。
4. 接了真软目标还想再抠校准 → `rlcd`（`--rl-samples 4 --sigma-start 0.4 --sigma-end 0.1`），
   有序标签集再给 `--w-rps 1`。
5. 稀有类死活学不会 → 先回 `prepare_data.py --min-class-count` / 剔 `noise,other`，再考虑 focal，最后才动 loss。

换 loss 时**必须同时看 accuracy 和 ECE**：只看准确率会得出"RLCD 没用"的错误结论，
只看 ECE 会忽略过度自信；两个数一起摆才是公平对照。`eval_bert.py` 已把 ECE/Brier/可靠性分箱写进
`eval_<split>.json` 与 HTML 的"校准"区块。
