#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分类 loss 的几种构造方式：ce / bce / soft-ce / rlcd。

`train_bert.py --loss` 读这里；不带 `--loss` 时按 mode 自动选（primary→ce，multilabel→bce），
数值与历史行为一致。soft-ce / rlcd 照搬 NandhaKishorM/laya 的 `laya/train.py`
（`soft_ce_loss` / `rlcd_loss`）与 `laya/common.py::proper_reward`，针对"单句 + 固定标签集"简化：
laya 的 option mask 在这里恒为全 1，qtype 分支去掉，RPS 项交给 `--w-rps`（有序标签才开）。

    loss_fn(logits, y, epoch) -> 标量。epoch 从 1 起，只有 rlcd 用它做噪声退火。
"""
import torch
import torch.nn as nn

LOSSES = ("ce", "bce", "soft-ce", "rlcd")
LOG_FLOOR = -9.21          # ≈ ln(1e-4)：bf16/fp16 下 log 的下界，防 -inf（laya 同值）


def soft_target(y, n_cls: int, smoothing: float = 0.0) -> torch.Tensor:
    """类别 id / 多热行 -> [B,K] 概率目标；smoothing 把质量均摊（one-hot 的软化）。"""
    t = torch.nn.functional.one_hot(y, n_cls).float() if y.dim() == 1 else y.float()
    t = t / t.sum(-1, keepdim=True).clamp_min(1e-9)
    return (1 - smoothing) * t + smoothing / n_cls if smoothing else t


def proper_reward(p, target, w_sph: float = 0.75, w_rps: float = 0.0, log_floor: float = LOG_FLOOR):
    """严格 proper scoring rule 当奖励：log score + spherical score（+ 有序标签才加的 RPS）。

    极大化这几项等价于让报告分布逼近目标分布，所以"校准度"是被训练目标直接优化的，
    不像 CE 只在 argmax 上对齐。p: [.., K] 概率，target: [B, K] 概率。
    """
    logp = torch.log(p.clamp_min(1e-12)).clamp_min(log_floor)
    r = (target * logp).sum(-1) + w_sph * (target * p).sum(-1) / p.norm(dim=-1).clamp_min(1e-9)
    if w_rps:                                   # ranked probability score：累计分布差，有序标签才有意义
        k = max(p.shape[-1], 2)
        r = r - w_rps * ((p.cumsum(-1) - target.cumsum(-1)) ** 2).sum(-1) / (k - 1)
    return r


def soft_ce_loss(logits, target, weight=None) -> torch.Tensor:
    """对任意目标分布的交叉熵。target 为 one-hot 时恒等于 CE；带 weight 即 RLCE 的相对损失
    （加权平均 sum(w_y·L_y)/sum(w_y)），类不平衡下比直接乘 CE 温和。"""
    per = -(target * torch.log_softmax(logits.float(), -1)).sum(-1)
    if weight is None:
        return per.mean()
    rw = (target * weight).sum(-1) / target.sum(-1).clamp_min(1e-9)
    return (rw * per).sum() / rw.sum().clamp_min(1e-9)


def sigma_at(epoch: int, epochs: int, start: float, end: float) -> float:
    """探索噪声按 epoch 线性退火；epochs=1 时直接取 start。"""
    return start if epochs <= 1 else start + (end - start) * ((epoch - 1) / (epochs - 1))


def rlcd_loss(logits, target, sigma: float, samples: int = 4, w_sph: float = 0.75,
              w_rps: float = 0.0, weight=None) -> torch.Tensor:
    """GRPO 式策略梯度项 + 满权重 soft-CE 锚定项。

    对 detach 后的 logits 加 `samples` 份零均值高斯噪声（σ=`sigma`），每份按 `proper_reward`
    打分，组内标准化成 advantage，再乘采样噪声的对数密度（score function）反传；soft-CE 保底
    让梯度不至于一开始就全靠噪声。σ 太小 → 退化回 soft-ce，太大 → loss 抖且学不动。
    """
    base = logits.detach().float()
    noise = torch.randn(samples, *logits.shape, device=logits.device, dtype=torch.float32) * sigma
    noise = noise - noise.mean(-1, keepdim=True)                    # 零均值：只挪分布，不改整体尺度
    z = base + noise
    adv = proper_reward(torch.softmax(z, -1), target.unsqueeze(0) if target.dim() == 1 else target,
                        w_sph, w_rps)
    with torch.no_grad():
        adv = adv - adv.mean(0, keepdim=True)
        adv = adv / (adv.std(0, keepdim=True) + 1e-6)
        logp = -((z - logits.float()) ** 2).sum(-1) / (2 * sigma ** 2)
    return -(adv * logp).mean() + soft_ce_loss(logits, target, weight)


def make_loss(kind, mode, weight=None, smoothing: float = 0.0, epochs: int = 1,
              samples: int = 4, sigma_start: float = 0.4, sigma_end: float = 0.1,
              w_sph: float = 0.75, w_rps: float = 0.0):
    """装出 `loss_fn(logits, y, epoch)`；kind=None 时按 mode 取默认（primary→ce / multilabel→bce）。"""
    kind = kind or ("ce" if mode == "primary" else "bce")
    if kind not in LOSSES:
        raise SystemExit(f"--loss 只支持 {LOSSES}，收到 {kind}")
    if kind == "ce":
        if mode != "primary":
            raise SystemExit("--loss ce 只适用于 primary 模式（multilabel 请用 bce）")
        fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=smoothing)
        return lambda logits, y, epoch: fn(logits, y)
    if kind == "bce":
        if mode != "multilabel":
            raise SystemExit("--loss bce 只适用于 multilabel 模式（primary 请用 ce/soft-ce/rlcd）")
        fn = nn.BCEWithLogitsLoss(pos_weight=weight)
        def bce(logits, y, epoch):
            return fn(logits, y * (1 - smoothing) + smoothing * y.mean() if smoothing else y)
        return bce
    if mode != "primary":
        raise SystemExit(f"--loss {kind} 需要概率单纯形，只支持 primary 模式；multilabel 各维独立，用 bce")
    if kind == "soft-ce":
        return lambda logits, y, epoch: soft_ce_loss(logits, soft_target(y, logits.shape[-1], smoothing), weight)
    def rlcd(logits, y, epoch):
        t = soft_target(y, logits.shape[-1], smoothing)
        return rlcd_loss(logits, t, sigma_at(epoch, epochs, sigma_start, sigma_end),
                         samples, w_sph, w_rps, weight)
    return rlcd
