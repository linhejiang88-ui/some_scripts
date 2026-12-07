#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在 prepare_data.py 的切分上微调 BERT 分类器（primary 单标签 / multilabel 多标签）。

用法:
    ./train_bert.py --run-name smoke --per-class-limit 120 --epochs 1 --device cpu   # 冒烟
    ./train_bert.py --run-name full --epochs 3                                        # 全量
    ./train_bert.py --model distilbert-base-uncased --max-len 96 --run-name distil
    ^ 不传 --model/--max-len 时按 label_map 的 base_model/language 自动兜底，再按 CJK 占比现场检测
      （中文 → hfl/chinese-roberta-wwm-ext + max_len 48），显式传入即可覆盖。

产物（默认 ../../../out/text_classify/runs/<run-name>/）:
    model/          权重 + tokenizer + label_map.json（eval/predict 用 --model <run-name> 即可）
    metrics.json    best 指标（含 majority 基线）、耗时、吞吐
    history.json    每 epoch 的 loss / exact / macro-F1
    config.json     本次超参与数据来源，评测时自动读取

三个刻意的设计：
  1. 动态 padding（批内最长）而不是 padding="max_length" —— 同显存下快 2-4 倍。
  2. 类别权重封顶 --max-class-weight（默认 5）—— 纯逆频率会出现 20x+ 权重，训练直接崩。
  3. 按 dev macro-F1 存 best —— 只看 accuracy 时模型会躺平在多数类上。
"""
import argparse, json, os, sys, time
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (class_weights, pick_device, pick_dtype, prf_report,
                    BASE_MAX_LEN, BASE_MODELS, detect_language, read_json, resolve_data_dir,
                    runs_dir_for, set_seed, to_multi_hot, write_json)
from losses import LOSSES, make_loss

HF_ENV = {"HF_HOME": "/mnt/workspace/work_dir/data/.cache/huggingface",
          "HF_ENDPOINT": "https://hf-mirror.com", "HF_HUB_DISABLE_TELEMETRY": "1",
          "TOKENIZERS_PARALLELISM": "false"}


def load_kwargs(name: str):
    """命中本地缓存就离线加载：hf-mirror 会返回 429，from_pretrained 默认发 HEAD 请求然后退避重试。"""
    if os.path.isdir(name):
        return {"local_files_only": True}
    snapshot = os.path.join(os.environ.get("HF_HOME", ""), "hub", f"models--{name.replace('/', '--')}")
    return {"local_files_only": True} if os.path.isdir(snapshot) else {}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="缺省按 --project/label_map 里的 project 推导")
    ap.add_argument("--project", default=None, help="项目名；产物落 out/text_classify/<project>/runs/<run-name>")
    ap.add_argument("--run-name", default="default", help="产物目录名 runs/<run-name>")
    ap.add_argument("--model", default=None, help="缺省按 label_map.base_model 或 CJK 检测自动选（zh→chinese-roberta）")
    ap.add_argument("--max-len", type=int, default=None, help="缺省 label_map.max_len → 按语言推定（zh 48 / en 64）")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-batch-size", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--max-class-weight", type=float, default=5.0, help="<=0 表示不做类别加权")
    ap.add_argument("--loss", default=None, choices=list(LOSSES),
                    help="缺省按 mode 自动：primary→ce / multilabel→bce；soft-ce/rlcd 见 ../references/losses.md")
    ap.add_argument("--label-smoothing", type=float, default=0.0, help="ce/bce/soft-ce/rlcd 通用的目标软化")
    ap.add_argument("--rl-samples", type=int, default=4, help="rlcd：每条采几份加噪 logits 算 advantage")
    ap.add_argument("--sigma-start", type=float, default=0.4, help="rlcd：探索噪声初始幅度（按 epoch 退火）")
    ap.add_argument("--sigma-end", type=float, default=0.1, help="rlcd：探索噪声末期幅度")
    ap.add_argument("--w-sph", type=float, default=0.75, help="rlcd：spherical score 在 reward 里的权重")
    ap.add_argument("--w-rps", type=float, default=0.0, help="rlcd：ranked probability score 权重，标签有序才设 >0")
    ap.add_argument("--threshold", type=float, default=0.5, help="multilabel 判定阈值")
    ap.add_argument("--limit", type=int, default=None, help="训练集随机上限（冒烟用）")
    ap.add_argument("--per-class-limit", type=int, default=None, help="每个主标签最多保留 N 条（均衡冒烟）")
    ap.add_argument("--dev-limit", type=int, default=3000)
    ap.add_argument("--device", default="auto", help="auto/cuda/cpu/mps")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp32", "bf16", "fp16"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=0, help="数据已在内存里，0 通常更快")
    ap.add_argument("--out-root", default=None, help="覆盖 runs 根目录；默认 <out>/<project>/runs")
    return ap.parse_args()


def setup(args):
    """先设 HF 缓存环境变量再 import torch；设备/dtype/label_map/产物目录装进 ctx。"""
    for key, value in HF_ENV.items():
        os.environ.setdefault(key, value)
    import torch

    set_seed(args.seed)
    if not args.data_dir:
        args.data_dir = resolve_data_dir(args.project)
    meta = read_json(os.path.join(args.data_dir, "label_map.json"))
    args.project = args.project or meta.get("project")
    labels = meta["labels"]
    device = pick_device(args.device)
    ctx = SimpleNamespace(meta=meta, labels=labels, mode=meta.get("mode", "primary"), device=device,
                          label2id={l: i for i, l in enumerate(labels)}, dtype=pick_dtype(args.dtype, device),
                          project=args.project or "default",
                          run_dir=os.path.join(args.out_root or runs_dir_for(args.project), args.run_name))
    os.makedirs(ctx.run_dir, exist_ok=True)
    print(f"project={ctx.project} device={device} dtype={ctx.dtype} mode={ctx.mode} "
          f"classes={len(labels)} run={ctx.run_dir}")
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        print(f"GPU free={free/1e9:.1f}GB / total={total/1e9:.1f}GB"
              + ("  （显存吃紧，先关 vLLM：../llm-label-verify/scripts/start_vllm.sh --stop）" if free < 4e9 else ""))
    return ctx


def load_data(args, ctx):
    """读 train/dev，套 --per-class-limit / --limit / --dev-limit。"""
    ctx.train_df = load_split(args.data_dir, "train", ctx.label2id, ctx.mode,
                              args.per_class_limit, args.limit, args.seed)
    ctx.dev_df = load_split(args.data_dir, "dev", ctx.label2id, ctx.mode, None, args.dev_limit, args.seed)
    if ctx.train_df.empty:
        raise SystemExit("训练集为空：检查 --per-class-limit/--limit 与 label_map 是否匹配")
    print(f"train={len(ctx.train_df):,} dev={len(ctx.dev_df):,} | train 分布 "
          f"{Counter(ctx.train_df['primary']).most_common(3)}")


def tokenize(args, ctx):
    """加载 tokenizer（本地缓存优先），一次性编码全部句子，padding 留给批内 collate。"""
    from transformers import AutoTokenizer

    ctx.tok = AutoTokenizer.from_pretrained(args.model, **load_kwargs(args.model))
    print("tokenizing ...", flush=True)
    t_tok = time.time()
    ctx.train_enc = encode(ctx.train_df["text"].tolist(), ctx.tok, args.max_len)
    ctx.dev_enc = encode(ctx.dev_df["text"].tolist(), ctx.tok, args.max_len)
    print(f"  {len(ctx.train_df) + len(ctx.dev_df):,} 句 / {time.time() - t_tok:.1f}s")


def build_model(args, ctx):
    """数据迭代器 + 模型 + 加权 loss/AdamW/线性 warmup，训练要用的东西全挂到 ctx 上。"""
    import torch
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

    train_y = targets(ctx.train_df, ctx.label2id, ctx.mode)
    dev_y = targets(ctx.dev_df, ctx.label2id, ctx.mode)
    ctx.train_loader = make_loader(ctx.train_enc, train_y, args.batch_size, True, ctx.mode, args.num_workers)
    ctx.dev_loader = make_loader(ctx.dev_enc, dev_y, args.eval_batch_size or args.batch_size * 2, False,
                                 ctx.mode, args.num_workers)

    # 权重按 fp32 加载，混合精度交给 autocast，避免 transformers 4.x/5.x 的 dtype 参数名差异
    ctx.model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(ctx.labels), id2label={i: l for i, l in enumerate(ctx.labels)},
        label2id=ctx.label2id, **load_kwargs(args.model)).to(ctx.device)
    if ctx.mode == "primary":
        counts = Counter(int(t) for t in train_y)
    else:
        counts = Counter(i for row in train_y for i, v in enumerate(row) if v)
    weight = None
    if args.max_class_weight > 0:
        wmap = class_weights({i: counts.get(i, 0) for i in range(len(ctx.labels))}, len(ctx.train_df),
                             args.max_class_weight, ctx.mode)
        weight = torch.tensor([wmap[i] for i in range(len(ctx.labels))], dtype=torch.float32, device=ctx.device)
        print("class weights:", {ctx.labels[i]: round(wmap[i], 2) for i in sorted(wmap, key=lambda x: wmap[x])})
    ctx.loss_fn = make_loss(args.loss, ctx.mode, weight, args.label_smoothing, args.epochs,
                            args.rl_samples, args.sigma_start, args.sigma_end, args.w_sph, args.w_rps)
    print(f"loss: {args.loss or ('ce' if ctx.mode == 'primary' else 'bce')}"
          + (f" smoothing={args.label_smoothing}" if args.label_smoothing else "")
          + (f" samples={args.rl_samples} sigma={args.sigma_start}->{args.sigma_end}"
             f" w_sph={args.w_sph} w_rps={args.w_rps}" if (args.loss or "") == "rlcd" else ""))
    ctx.opt = torch.optim.AdamW(ctx.model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, len(ctx.train_loader)) * args.epochs
    ctx.sched = get_linear_schedule_with_warmup(ctx.opt, int(total_steps * args.warmup_ratio), total_steps)
    use_amp = ctx.device.type == "cuda" and ctx.dtype != torch.float32
    ctx.amp = lambda: torch.autocast(device_type=ctx.device.type, dtype=ctx.dtype, enabled=use_amp)


def train_epoch(args, ctx, epoch):
    """跑一轮 train，返回 (epoch 开始时间, 累计 loss)，供上层算整轮耗时和吞吐。"""
    import torch

    ctx.model.train()
    t0, running = time.time(), 0.0
    for step, (ids, mask, y) in enumerate(ctx.train_loader, 1):
        ids, mask, y = ids.to(ctx.device), mask.to(ctx.device), y.to(ctx.device)
        with ctx.amp():
            loss = ctx.loss_fn(ctx.model(input_ids=ids, attention_mask=mask).logits, y, epoch)
        ctx.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ctx.model.parameters(), 1.0)
        ctx.opt.step(); ctx.sched.step()
        running += loss.item()
        if step % 50 == 0 or step == len(ctx.train_loader):
            rate = step * args.batch_size / max(1e-9, time.time() - t0)
            print(f"  ep{epoch} {step}/{len(ctx.train_loader)} loss={running/step:.4f} "
                  f"{rate:.0f} sent/s ETA {(len(ctx.train_loader)-step)/rate/60:.1f}min", flush=True)
    return t0, running


def save_best(args, ctx):
    """model/ = 权重 + tokenizer + label_map.json，eval/predict 用 --model <run-name> 即可。"""
    model_dir = os.path.join(ctx.run_dir, "model")
    ctx.model.save_pretrained(model_dir)
    ctx.tok.save_pretrained(model_dir)
    write_json(os.path.join(model_dir, "label_map.json"),
               {"labels": ctx.labels, "label2id": ctx.label2id, "mode": ctx.mode, "max_len": args.max_len,
                "threshold": args.threshold, "base_model": args.model, "data_dir": args.data_dir,
                "project": ctx.project,
                "text_col": ctx.meta.get("text_col", "sentence"),
                "label_col": ctx.meta.get("label_col", "llm_labels"),
                "group_col": ctx.meta.get("group_col", "thread_id")})
    print(f"  saved best -> {ctx.run_dir}/model", flush=True)


def fit(args, ctx):
    """逐 epoch 训练，按 dev macro-F1 存 best；返回 (history, best)。"""
    best = {"macro_f1": -1.0}
    history = []
    for epoch in range(1, args.epochs + 1):
        t0, running = train_epoch(args, ctx, epoch)
        golds, preds = evaluate(ctx.model, ctx.dev_loader, ctx.mode, args.threshold, ctx.device, ctx.amp)
        report = prf_report(golds, preds, ctx.labels)
        elapsed = time.time() - t0
        row = {"epoch": epoch, "loss": round(running / max(1, len(ctx.train_loader)), 4),
               "secs": round(elapsed, 1), "sent_per_sec": round(len(ctx.train_df) / max(1e-9, elapsed), 1),
               "exact_match": report["exact_match"], "macro_f1": report["macro_f1"],
               "weighted_f1": report["weighted_f1"], "majority_baseline": report["majority_baseline"]}
        history.append(row)
        print(f"epoch {epoch}: loss={row['loss']} {row['secs']:.0f}s exact={row['exact_match']:.4f} "
              f"macroF1={row['macro_f1']:.4f} (dev majority基线 {report['majority_baseline']:.4f})", flush=True)
        if report["macro_f1"] > best["macro_f1"]:
            best = {**report, "epoch": epoch}
            save_best(args, ctx)
    return history, best


def write_outputs(args, ctx, history, best):
    """落盘 config/history/metrics，exact 没跑赢多数类基线时给出排查提示。"""
    write_json(os.path.join(ctx.run_dir, "config.json"),
               {"model": args.model, "run_name": args.run_name, "mode": ctx.mode, "labels": ctx.labels,
                "n_train": len(ctx.train_df), "n_dev": len(ctx.dev_df), "device": str(ctx.device),
                "dtype": str(ctx.dtype), **vars(args), "project": ctx.project})
    write_json(os.path.join(ctx.run_dir, "history.json"), history)
    write_json(os.path.join(ctx.run_dir, "metrics.json"),
               {"best": best, "history": history, "model": args.model, "mode": ctx.mode, "labels": ctx.labels})
    print("\nbest:", json.dumps({k: best.get(k) for k in ("epoch", "exact_match", "macro_f1", "weighted_f1")}))
    if best["exact_match"] <= best["majority_baseline"]:
        print(f"[warn] exact {best['exact_match']:.4f} 未超过 dev 基线 {best['majority_baseline']:.4f}"
              f"（永远预测 `{best['majority_label']}`）：模型没学到东西，排查见 ../references/pitfalls.md")


def main():
    args = parse_args()
    ctx = setup(args)
    load_data(args, ctx)
    resolve_model(args, ctx)
    tokenize(args, ctx)
    build_model(args, ctx)
    history, best = fit(args, ctx)
    write_outputs(args, ctx, history, best)


def resolve_model(args, ctx):
    """--model/--max-len 缺省时兜底：label_map 建议 > 现场 CJK 检测；显式传参永远优先。"""
    if args.model and args.max_len:
        return
    lang, frac = detect_language(ctx.train_df["text"].tolist())
    if not args.model:
        src = "label_map" if ctx.meta.get("base_model") else f"现场检测 CJK {frac:.0%}"
        args.model = ctx.meta.get("base_model") or BASE_MODELS[lang]
        print(f"底座自动选择: {args.model}（语言 {ctx.meta.get('language') or lang}，依据 {src}；--model 可覆盖）", flush=True)
    if args.max_len is None:
        args.max_len = ctx.meta.get("max_len") or BASE_MAX_LEN[lang]
        print(f"max_len 自动选择: {args.max_len}")


def load_split(data_dir, name, label2id, mode, per_class_limit, limit, seed):
    path = os.path.join(data_dir, f"{name}.csv")
    if not os.path.exists(path):
        raise SystemExit(f"缺少 {path}，先跑 prepare_data.py")
    df = pd.read_csv(path)
    df["label_list"] = df["labels"].map(lambda v: [l for l in str(v).split("|") if l in label2id])
    df = df[df["label_list"].map(len) > 0].reset_index(drop=True)
    if per_class_limit:
        parts = [g.sample(min(len(g), per_class_limit), random_state=seed) for _, g in df.groupby("primary")]
        df = pd.concat(parts).reset_index(drop=True)
    if limit:
        df = df.sample(min(len(df), limit), random_state=seed).reset_index(drop=True)
    return df


def encode(texts, tok, max_len):
    out = tok(texts, truncation=True, max_length=max_len, padding=False)
    return out["input_ids"], out["attention_mask"]


def targets(df, label2id, mode):
    """primary -> 类别 id；multilabel -> 多热 0/1 列表。"""
    if mode == "primary":
        return [label2id[l] for l in df["primary"]]
    return to_multi_hot(df["label_list"].tolist(), label2id)


def make_loader(enc, y, batch_size, shuffle, mode, num_workers):
    """预编码句子 -> map-style Dataset + 批内动态 padding。"""
    import torch
    from torch.utils.data import DataLoader, Dataset

    class PreEncodedDataset(Dataset):
        def __init__(self, input_ids, attention_mask, targets):
            self.ids, self.mask, self.y = input_ids, attention_mask, targets
        def __len__(self):
            return len(self.ids)
        def __getitem__(self, i):
            return self.ids[i], self.mask[i], self.y[i]

    def collate(batch):
        ids = [b[0] for b in batch]
        mask = [b[1] for b in batch]
        width = max(len(x) for x in ids)
        ids = [list(x) + [0] * (width - len(x)) for x in ids]
        mask = [list(x) + [0] * (width - len(x)) for x in mask]
        # 目标是标量 -> 类别 id(long)；是向量 -> 多热/软分布(float32)。软目标(primary 的 [B,K])因此无需改 mode
        target_dtype = torch.long if not isinstance(batch[0][2], (list, tuple)) else torch.float32
        return (torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.long),
                torch.tensor([b[2] for b in batch], dtype=target_dtype))

    ds = PreEncodedDataset(enc[0], enc[1], y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, collate_fn=collate)


def evaluate(model, loader, mode, threshold, device, amp, return_probs=False):
    """返回 (gold_multi_hot, pred_multi_hot)，直接喂给 common.prf_report；
    `return_probs=True` 时额外返回每行的类概率（primary=softmax / multilabel=sigmoid），给校准指标用。"""
    import torch
    model.eval()
    golds, preds = [], []
    probs = []
    with torch.no_grad():
        for ids, mask, y in loader:
            ids, mask = ids.to(device), mask.to(device)
            with amp():
                logits = model(input_ids=ids, attention_mask=mask).logits
            n_rows, n_cls = logits.shape[0], logits.shape[1]
            onehot = np.zeros((n_rows, n_cls), dtype=int)
            if mode == "primary":
                onehot[np.arange(n_rows), logits.argmax(-1).cpu().numpy()] = 1
                preds += onehot.tolist()
                gold = np.zeros((n_rows, n_cls), dtype=int)
                gold[np.arange(n_rows), y.cpu().numpy().astype(int)] = 1
                golds += gold.tolist()
                if return_probs:
                    probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
            else:
                preds += (torch.sigmoid(logits.float()).cpu().numpy() >= threshold).astype(int).tolist()
                golds += y.cpu().numpy().astype(int).tolist()
                if return_probs:
                    probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return (golds, preds, np.concatenate(probs)) if return_probs else (golds, preds)


if __name__ == "__main__":
    main()
