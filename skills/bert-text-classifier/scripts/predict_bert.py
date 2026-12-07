#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用训练好的分类器推理：命令行单句 / CSV 批量。

用法:
    ./predict_bert.py --model smoke --text "Could you confirm the demurrage rate and the loading window?"
    ./predict_bert.py --model full --text "..." --text "..." --topk 3
    ./predict_bert.py --model full --input out/test.csv --text-col sentence --out out/preds.csv

输出形如 `rate_quote:0.71|schedule_availability:0.18|other:0.05`。
max_len / mode / 标签表都从 runs/<run>/model/label_map.json 读，与训练、评测同一份口径。
"""
import argparse, os, sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DEF_TEXT_COL, find_run, load_spec, read_json
from eval_bert import latest_run
from train_bert import HF_ENV, load_kwargs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="run 名或模型目录；缺省取项目 runs/ 下最新")
    ap.add_argument("--project", default=None, help="项目名；缺省扫全部 <project>/runs 取最新")
    ap.add_argument("--text", action="append", default=[], help="可重复；与 --input 二选一")
    ap.add_argument("--input", default=None, help="批量推理的 CSV")
    ap.add_argument("--text-col", default=DEF_TEXT_COL)
    ap.add_argument("--out", default=None, help="批量结果 CSV；缺省只打印前 20 行")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    for key, value in HF_ENV.items():
        os.environ.setdefault(key, value)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = find_run(args.model or latest_run(args.project), args.project)
    spec = load_spec(model_dir)
    labels, mode = spec["labels"], spec.get("mode", "primary")
    max_len = args.max_len or spec.get("max_len", 64)
    threshold = spec.get("threshold", 0.5)
    device = torch.device(args.device) if args.device != "auto" else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).to(device).eval()

    if args.input:
        df = pd.read_csv(args.input)
        col = args.text_col if args.text_col in df.columns else "text"
        texts = df[col].astype(str).tolist()
    elif args.text:
        texts = args.text
    else:
        raise SystemExit("给 --text 或 --input 其中之一")

    rows = predict_rows(model, tok, texts, labels, mode, max_len, device,
                        args.topk, threshold, args.batch_size)

    out = pd.DataFrame(rows)
    for _, r in out.head(20 if not args.out else 0).iterrows():
        print(f"{r['label']}\n  {r['text'][:120]}\n  -> {r['probs']}")
    if args.input:
        base = pd.read_csv(args.input)
        merged = pd.concat([base.reset_index(drop=True), out[["label", "probs"]]], axis=1)
        dest = args.out or os.path.splitext(args.input)[0] + "_preds.csv"
        merged.to_csv(dest, index=False)
        print(f"\n{len(merged):,} 行已写出: {dest}")
    elif args.out:
        out.to_csv(args.out, index=False)
        print(f"\n{len(out):,} 行已写出: {args.out}")


def predict_rows(model, tok, texts, labels, mode, max_len, device, topk=3, threshold=0.5, batch_size=64):
    """批量推理 -> [{text,label,probs,confidence,margin,top:<label,prob>...}]，eval/分析脚本共用。"""
    import torch
    rows = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            enc = tok(chunk, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            n_tok = (enc["attention_mask"] == 1).sum(1)
            logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
            prob = (torch.softmax(logits, -1) if mode == "primary" else torch.sigmoid(logits)).cpu()
            for i, text in enumerate(chunk):
                scores = prob[i]
                pairs = sorted(((labels[j], scores[j].item()) for j in range(scores.numel())),
                               key=lambda kv: -kv[1])
                if mode == "primary":
                    shown = pairs[:topk]
                else:
                    shown = [p for p in pairs if p[1] >= threshold][:topk] or pairs[:1]
                rows.append({"text": text,
                             "label": "|".join(l for l, _ in shown) if mode != "primary" else shown[0][0],
                             "probs": "|".join(f"{l}:{p:.4f}" for l, p in shown),
                             "confidence": round(shown[0][1], 4),
                             "margin": round(shown[0][1] - (shown[1][1] if len(shown) > 1 else 0.0), 4),
                             "n_tokens": int(n_tok[i]),
                             "truncated": bool(n_tok[i] >= max_len - 1)})
    return rows


if __name__ == "__main__":
    main()
