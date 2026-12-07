#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用"模型 vs 标签分歧 + LLM-as-judge 仲裁"修标签，为下一轮训练准备数据。

注意：第三方 gold 复核已从本 skill 的主流程移除，这个脚本是**流水线外的可选工具**，
只在确实要回写源标签时手动调用（依赖 `llm-label-verify/scripts/eval_verify.py`）。

思路：模型（便宜）与训练标签（llm_labels）不一致的行，是最可能标错的地方；
把这批行交给 llm-label-verify 的 judge 出第三方 gold，再把 gold 回写进源 CSV。

用法（三步）:
    ./relabel_with_judge.py --export --run full --split train
        -> reports/<run>_<split>_disagree.csv   （rule_labels 列放模型预测，供 judge 审查）
    ../llm-label-verify/scripts/eval_verify.py --input <上面的csv> --n <行数> --tag fixtrain
        -> out/llm_verify/eval_fixtrain_<n>.csv （含 gold_labels）
    ./relabel_with_judge.py --apply --judge ../../../out/llm_verify/eval_fixtrain_<n>.csv
        -> out/llm_verify/verified_v3_judge.csv  （judge gold 覆盖 llm_labels，保留原列溯源）

之后：
    ./prepare_data.py --input ../../../out/llm_verify/verified_v3_judge.csv --tag judge
    ./train_bert.py --data-dir ../../../out/text_classify/data_judge --run-name full_v2 --epochs 3

只改被判到行的标签；按归一化句子匹配，所以同一句话在源 CSV 的所有副本一起改（与
prepare_data 的去重口径一致）。切分归属不受影响（同一 group + 同一 seed -> 同一 split）。
"""
import argparse, glob, os, sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_errors import attach_source
from common import (DEF_DATA, DEF_INPUT, DEF_OUT, find_run, load_spec, norm_text, read_json,
                    resolve_label_col)
from predict_bert import predict_rows
from train_bert import HF_ENV, load_kwargs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", action="store_true", help="导出模型与标签不一致的行给 judge")
    ap.add_argument("--apply", action="store_true", help="把 judge gold 回写进源 CSV")
    ap.add_argument("--run", default="full")
    ap.add_argument("--split", default="train", choices=["train", "dev", "test"])
    ap.add_argument("--data-dir", default=DEF_DATA)
    ap.add_argument("--source", default=DEF_INPUT)
    ap.add_argument("--out", default=None, help="导出路径，默认 reports/<run>_<split>_disagree.csv")
    ap.add_argument("--judge", default=None, help="apply 模式：judge 明细 CSV 或 glob")
    ap.add_argument("--dest", default=None, help="回写目标 CSV，默认源文件同目录 verified_v3_judge.csv")
    ap.add_argument("--max-rows", type=int, default=0, help="导出上限，0=全部；>0 时按分型分层抽样")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.export == args.apply:
        raise SystemExit("二选一：--export 或 --apply")
    for key, value in HF_ENV.items():
        os.environ.setdefault(key, value)
    if args.export:
        export(args)
    else:
        apply_judge(args)


def export(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from collections import Counter

    model_dir = find_run(args.run)
    spec = load_spec(model_dir)
    labels, mode = spec["labels"], spec["mode"]
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    df = pd.read_csv(os.path.join(args.data_dir, f"{args.split}.csv"))
    df["tn"] = df["text"].map(norm_text)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).to(device).eval()
    res = pd.DataFrame(predict_rows(model, tok, df["text"].tolist(), labels, mode, spec["max_len"], device,
                                    3, spec.get("threshold", 0.5), args.batch_size))
    df = pd.concat([df.drop(columns=["text"]), res], axis=1)
    attach_source(df, args.source)
    dis = df[df["label"] != df["primary"]].copy()
    dis["stratum"] = "model_vs_label_disagree"
    dis["sentence"] = dis["text"]
    dis["rule_labels"] = dis["label"]
    dis["llm_labels"] = dis["llm_labels"].fillna(dis["labels"])
    cols = [c for c in ("thread_id", "msg_idx", "role", "sentence", "rule_labels", "llm_labels",
                        "stratum", "confidence", "margin", "primary", "jaccard") if c in dis.columns]
    if args.max_rows and len(dis) > args.max_rows:
        dis = (dis.groupby("primary", group_keys=False)
                  .apply(lambda g: g.sample(max(1, int(args.max_rows * len(g) / len(dis))), random_state=args.seed),
                         include_groups=False)
                  .reset_index())
    out = args.out or os.path.join(DEF_OUT, "reports", f"{args.run}_{args.split}_disagree.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    dis[cols].to_csv(out, index=False)
    top = Counter(zip(dis["primary"], dis["label"])).most_common(8)   # ((gold, pred), n)
    print(f"{args.split}: {len(df):,} 行，模型与标签不一致 {len(dis):,}（{len(dis)/len(df):.2%}）")
    print("分歧 Top:", ", ".join(f"{a}→{b}({n})" for (a, b), n in top))
    print(f"导出: {out}")
    print(f"下一步: ../llm-label-verify/scripts/eval_verify.py --input {out} --n {len(dis)} --tag fix{args.split}")


def apply_judge(args):
    if not args.judge:
        raise SystemExit("--apply 需要 --judge <eval_*.csv>")
    paths = []
    for pat in [p.strip() for p in args.judge.split(",")]:
        paths += sorted(glob.glob(pat)) if any(ch in pat for ch in "*?[") else [pat]
    frames = []
    for path in paths:
        j = pd.read_csv(path)
        if "gold_labels" not in j.columns:
            print(f"[skip] {path} 没有 gold_labels 列")
            continue
        frames.append((os.path.basename(path), j))
    if not frames:
        raise SystemExit("没有可用的 judge 明细")

    src = pd.read_csv(args.source)
    label_col = resolve_label_col(src.columns, "llm_labels")
    text_col = "sentence" if "sentence" in src.columns else "text"
    src["tn"] = src[text_col].map(norm_text)
    if label_col not in src.columns:
        src[label_col] = src["labels"]
    src["label_source"] = "orig"
    src[f"{label_col}_orig"] = src[label_col]

    label_map_path = os.path.join(args.data_dir, "label_map.json")
    valid_labels = set(read_json(label_map_path)["labels"]) if os.path.exists(label_map_path) else set()

    changed_rows = {}
    stats = {"judged": 0, "gold_empty": 0, "gold_unknown": 0, "same": 0, "fix": 0}
    for name, j in frames:
        j = j.dropna(subset=["gold_labels"]).copy()
        j["tn"] = j["sentence"].map(norm_text)
        stats["judged"] += len(j)
        for _, r in j.iterrows():
            gold = [g.strip().lower() for g in str(r["gold_labels"]).split("|") if g.strip()]
            if not gold:
                stats["gold_empty"] += 1
                continue
            if valid_labels and any(g not in valid_labels for g in gold):
                stats["gold_unknown"] += 1
                continue
            cur = [c.strip().lower() for c in str(r.get("llm_labels", "")).split("|") if c.strip()]
            key = r["tn"]
            if cur == gold:
                stats["same"] += 1
                continue
            prev = changed_rows.get(key)
            if prev and prev[0] != gold:
                continue                      # 同一句被不同 judge 文件判成两套标签时保留先来的，保证可复现
            changed_rows[key] = (gold, name)
            stats["fix"] += 1

    new = src["tn"].map(lambda t: changed_rows.get(t, (None, None))[0])
    hit = new.notna()
    src["label_source"] = ["judge_fix" if h else "orig" for h in hit]
    src[label_col] = [("|".join(g) if g else old) for g, old in zip(new, src[f"{label_col}_orig"])]

    dest = args.dest or os.path.join(os.path.dirname(args.source), "verified_v3_judge.csv")
    src.drop(columns=["tn"]).to_csv(dest, index=False)
    print("judge 明细:", ", ".join(name for name, _ in frames))
    print(f"审查行 {stats['judged']:,} | gold 与标签相同 {stats['same']:,} | 需改写 {stats['fix']:,} | "
          f"gold 为空/未知标签 {stats['gold_empty'] + stats['gold_unknown']:,}")
    print(f"源 CSV 命中行 {int(hit.sum()):,}/{len(src):,}（按句子匹配，含重复副本）")
    print("改写 Top:", top_changes(src, label_col))
    print(f"已写出: {dest}")
    print("下一步: ./prepare_data.py --input", dest, "--tag judge && "
          "./train_bert.py --data-dir", DEF_DATA + "_judge", "--run-name full_v2 --epochs 3")


def top_changes(src, label_col):
    from collections import Counter
    fix = src[src["label_source"] == "judge_fix"]
    if fix.empty:
        return "-"
    c = Counter((str(o).split("|")[0].strip().lower(), str(n).split("|")[0].strip().lower())
                for o, n in zip(fix[f"{label_col}_orig"], fix[label_col]))
    return ", ".join(f"{a}→{b}({n})" for (a, b), n in c.most_common(6))


if __name__ == "__main__":
    main()
