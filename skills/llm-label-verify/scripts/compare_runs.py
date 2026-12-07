#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对比两轮校验 checkpoint（同一批句子、不同 prompt 版本）：总体一致率 / 逐标签 / 主标签迁移。

用法:
    python3 compare_runs.py                              # 自动取最新两轮（本轮 vs 上一轮）
    python3 compare_runs.py --old checkpoint_v1.jsonl --new checkpoint_v3.jsonl
"""
import argparse, glob, json, os
from collections import Counter

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OUT_DIR = os.environ.get("VERIFY_OUT", os.path.join(REPO, "out", "llm_verify"))
DEF_SENTENCES = os.path.join(REPO, "out", "sentences_labeled.csv")


def resolve(path):
    return path if os.path.exists(path) else os.path.join(OUT_DIR, path)


def load(path):
    rec = {}
    for line in open(resolve(path)):
        r = json.loads(line)
        rec[int(r["row_id"])] = str(r["llm_labels"]).split("|")
    return rec


def primary(lst):
    return lst[0] if lst and lst[0] else "other"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", default=None)
    ap.add_argument("--new", default=None)
    ap.add_argument("--sentences", default=os.environ.get("LABEL_CSV", DEF_SENTENCES))
    ap.add_argument("--labels-col", default="labels")
    args = ap.parse_args()

    cands = sorted(glob.glob(os.path.join(OUT_DIR, "checkpoint_*.jsonl")), key=os.path.getmtime, reverse=True)
    if not cands:
        raise SystemExit(f"{OUT_DIR} 下没有 checkpoint_*.jsonl")
    new_path = resolve(args.new) if args.new else cands[0]
    old_path = resolve(args.old) if args.old else (cands[1] if len(cands) > 1 else SystemExit("只有一轮 checkpoint"))
    old, new = load(old_path), load(new_path)

    df = pd.read_csv(args.sentences)
    col = args.labels_col if args.labels_col in df.columns else "rule_labels"
    rule = {i: str(l).split("|") for i, l in enumerate(df[col])}
    ids = sorted(set(old) & set(new) & set(rule))
    print(f"old = {os.path.basename(old_path)}  new = {os.path.basename(new_path)}  对齐句子 = {len(ids):,}")

    def score(pred):
        pm = em = ov = jac = 0.0
        for i in ids:
            rl, ll = rule[i], pred[i]
            r, l = set(rl), set(ll)
            pm += primary(rl) == primary(ll)
            em += r == l
            ov += bool(r & l)
            jac += len(r & l) / max(1, len(r | l))
        n = len(ids)
        return {"n": n, "primary": pm / n, "exact": em / n, "overlap": ov / n, "jaccard": jac / n}

    def per_label(pred):
        rows = []
        for lab in sorted(set().union(*rule.values(), *pred.values())):
            in_r = [lab in rule[i] for i in ids]
            in_l = [lab in pred[i] for i in ids]
            nr, nl, ag = sum(in_r), sum(in_l), sum(a and b for a, b in zip(in_r, in_l))
            rows.append({"label": lab, "rule_n": nr, "llm_n": nl,
                         "recall": ag / nr if nr else float("nan"),
                         "prec": ag / nl if nl else float("nan")})
        return pd.DataFrame(rows).set_index("label")

    comp = pd.DataFrame({"old": score(old), "new": score(new)})
    comp["delta"] = comp["new"] - comp["old"]
    print("\n== overall ==")
    print(comp.to_string(float_format=lambda x: f"{x:.4f}"))

    merged = per_label(old).join(per_label(new), suffixes=("_o", "_n"))
    merged["llm_n_delta"] = merged["llm_n_n"] - merged["llm_n_o"]
    print("\n== per label ==")
    print(merged.sort_values("llm_n_n", ascending=False).to_string(float_format=lambda x: f"{x:.3f}"))

    changed = [i for i in ids if old[i] != new[i]]
    if changed:
        sec = sum(1 for i in changed if primary(old[i]) == primary(new[i]))
        print(f"\n== 标签改动 {len(changed):,}/{len(ids):,} = {len(changed)/len(ids):.1%}"
              f"（仅副标签 {sec:,} / 主标签变化 {len(changed)-sec:,}）==")
        shift = Counter((primary(old[i]), primary(new[i])) for i in changed
                        if primary(old[i]) != primary(new[i]))
        print(pd.DataFrame([{"primary_old": a, "primary_new": b, "count": c}
                            for (a, b), c in shift.most_common(15)]).to_string(index=False))


if __name__ == "__main__":
    main()
