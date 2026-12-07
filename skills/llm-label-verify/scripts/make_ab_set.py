#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""取固定 A/B 句子集：与 eval_verify.py 完全相同的抽样口径，保证各轮 prompt 比的是同一批句子。

用法:
    python3 make_ab_set.py --n 200 --out /tmp/ab200.csv
    python3 make_ab_set.py --from verified_v1.csv --n 200 --out /tmp/ab200.csv
之后（同一批句子、同一 judge 定义下比较两个 prompt 版本）：
    python3 run_verify.py  --input /tmp/ab200.csv --full --tag v4ab
    python3 eval_verify.py --input verified_v4ab.csv --tag v4ab --n 200
输出的 row_id 是全量句子表的行号，因此子集结果也能与全量 checkpoint 对齐。
"""
import argparse, os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OUT_DIR = os.environ.get("VERIFY_OUT", os.path.join(REPO, "out", "llm_verify"))
DEF_BASE = os.environ.get("LABEL_CSV", os.path.join(REPO, "out", "sentences_labeled.csv"))


def latest(prefix):
    cands = [p for p in os.listdir(OUT_DIR) if p.startswith(prefix) and p.endswith(".csv") and not p.startswith("ab_")]
    if not cands:
        raise SystemExit(f"{OUT_DIR} 下没有 {prefix}*.csv")
    return os.path.join(OUT_DIR, max(cands, key=lambda f: os.path.getmtime(os.path.join(OUT_DIR, f))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=DEF_BASE, help="全量句子表（row_id = 行号，标签列来自规则）")
    ap.add_argument("--from", dest="src", default=None, help="沿用哪一轮的抽样（默认最新 verified_*.csv）")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "ab_{n}.csv"))
    args = ap.parse_args()

    base = pd.read_csv(args.base)
    base["row_id"] = range(len(base))
    src = args.src or latest("verified_")
    sf = pd.read_csv(src if os.path.exists(src) else os.path.join(OUT_DIR, src))
    print(f"base = {os.path.basename(args.base)} ({len(base):,}) | 抽样口径来源 = {os.path.basename(src)} ({len(sf):,})")

    if len(sf) == len(base):                      # 全量轮次：行号一一对应
        pool = base.reset_index(drop=True)
    else:                                         # 抽样轮次：按内容回捞 row_id
        key = [c for c in ("thread_id", "msg_idx", "sentence") if c in sf.columns and c in base.columns]
        pool = sf.merge(base[["row_id"] + key], on=key, how="inner")
        if len(pool) < 0.9 * len(sf):
            print(f"警告：仅对齐 {len(pool)}/{len(sf)} 行，row_id 可能不可靠")

    random_state = args.seed
    sample = pool.sample(min(args.n, len(pool)), random_state=random_state).sort_values("row_id")
    out = args.out.replace("{n}", str(args.n))
    cols = [c for c in ("row_id", "thread_id", "msg_idx", "role", "labels", "sentence") if c in sample.columns]
    sample[cols].to_csv(out, index=False)
    print(f"saved {len(sample)} rows -> {out}")
    print("主标签分布：")
    print(sample["labels"].astype(str).str.split("|").str[0].value_counts().to_string())


if __name__ == "__main__":
    main()
