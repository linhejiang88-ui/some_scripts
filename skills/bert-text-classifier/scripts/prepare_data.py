#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""标签 CSV -> 训练用 train/dev/test 切分（按线程分组 + 句子去重 + 泄漏自检）。

用法:
    ./prepare_data.py                                     # 默认 verified_v3.csv / sentence / llm_labels
    ./prepare_data.py --input out/xxx.csv --label-col labels --tag v3rule
    ./prepare_data.py --label-mode multilabel --drop-labels ""

产物（默认 ../../../out/text_classify/<project>/data/，--tag 时落到同目录 data_<tag>/）:
    train.csv / dev.csv / test.csv   列: id, group, text, labels, primary
    label_map.json                   标签 -> 固定 id（训练/评测/推理共用，别让三处各自 sorted()）
    data_report.md                   清洗流水账 + 类别分布 + 泄漏检查结论

两条不变量：
  1. 同一 group（默认 thread_id）只出现在一个 split —— 否则同线程的近重复句会造成泄漏。
  2. 同一句归一化文本只出现一次（默认开，`--no-dedup` 关闭）—— 语料里模板句很多，不去重时
     exact-duplicate 会同时落 train/test，测试集分数虚高。
"""
import argparse, os, sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DEF_GROUP_COL, DEF_INPUT, DEF_LABEL_COL, DEF_TEXT_COL, DROP_LABELS_DEFAULT,
                    BASE_MAX_LEN, BASE_MODELS, data_dir_for, detect_language, norm_text,
                    project_name, resolve_label_col, set_seed, split_labels, write_json)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=DEF_INPUT, help="含文本列/标签列的 CSV")
    ap.add_argument("--text-col", default=DEF_TEXT_COL)
    ap.add_argument("--label-col", default=DEF_LABEL_COL)
    ap.add_argument("--group-col", default=DEF_GROUP_COL, help="分组列；缺失时退化为逐行独立切分")
    ap.add_argument("--label-mode", choices=["primary", "multilabel"], default="primary")
    ap.add_argument("--drop-labels", default=DROP_LABELS_DEFAULT, help="逗号分隔；主标签命中即整行丢弃")
    ap.add_argument("--min-class-count", type=int, default=50, help="训练样本数低于阈值的类别整体剔除")
    ap.add_argument("--min-chars", type=int, default=3)
    ap.add_argument("--no-dedup", dest="dedup", action="store_false",
                    help="关闭按归一化句子去重（默认开，见模块注释）")
    ap.add_argument("--test-size", type=float, default=0.15)
    ap.add_argument("--dev-size", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--tag", default=None, help="产物目录后缀：data_<tag>，便于对比不同标签源")
    ap.add_argument("--project", default=None, help="项目名，产物落 out/text_classify/<project>/；默认 $CLF_PROJECT 或 default")
    args = ap.parse_args()

    inp = args.input
    project = project_name(args.project)
    out_dir = args.out_dir or data_dir_for(project, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    set_seed(args.seed)

    df = pd.read_csv(inp)
    drop = [l.strip().lower() for l in args.drop_labels.split(",") if l.strip()]
    label_col = resolve_label_col(df.columns, args.label_col)
    text_col = args.text_col if args.text_col in df.columns else "sentence"
    group_col = args.group_col if args.group_col in df.columns else None
    order_col = "msg_idx" if "msg_idx" in df.columns else None
    print(f"读入 {len(df):,} 行 | text={text_col} label={label_col} group={group_col} mode={args.label_mode}")

    steps = [("raw rows", len(df))]
    df["text"] = df[text_col].map(norm_text)
    if order_col:
        df = df.sort_values([group_col, order_col] if group_col else [order_col], kind="mergesort")
    df["_labels"] = df[label_col].map(lambda v: split_labels(v, args.label_mode))
    df = df[df["_labels"].map(len) > 0]
    steps.append(("有标签", len(df)))
    df = df[~df["_labels"].str[0].isin(drop)]
    steps.append((f"剔除主标签∈{drop}", len(df)))
    df = df[df["text"].str.len() >= args.min_chars]
    steps.append((f"文本≥{args.min_chars}字符", len(df)))

    if args.dedup:
        before = len(df)
        df = df.drop_duplicates(subset=["text"], keep="first")
        steps.append((f"句子去重（-{before - len(df):,}）", len(df)))
        print(f"去重：{before:,} -> {len(df):,}（模板句重复 {before - len(df):,} 条）")
    else:
        steps.append(("不去重", len(df)))

    df["primary"] = df["_labels"].str[0]
    counts = Counter(df["primary"])
    keep_cls = [c for c, n in counts.items() if n >= args.min_class_count]
    dropped_cls = sorted(set(counts) - set(keep_cls))
    if dropped_cls:
        df = df[df["_labels"].str[0].isin(keep_cls)]
        steps.append((f"剔除小类 {dropped_cls}", len(df)))
        print(f"小类剔除（<{args.min_class_count} 样本）：{dropped_cls}")

    df = df.reset_index(drop=True)
    df["id"] = df.index.astype(str)
    df["group"] = df[group_col].astype(str) if group_col else df["id"]
    df["labels"] = df["_labels"].str.join("|")

    groups = df["group"].drop_duplicates().to_numpy()
    splits = assign_splits(groups, args.test_size, args.dev_size, args.seed)
    df["split"] = df["group"].map(splits)
    parts = {name: df[df["split"] == name] for name in ("train", "dev", "test")}
    for name, part in parts.items():
        part[["id", "group", "text", "labels", "primary"]].to_csv(
            os.path.join(out_dir, f"{name}.csv"), index=False)

    labels = sorted(set(counts) & set(keep_cls))
    label_map = {l: i for i, l in enumerate(labels)}
    lang, _cjk = detect_language(df["text"].tolist())
    write_json(os.path.join(out_dir, "label_map.json"),
               {"labels": labels, "label2id": label_map, "mode": args.label_mode,
                "project": project, "language": lang,
                "base_model": BASE_MODELS[lang], "max_len": BASE_MAX_LEN[lang],
                "source": inp, "text_col": text_col, "label_col": label_col, "group_col": group_col,
                "dedup": args.dedup, "seed": args.seed})

    leaks = leakage_check(parts)
    report = build_report(args, inp, steps, parts, label_map, counts, leaks)
    report_path = os.path.join(out_dir, "data_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\ntrain={len(parts['train']):,} dev={len(parts['dev']):,} test={len(parts['test']):,} "
          f"classes={len(labels)} groups={len(groups):,}")
    for name, status in leaks.items():
        print(f"  泄漏检查 {name}: {'PASS' if status else 'FAIL'}")
    if not all(leaks.values()):
        raise SystemExit("切分存在泄漏，产物不可用于训练")
    print("已写出:", out_dir, "|", report_path)


def assign_splits(groups, test_size, dev_size, seed):
    """按 group 决定归属：同一线程的所有句子只会落在一个 split 里。"""
    import numpy as np
    rng = np.random.RandomState(seed)
    order = np.asarray(groups, dtype=object).copy()
    rng.shuffle(order)
    n = len(order)
    n_test = max(1, int(n * test_size))
    n_dev = max(1, int(n * dev_size))
    out = {}
    for i, g in enumerate(order):
        out[g] = "test" if i < n_test else ("dev" if i < n_test + n_dev else "train")
    return out


def leakage_check(parts):
    """三条硬检查：组重叠、句子重叠、空 split。"""
    def dup_overlap(a, b):
        return len(set(a["text"]) & set(b["text"]))
    def grp_overlap(a, b):
        return len(set(a["group"]) & set(b["group"]))
    t, d, s = parts["train"], parts["dev"], parts["test"]
    return {
        "group_no_overlap": grp_overlap(t, s) == 0 and grp_overlap(t, d) == 0 and grp_overlap(d, s) == 0,
        "text_no_overlap": dup_overlap(t, s) == 0 and dup_overlap(t, d) == 0 and dup_overlap(d, s) == 0,
        "all_splits_nonempty": all(len(p) > 0 for p in (t, d, s)),
    }


def build_report(args, inp, steps, parts, label_map, counts, leaks):
    rows = ["# 数据集准备报告", "",
            f"- 输入：`{inp}`（text=`{args.text_col}` label=`{args.label_col}` group=`{args.group_col}`）",
            f"- 标签模式：`{args.label_mode}`；剔除主标签：`{args.drop_labels}`；句子去重：{args.dedup}",
            f"- 切分：test={args.test_size} dev={args.dev_size} seed={args.seed}（按 group 切分）", "",
            "## 清洗流水账", "", "| 步骤 | 剩余行数 |", "|---|---|"]
    rows += [f"| {name} | {n:,} |" for name, n in steps]
    rows += ["", "## 类别分布（主标签）", "", "| label | train | dev | test | 合计 | 占比 |", "|---|---|---|---|---|---|"]
    total = sum(counts.values()) or 1
    for lab in label_map:
        row = [sum(1 for p in parts[n]["primary"] if p == lab) for n in ("train", "dev", "test")]
        rows.append(f"| {lab} | {row[0]:,} | {row[1]:,} | {row[2]:,} | {sum(row):,} | {100 * counts[lab] / total:.1f}% |")
    rows += ["", "## 泄漏检查", ""]
    rows += [f"- {'PASS' if ok else 'FAIL'} — {name}" for name, ok in leaks.items()]
    rows += ["", "## 下一步", "", "```bash",
             "./train_bert.py --run-name smoke --limit 2000 --epochs 1   # 冒烟",
             "./train_bert.py --run-name full --epochs 3                  # 全量", "```", ""]
    return "\n".join(rows)


if __name__ == "__main__":
    main()
