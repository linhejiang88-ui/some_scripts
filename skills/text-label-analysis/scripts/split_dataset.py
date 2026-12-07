#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 4 步：train/test 切分（分目录存放）+ 全量切分元数据 + 标签说明。

用法:
    $PY split_dataset.py                          # 默认 test 20%，按 group 整组划分（无 group 列则逐行）
    $PY split_dataset.py --dev-size 0.05          # 需要按 dev 选模时再切 dev
    $PY split_dataset.py --test-size 0.25 --no-dedup

防泄漏口径沿用 bert-text-classifier：同一 group 只落一个 split；归一化句子去重；
group_no_overlap / text_no_overlap 任一 FAIL 直接报错退出。

产物结构（<out>/splits/）:
    train/data.csv + train/stats.json      test/data.csv + test/stats.json
    dev/data.csv + dev/stats.json          （仅 --dev-size>0 时）
    meta/manifest.json                     全量元数据：源文件校验、字段口径、参数、清洗流水、
                                           逐 split 统计、泄漏结果、产物清单（含 md5）
    meta/label_map.json                    标签 -> 固定 id（训练/评测共用）
    meta/data_report.md                    清洗流水 + 类别分布 + 泄漏结论（人读）
    meta/labels.md                         标签说明：定义 + 边界 + few-shot 混淆 + 示例
    meta/fewshot_snapshot.json             第 ③ 步最新指标快照（存在则拷贝）
    train.csv / test.csv / dev.csv / label_map.json
                                           ← 兼容软链指向子目录，bert-text-classifier 的
                                             train_bert.py --data-dir 可直接指到 splits/
数据列统一：id, group, text, labels, primary。
"""
import argparse, hashlib, os, shutil, sys, time
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_dataset, read_json, resolve_out_dir, set_seed, write_json


def assign_splits(groups, test_size, dev_size, seed):
    """按 group 决定归属：同一分组的所有行只落在一个 split。"""
    import numpy as np
    rng = np.random.RandomState(seed)
    order = list(dict.fromkeys(groups))
    rng.shuffle(order)
    m = len(order)
    n_test = max(1, int(m * test_size))
    n_dev = max(1, int(m * dev_size)) if dev_size > 0 else 0
    out = {}
    for i, g in enumerate(order):
        out[g] = "test" if i < n_test else ("dev" if i < n_test + n_dev else "train")
    return out


def leakage_check(parts):
    def overlap(a, b, col):
        return len(set(a[col]) & set(b[col]))
    t, d, s = parts["train"], parts["dev"], parts["test"]
    pairs = [(t, s), (t, d), (d, s)]
    return {"group_no_overlap": all(overlap(a, b, "group") == 0 for a, b in pairs),
            "text_no_overlap": all(overlap(a, b, "text") == 0 for a, b in pairs),
            "train_test_nonempty": len(t) > 0 and len(s) > 0}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def link(rel_target, dst):
    """兼容软链：dst -> splits 内的相对路径；文件系统不支持时退化为复制。"""
    if os.path.islink(dst) or os.path.exists(dst):
        os.remove(dst)
    try:
        os.symlink(rel_target, dst)
    except OSError:
        shutil.copyfile(os.path.join(os.path.dirname(dst), rel_target), dst)


def split_stats(part, has_group):
    """逐 split 画像：行数/逐类分布/句长/内部重复/分组规模。"""
    if not len(part):
        return {"rows": 0}
    lengths = part["text"].str.len()
    per = Counter(part["primary"])
    stats = {"rows": int(len(part)),
             "per_label": {l: int(n) for l, n in per.most_common()},
             "label_share": {l: round(n / len(part), 4) for l, n in per.most_common()},
             "text_len": {"mean": round(float(lengths.mean()), 1), "p50": float(lengths.quantile(0.5)),
                          "p95": float(lengths.quantile(0.95))},
             "dup_text_within": int(len(part) - part["text"].nunique())}
    if has_group:
        gs = part.groupby("group").size()
        stats["groups"] = {"n": int(len(gs)), "max_size": int(gs.max()),
                           "singleton_share": round(float((gs == 1).mean()), 4)}
    return stats


def build_data_report(fields, args, steps, parts, counts, leaks, small):
    total = sum(counts.values()) or 1
    lines = ["# 切分报告", "",
             f"- 输入：`{fields['input']}`（text=`{fields['text_col']}` label=`{fields['label_col']}` "
             f"group=`{fields.get('group_col')}`）",
             f"- 口径：主标签；剔除主标签∈`{args.drop_labels}`；句子去重：{args.dedup}",
             f"- 切分：test={args.test_size} dev={args.dev_size} seed={args.seed}（按 group 整组划分）",
             "- 布局：数据在 `splits/{train,test[,dev]}/data.csv`，元数据在 `splits/meta/`，"
             "根目录另有兼容软链（`train.csv` 等），`train_bert.py --data-dir` 直接指 `splits/`。", "",
             "## 清洗流水账", "", "| 步骤 | 剩余行数 |", "|---|---|"]
    lines += [f"| {name} | {n:,} |" for name, n in steps]
    lines += ["", "## 类别分布（主标签）", "", "| label | train | dev | test | 占比 |", "|---|---|---|---|---|"]
    for lab in sorted(counts, key=lambda l: -counts[l]):
        r = [int((parts[n]["primary"] == lab).sum()) for n in ("train", "dev", "test")]
        lines.append(f"| {lab} | {r[0]:,} | {r[1]:,} | {r[2]:,} | {100 * counts[lab] / total:.1f}% |")
    if small:
        lines += ["", f"小类提醒（<{args.min_support} 条，未剔除，只可能欠拟合）：{small}"]
    lines += ["", "## 泄漏检查", ""]
    lines += [f"- {'PASS' if ok else 'FAIL'} — {name}" for name, ok in leaks.items()]
    lines += ["", "标签说明见 `meta/labels.md`；全量元数据见 `meta/manifest.json`。", ""]
    return "\n".join(lines)


def build_labels_md(fields, labels, counts, parts, defs, check, leaks_ok):
    n = sum(len(p) for p in parts.values()) or 1
    conf_map = {}
    if check:
        for c in check.get("confusions", []):
            conf_map.setdefault(c["gold"], []).append(c)
    lines = ["# 标签说明", "",
             f"- 数据：`{fields['input']}`（text=`{fields['text_col']}` label=`{fields['label_col']}` "
             f"group=`{fields.get('group_col') or '无'}`）",
             f"- 口径：主标签 = 分隔后第一段；保留 {len(labels)} 类；"
             f"train {len(parts['train']):,} / test {len(parts['test']):,}"
             f"（dev {len(parts['dev']):,}）；泄漏检查 {'PASS' if leaks_ok else 'FAIL'}", ""]
    if defs:
        lines += ["| label | train | test | 占比 | 一句话定义 |", "|---|---|---|---|---|"]
        for lab in sorted(labels, key=lambda l: -counts[l]):
            d = defs.get(lab) or {}
            txt = d.get("given") or (d.get("induced") or {}).get("definition") or "（未解析）"
            tr = int((parts["train"]["primary"] == lab).sum())
            te = int((parts["test"]["primary"] == lab).sum())
            lines.append(f"| {lab} | {tr:,} | {te:,} | {100 * counts[lab] / n:.1f}% | {txt[:100]} |")
    else:
        lines.append("（未运行 analyze_labels.py，本节只有分布没有定义——建议补跑第 2 步）")
    lines += ["", "## 逐标签说明", ""]
    for lab in sorted(labels):
        d = defs.get(lab) or {}
        ind = d.get("induced") or {}
        lines.append(f"### {lab}（{counts[lab]:,} 条）")
        lines.append(f"- 定义：{d.get('given') or ind.get('definition') or '（缺，先跑 analyze_labels.py）'}")
        if ind.get("exclude"):
            lines.append(f"- 排除：{'；'.join(str(x) for x in ind['exclude'][:4])}")
        if ind.get("boundary"):
            lines.append(f"- 边界存疑：{'；'.join(str(x) for x in ind['boundary'][:2])}")
        if d.get("given") and ind.get("divergence"):
            lines.append(f"- 与现有定义差异：{ind.get('agreement', '')} — {ind['divergence']}")
        if lab in conf_map:
            my = [c for c in conf_map[lab] if c["n"] >= 2]
            if my:
                lines.append("- few-shot 混淆：" + "；".join(f"→ {c['pred']}（{c['n']} 次）" for c in my[:3]))
        ex = parts["train"][parts["train"]["primary"] == lab]["text"].head(2)
        if len(ex) == 0:
            ex = parts["test"][parts["test"]["primary"] == lab]["text"].head(2)
        for t in ex:
            lines.append(f"- 示例：{t[:200]}")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--dev-size", type=float, default=0.0, help=">0 时另切 dev（按 dev macro-F1 选模用）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-chars", type=int, default=3)
    ap.add_argument("--min-support", type=int, default=20, help="低于此样本数的类只警告，不剔除")
    ap.add_argument("--drop-labels", default="noise,error", help="逗号分隔；主标签命中即整行丢弃")
    ap.add_argument("--no-dedup", dest="dedup", action="store_false")
    ap.add_argument("--no-links", dest="links", action="store_false",
                    help="不生成根目录兼容软链（train.csv 等），只保留分目录布局")
    args = ap.parse_args()
    set_seed(args.seed)

    out_dir = resolve_out_dir(args)
    split_root = os.path.join(out_dir, "splits")
    meta_dir = os.path.join(split_root, "meta")
    os.makedirs(meta_dir, exist_ok=True)
    df, fields = load_dataset(out_dir, drop_labels=args.drop_labels, min_chars=args.min_chars)
    steps = [("输入行数", fields["rows"]), ("有标签且主标签未剔除", len(df))]
    if args.dedup:
        before = len(df)
        df = df.drop_duplicates(subset=["text"], keep="first")
        steps.append((f"句子去重（-{before - len(df):,}）", len(df)))
    df = df.reset_index(drop=True)
    df["id"] = df["row_id"]
    counts = Counter(df["primary"])
    labels = sorted(counts)
    small = [l for l in labels if counts[l] < args.min_support]
    if small:
        print(f"[warn] 小类（<{args.min_support} 样本，保留未剔除）：{small}")
    has_group = bool(fields.get("group_col")) and not (df["group"] == df["id"]).all()

    df["split"] = df["group"].map(assign_splits(df["group"].tolist(), args.test_size,
                                                args.dev_size, args.seed))
    parts = {name: df[df["split"] == name] for name in ("train", "dev", "test")}
    cols = ["id", "group", "text", "labels", "primary"]
    stats = {name: split_stats(parts[name], has_group) for name in parts}

    made = []
    for name in ("train", "dev", "test"):
        if name == "dev" and args.dev_size <= 0:
            continue
        d = os.path.join(split_root, name)
        os.makedirs(d, exist_ok=True)
        parts[name][cols].to_csv(os.path.join(d, "data.csv"), index=False)
        write_json(os.path.join(d, "stats.json"), stats[name])
        made.append(f"{name}/data.csv")
        made.append(f"{name}/stats.json")
        if args.links:
            link(f"{name}/data.csv", os.path.join(split_root, f"{name}.csv"))

    label_map = {"labels": labels, "label2id": {l: i for i, l in enumerate(labels)}, "mode": "primary",
                 "source": fields["input"], "text_col": fields["text_col"], "label_col": fields["label_col"],
                 "group_col": fields.get("group_col"), "dedup": args.dedup, "seed": args.seed,
                 "test_size": args.test_size, "dev_size": args.dev_size}
    write_json(os.path.join(meta_dir, "label_map.json"), label_map)
    made.append("meta/label_map.json")
    if args.links:
        link("meta/label_map.json", os.path.join(split_root, "label_map.json"))

    leaks = leakage_check(parts)
    defs = read_json(os.path.join(out_dir, "label_definitions.json"), {}).get("definitions", {})
    check_path = os.path.join(out_dir, "check_metrics.json")
    check = read_json(check_path, {})
    if check:
        shutil.copyfile(check_path, os.path.join(meta_dir, "fewshot_snapshot.json"))
        made.append("meta/fewshot_snapshot.json")
    with open(os.path.join(meta_dir, "data_report.md"), "w", encoding="utf-8") as f:
        f.write(build_data_report(fields, args, steps, parts, counts, leaks, small))
    with open(os.path.join(meta_dir, "labels.md"), "w", encoding="utf-8") as f:
        f.write(build_labels_md(fields, labels, counts, parts, defs, check, all(leaks.values())))
    made += ["meta/data_report.md", "meta/labels.md"]

    src = fields["input"]
    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tool": "text-label-analysis/split_dataset.py",
        "source": {"path": src, "bytes": os.path.getsize(src), "md5": md5(src),
                   "rows_scanned": fields.get("rows")},
        "fields": {k: fields.get(k) for k in ("text_col", "label_col", "group_col", "confirmed", "confirmed_at")},
        "params": {"test_size": args.test_size, "dev_size": args.dev_size, "seed": args.seed,
                   "dedup": args.dedup, "min_chars": args.min_chars, "min_support": args.min_support,
                   "drop_labels": args.drop_labels, "label_mode": "primary"},
        "cleaning_steps": [{"step": s, "rows": int(n)} for s, n in steps],
        "classes": {"n": len(labels), "labels": labels, "small_classes": small,
                    "per_label_rows": {l: int(counts[l]) for l in labels}},
        "splits": {name: stats[name] for name in ("train", "dev", "test")
                   if not (name == "dev" and args.dev_size <= 0)},
        "leakage": leaks,
        "files": {rel: {"bytes": os.path.getsize(os.path.join(split_root, rel)),
                        "md5": md5(os.path.join(split_root, rel))} for rel in made},
        "compat_links": ([f"{n}.csv" for n in ("train", "test")]
                         + (["dev.csv"] if args.dev_size > 0 else [])
                         + (["label_map.json"] if args.links else [])) if args.links else [],
        "usage": {
            "columns": cols,
            "bert_text_classifier": "train_bert.py --data-dir <splits目录>（依赖根目录兼容软链；"
                                    "选模需要 dev 时重跑本脚本加 --dev-size 0.05）",
            "meta": "manifest/label_map/data_report/labels/fewshot_snapshot 均在 meta/ 下",
        },
    }
    write_json(os.path.join(meta_dir, "manifest.json"), manifest)

    print(f"train={len(parts['train']):,} dev={len(parts['dev']):,} test={len(parts['test']):,} "
          f"classes={len(labels)}")
    for name, ok in leaks.items():
        print(f"  泄漏检查 {name}: {'PASS' if ok else 'FAIL'}")
    if not all(leaks.values()):
        raise SystemExit("切分存在泄漏，产物不可用（检查 group 列口径或去掉 --no-dedup）")
    print("已写出:", split_root, "（数据 splits/{train,test}/，元数据 splits/meta/）")


if __name__ == "__main__":
    main()
