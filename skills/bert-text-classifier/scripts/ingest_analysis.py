#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""替代 prepare_data 的入口：直接吃 text-label-analysis skill 的切分产物。

用法:
    ./ingest_analysis.py --analysis ../../../out/text_classify/analysis/simple_chinese_emo
    ./ingest_analysis.py --analysis simple_chinese_emo --dev-size 0.05   # 也接受 tag 名
    ./ingest_analysis.py                                          # 不给就自动取最近切完的分析目录

优先用当前会话上下文里 text-label-analysis 刚产出的目录；没有上下文时靠自动发现，仍不确定的话问用户。

行为：
  1. 读取分析目录的 splits/{train,test}[/dev]（新布局 <name>/data.csv 或旧布局 <name>.csv 都认）
     与 meta/label_map.json；fields.json 必须已人工确认。
  2. 分析侧没切 dev（默认如此）时，从 train 里按 group 切 --dev-size（group 即行 id 时退化为逐行）。
  3. 全量重查泄漏（group/文本跨 split 重叠）与标签一致性；FAIL 直接退出，产物不落盘。
  4. 写到 out/text_classify/<project>/data/ —— 与 prepare_data 同构（train/dev/test.csv + label_map.json）；
     project 默认取分析目录名（tag），train/eval 脚本传 --project <tag> 即自动对上。
  5. 按文本 CJK 占比判定语言，把 base_model/max_len 写进 label_map.json —— train_bert.py 不传
     --model/--max-len 时直接沿用（中文 → hfl/chinese-roberta-wwm-ext, max_len 48）。
"""
import argparse, hashlib, os, sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BASE_MAX_LEN, BASE_MODELS, REPO_DIR, data_dir_for, detect_language, read_json, set_seed, write_json

DEF_ANALYSIS = os.path.join(REPO_DIR, "out", "text_classify", "analysis")


def locate_split(splits_dir, name):
    for rel in (os.path.join(name, "data.csv"), f"{name}.csv"):
        p = os.path.join(splits_dir, rel)
        if os.path.exists(p):
            return p
    return None


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def newest_analysis():
    """没指定 --analysis 时：取 DEF_ANALYSIS 下 fields.json 最新的目录（与 text-label-analysis 同规则）。"""
    if not os.path.isdir(DEF_ANALYSIS):
        raise SystemExit(f"{DEF_ANALYSIS} 不存在：先跑 text-label-analysis，或显式 --analysis <目录>")
    found = [os.path.join(DEF_ANALYSIS, x) for x in os.listdir(DEF_ANALYSIS)
             if os.path.exists(os.path.join(DEF_ANALYSIS, x, "splits"))]
    if not found:
        raise SystemExit("analysis 下没有带 splits/ 的目录：先跑 text-label-analysis 的第 ①-④ 步")
    found.sort(key=lambda p: os.path.getmtime(os.path.join(p, "fields.json")), reverse=True)
    if len(found) > 1:
        print(f"[analysis] 未指定 --analysis，自动取最新：{found[0]}"
              f"（候选 {len(found)} 个：{', '.join(os.path.basename(x) for x in found)}）")
    return found[0]


def carve_dev(train_df, dev_size, seed):
    """分析侧没给 dev 就从 train 切；group 唯一时逐行，否则整组搬移。"""
    import numpy as np
    rng = np.random.RandomState(seed)
    groups = list(dict.fromkeys(train_df["group"].astype(str).tolist()))
    rng.shuffle(groups)
    if len(groups) == len(train_df):
        dev_ids = set(groups[:max(1, int(len(groups) * dev_size))])
    else:
        sizes = train_df.groupby(train_df["group"].astype(str)).size().to_dict()
        target, acc, dev_ids = len(train_df) * dev_size, 0, set()
        for g in groups:
            acc += sizes[g]
            dev_ids.add(g)
            if acc >= target:
                break
    mask = train_df["group"].astype(str).isin(dev_ids)
    return train_df[~mask], train_df[mask]


def leakage_check(parts):
    def ov(a, b, col):
        return len(set(a[col].astype(str)) & set(b[col].astype(str)))
    t, d, s = parts["train"], parts["dev"], parts["test"]
    pairs = [(t, s), (t, d), (d, s)]
    return {"group_no_overlap": all(ov(a, b, "group") == 0 for a, b in pairs),
            "text_no_overlap": all(ov(a, b, "text") == 0 for a, b in pairs),
            "all_splits_nonempty": all(len(p) > 0 for p in (t, d, s))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default=None, help="分析目录路径或 tag 名；缺省自动取最新（有上下文时应显式传）")
    ap.add_argument("--dev-size", type=float, default=0.05, help="分析没给 dev 时从 train 切的比例")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=None, help="默认 out/text_classify/<project>/data/")
    ap.add_argument("--project", default=None, help="项目名；默认用分析目录的 tag")
    ap.add_argument("--label-mode", default=None, choices=["primary", "multilabel"],
                    help="缺省沿用分析侧 label_map 的 mode；改成 multilabel 可让同一切分跑 BCE 对照")
    args = ap.parse_args()
    set_seed(args.seed)

    a_dir = (args.analysis if args.analysis and os.path.isdir(args.analysis)
             else (os.path.join(DEF_ANALYSIS, args.analysis) if args.analysis else newest_analysis()))
    if not os.path.isdir(a_dir):
        raise SystemExit(f"找不到分析目录：{args.analysis}（也不在 {DEF_ANALYSIS} 下）")
    tag = os.path.basename(a_dir.rstrip("/"))
    fields = read_json(os.path.join(a_dir, "fields.json"), None)
    if not fields:
        raise SystemExit(f"{a_dir} 缺 fields.json：它不是 text-label-analysis 的产物目录")
    if not fields.get("confirmed"):
        raise SystemExit(f"{a_dir}/fields.json 未经人工确认（confirmed=false），不能当训练口径")

    splits_dir = os.path.join(a_dir, "splits")
    paths = {name: locate_split(splits_dir, name) for name in ("train", "dev", "test")}
    if not paths["train"] or not paths["test"]:
        raise SystemExit(f"{splits_dir} 缺 train/test 切分：先在 text-label-analysis 里跑 split_dataset.py")
    lm_path = os.path.join(splits_dir, "label_map.json")
    if not os.path.exists(lm_path):
        lm_path = os.path.join(splits_dir, "meta", "label_map.json")
    lm = read_json(lm_path)

    need = {"id", "group", "text", "labels", "primary"}
    dfs = {}
    for name, p in paths.items():
        if not p or (name == "dev" and not len(pd.read_csv(p))):
            continue
        df = pd.read_csv(p)
        missing = need - set(df.columns)
        if missing:
            raise SystemExit(f"{p} 缺列 {missing}：只接受 split_dataset.py/prepare_data.py 格式的切分")
        dfs[name] = df
    print(f"读入分析产物：train={len(dfs['train']):,} test={len(dfs['test']):,}"
          + (f" dev={len(dfs['dev']):,}" if "dev" in dfs else " dev=缺（将从 train 切）"))

    dev_source = "分析产物"
    if "dev" not in dfs:
        dfs["train"], dfs["dev"] = carve_dev(dfs["train"], args.dev_size, args.seed)
        dev_source = f"从 train 按 group 切 {args.dev_size:.0%}（seed={args.seed}）"
    parts = {k: dfs[k] for k in ("train", "dev", "test")}

    found = set()
    for p in parts.values():
        found |= set(p["primary"])
    unmapped = sorted(found - set(lm["labels"]))
    if unmapped:
        raise SystemExit(f"数据里出现 label_map 之外的标签 {unmapped}：分析目录与切分不匹配")
    leaks = leakage_check(parts)
    if not all(leaks.values()):
        raise SystemExit(f"泄漏检查 FAIL：{leaks} —— 若分析侧用过 --no-dedup，请改回去重重切")
    lang, cjk = detect_language(dfs["train"]["text"].tolist())
    model, max_len = BASE_MODELS[lang], BASE_MAX_LEN[lang]

    project = args.project or tag
    out_dir = args.out_dir or data_dir_for(project)
    os.makedirs(out_dir, exist_ok=True)
    cols = ["id", "group", "text", "labels", "primary"]
    for name, part in parts.items():
        part[cols].to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    manifest = read_json(os.path.join(splits_dir, "meta", "manifest.json"), {})
    write_json(os.path.join(out_dir, "label_map.json"), {
        "labels": lm["labels"], "label2id": {l: i for i, l in enumerate(lm["labels"])},
        "mode": args.label_mode or lm.get("mode", "primary"),
        "source": manifest.get("source", {}).get("path") or fields.get("input"),
        "text_col": fields.get("text_col"), "label_col": fields.get("label_col"),
        "group_col": fields.get("group_col"), "dedup": manifest.get("params", {}).get("dedup", True),
        "seed": args.seed, "max_len": max_len, "project": project,
        "base_model": model,
        "ingested_from": os.path.abspath(a_dir), "manifest_md5": md5(os.path.join(splits_dir, "meta", "manifest.json"))
        if os.path.exists(os.path.join(splits_dir, "meta", "manifest.json")) else None,
        "language": lang})

    counts = Counter(pd.concat([p[["primary"]] for p in parts.values()], ignore_index=True)["primary"])
    total = sum(counts.values()) or 1
    lines = ["# 分析产物接入报告（prepare_data 替代路径）", "",
             f"- 来源：`{os.path.abspath(a_dir)}`（tag=`{tag}`，语言 `{lang}` CJK 占比 {cjk:.0%}）",
             f"- dev 来源：{dev_source}；seed={args.seed}；输出：`{out_dir}`", "",
             "| split | 行数 |", "|---|---|"]
    lines += [f"| {name} | {len(parts[name]):,} |" for name in ("train", "dev", "test")]
    lines += ["", "## 类别分布（主标签）", "", "| label | train | dev | test | 占比 |", "|---|---|---|---|---|"]
    for lab, n in counts.most_common():
        r = [int((parts[s]["primary"] == lab).sum()) for s in ("train", "dev", "test")]
        lines.append(f"| {lab} | {r[0]:,} | {r[1]:,} | {r[2]:,} | {100 * n / total:.1f}% |")
    lines += ["", "## 泄漏检查", ""] + [f"- {'PASS' if ok else 'FAIL'} — {k}" for k, ok in leaks.items()]
    lines += ["", f"## 下一步（语言 {lang} → 底座 {model} / max_len {max_len} 已写入 label_map，train 无需再传）",
              "", "```bash",
              f"$PY train_bert.py --data-dir {out_dir} --run-name smoke --per-class-limit 120 --epochs 1 --device cpu",
              f"$PY train_bert.py --data-dir {out_dir} --run-name full --epochs 3",
              f"$PY eval_bert.py --model full --data-dir {out_dir} --split test    # 自动出 eval_test.html",
              "# 想换底座/长度时显式 --model / --max-len 覆盖即可", "```", ""]
    with open(os.path.join(out_dir, "ingest_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"classes={len(lm['labels'])} language={lang}（CJK {cjk:.0%}）→ 建议底座 {model} max-len {max_len}")
    for k, ok in leaks.items():
        print(f"  泄漏检查 {k}: {'PASS' if ok else 'FAIL'}")
    print("已写出:", out_dir, "| ingest_report.md")


if __name__ == "__main__":
    main()
