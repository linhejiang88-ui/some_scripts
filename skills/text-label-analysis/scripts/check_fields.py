#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1 步：确认文本列/标签列（体检 + 人工确认门禁）。

用法:
    $PY check_fields.py --input out/xxx.csv    # 体检：猜 text/label/group 列 → fields.json + field_report.md
    $PY check_fields.py --confirm              # 采用体检第一候选确认
    $PY check_fields.py --confirm --text-col sentence --label-col llm_labels --group-col thread_id

之后 analyze_labels / fewshot_check / split_dataset 一律按 fields.json 的口径读数据，
未确认（confirmed=false）时直接拒绝运行——字段选错，后面所有分析都是错的。
"""
import argparse, os, sys, time
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DEF_INPUT, GROUP_COL_HINTS, LABEL_COL_FALLBACKS, SEP_RE, TEXT_COL_CANDIDATES,
                    read_json, resolve_out_dir, split_labels, write_json)


def col_profile(df):
    prof = {}
    for c in df.columns:
        vals = df[c].dropna().astype(str)
        prof[c] = {"rows": int(len(df)), "nonnull": int(len(vals)), "uniq": int(vals.nunique()),
                   "mean_len": round(float(vals.str.len().mean()), 1) if len(vals) else 0.0,
                   "frac_multi": round(float(vals.str.contains(SEP_RE).mean()), 3) if len(vals) else 0.0,
                   "samples": [v[:100] for v in vals.drop_duplicates().head(2)]}
    return prof


def score_text(name, p):
    if not p["nonnull"]:
        return 0.0
    s = 2.0 * min(p["mean_len"], 400) / 400.0 + min(1.0, p["uniq"] / p["nonnull"])
    if any(k in name.lower() for k in TEXT_COL_CANDIDATES):
        s += 0.5
    if p["mean_len"] > 4000:
        s -= 0.5                     # 整封邮件/长文档也能用，但不是理想粒度
    return round(s, 2)


def score_label(name, p):
    if not p["nonnull"] or p["uniq"] < 2 or p["uniq"] > max(200, int(0.05 * p["nonnull"])):
        return 0.0
    s = 2.0 * (1 - min(1.0, p["uniq"] / p["nonnull"]))
    if p["mean_len"] <= 40:
        s += 0.5
    if p["mean_len"] <= 40 and p["frac_multi"] > 0.02:   # a|b 复合标签形态
        s += 0.5
    nl = name.lower()
    if nl in LABEL_COL_FALLBACKS:      # 加分按回退优先级：llm_labels > labels > rule_labels > …
        s += 0.75 - 0.15 * LABEL_COL_FALLBACKS.index(nl)
    elif any(k in nl for k in LABEL_COL_FALLBACKS):
        s += 0.25
    return round(s, 2)


def score_group(name, p):
    if not p["nonnull"] or p["uniq"] >= p["nonnull"]:    # 全唯一列不构成分组
        return 0.0
    s = 1.5 * (1 - p["uniq"] / p["nonnull"])
    if any(k in name.lower() for k in GROUP_COL_HINTS):
        s += 1.0
    if p["mean_len"] > 60:
        s -= 1.0
    return round(s, 2)


def rank(profiles, scorer, min_score=0.0):
    out = sorted(((scorer(c, p), c) for c, p in profiles.items()), reverse=True)
    return [t for t in out if t[0] > min_score][:3]


def build_report(df, fields):
    prof = fields["profile"]
    prev = Counter()
    if fields["label_col"]:
        for v in df[fields["label_col"]].head(50000):
            for l in split_labels(v):
                prev[l] += 1
    lines = ["# 字段体检报告（待人工确认）", "",
             f"- 输入：`{fields['input']}`（{fields['rows']:,} 行 × {len(fields['columns'])} 列）",
             f"- 初判：text=`{fields['text_col']}`｜label=`{fields['label_col']}`｜group=`{fields['group_col']}`",
             "- 状态：**未确认**。请把候选/样例给用户看，确认后再跑 `--confirm`，后续脚本才会放行。",
             "", "## 列画像", "", "| 列 | 非空 | 唯一值 | 均长 | 分隔符率 | 样例 |", "|---|---|---|---|---|---|"]
    for c, p in prof.items():
        samp = " ｜ ".join(s.replace("|", "\\|").replace("\n", " ")[:60] for s in p["samples"])
        lines.append(f"| {c} | {p['nonnull']:,} | {p['uniq']:,} | {p['mean_len']:.0f} "
                     f"| {p['frac_multi']:.0%} | {samp} |")
    lines += ["", "## 候选（评分降序）", ""]
    for role in ("text", "label", "group"):
        cands = fields["guess"].get(role) or []
        if not cands:
            lines.append(f"- {role}：没猜出来" +
                         ("（切分将退化为逐行；可 --group-col none 明确确认）" if role == "group"
                          else f"，**必须** --{role}-col 人工指定"))
        else:
            lines.append(f"- {role}：" + "；".join(f"`{c}` ({s})" for s, c in cands))
    if prev:
        lines += ["", "## 标签值预览（前 50k 行，含副标签）", "",
                  "，".join(f"`{l}` {n:,}" for l, n in prev.most_common(10))]
    cmd = (f"$PY check_fields.py --confirm --text-col {fields['text_col']} "
           f"--label-col {fields['label_col']} --group-col {fields['group_col'] or 'none'}")
    lines += ["", "## 确认命令", "", "```bash", cmd, "```", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=None, help="待分析 CSV（体检时给出；--confirm 沿用 fields.json）")
    ap.add_argument("--tag", default=None, help="产物子目录名，默认取输入文件名")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--confirm", action="store_true", help="人工确认字段口径（fields.json.confirmed=true）")
    ap.add_argument("--text-col", default=None)
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--group-col", default=None, help="分组列；传 none 表示确认无分组列")
    args = ap.parse_args()

    out_dir = resolve_out_dir(args, input_hint=args.input)
    fpath = os.path.join(out_dir, "fields.json")

    if args.confirm:
        if not os.path.exists(fpath):
            raise SystemExit("先运行 check_fields.py --input <csv> 做体检，再 --confirm")
        fields = read_json(fpath)
        cols = pd.read_csv(fields["input"], nrows=0).columns.tolist()
        guess = fields["guess"]
        text = args.text_col or (guess["text"][0][1] if guess["text"] else None)
        label = args.label_col or (guess["label"][0][1] if guess["label"] else None)
        group = guess["group"][0][1] if guess.get("group") else None
        if args.group_col is not None:
            group = None if args.group_col.lower() in ("none", "null", "-") else args.group_col
        for role, col in (("text", text), ("label", label), ("group", group)):
            if col and col not in cols:
                raise SystemExit(f"{role} 列 {col} 不在 {fields['input']} 中；现有列：{cols}")
        if not text or not label:
            raise SystemExit("没能确定 text/label 列：请显式传 --text-col / --label-col")
        fields.update({"text_col": text, "label_col": label, "group_col": group,
                       "confirmed": True, "confirmed_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        write_json(fpath, fields)
        print(f"字段已确认 → {fpath}\n  text={text}  label={label}  group={group or '（无，切分逐行）'}")
        return

    inp = args.input or read_json(fpath, {}).get("input") or DEF_INPUT
    if not os.path.exists(inp):
        raise SystemExit(f"找不到输入：{inp}")
    df = pd.read_csv(inp)
    prof = col_profile(df)
    guess = {"text": rank(prof, score_text), "label": rank(prof, score_label),
             "group": rank(prof, score_group, min_score=1.0)}
    chosen = {k + "_col": (guess[k][0][1] if guess[k] else None) for k in guess}
    fields = {"input": os.path.abspath(inp), "rows": int(len(df)), "columns": list(df.columns),
              "profile": prof, "guess": guess, "confirmed": False, **chosen}
    write_json(fpath, fields)
    report_path = os.path.join(out_dir, "field_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(build_report(df, fields))
    print(f"体检完成（待人工确认）→ {report_path}")
    print(f"  初判 text={chosen['text_col']} label={chosen['label_col']} group={chosen['group_col']}")
    print("  与用户确认列口径后：$PY check_fields.py --confirm ...")


if __name__ == "__main__":
    main()
