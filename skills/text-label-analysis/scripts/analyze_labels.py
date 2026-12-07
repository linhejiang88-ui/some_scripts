#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 2 步：标签分布分析 + 标签定义自动解析（LLM 从样例归纳）。

用法:
    $PY analyze_labels.py                       # 每标签抽 12 句，让 LLM 归纳可操作的定义
    $PY analyze_labels.py --definitions ../../llm-label-verify/scripts/prompts.py   # 同时对比现有定义

产物（<out>/ 下）:
    distribution.json        分布统计：逐标签计数/占比、句长、重复率、主→副标签共现
    label_definitions.json   每标签的归纳定义 + 与给定定义的差异（fewshot_check / split_dataset 共用）
    definitions_report.md    人读报告：分布表 + 逐标签定义 + 可疑标签清单
"""
import argparse, importlib.util, json, os, random, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_dataset, parse_json, resolve_out_dir, run_llm, set_seed, write_json

INDUCE_SYSTEM = """You are inducing a precise label taxonomy from labeled examples.
All labels in the scheme (primary label = first one): {labels}
Below are sentences whose PRIMARY label is "{lab}". Write the definition an annotator could apply
without seeing these examples:
- definition: 1-2 sentences, specific and testable
- include: 3-6 short phrases of clearly-belonging topics/phrasings
- exclude: 2-5 things that look similar but must NOT use this label (name the confusable label)
- boundary: 0-3 open questions where the examples seem inconsistent
Write definition/include/exclude/boundary in the SAME language as the example sentences.
If a reference definition is given, also return agreement
("same"|"narrower"|"broader"|"conflict"|"n/a") and divergence (one sentence, empty when same/n/a).
Reply ONLY JSON, no fences:
{{"definition": "...", "include": ["..."], "exclude": ["..."], "boundary": ["..."],
 "agreement": "...", "divergence": "..."}}"""


def load_given(path):
    """现有标签定义：JSON {label: text}，或含 LABEL_DEFS=[(label, text)] 的 .py。"""
    if not path:
        return {}
    if path.endswith(".py"):
        spec = importlib.util.spec_from_file_location("given_defs", os.path.abspath(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return {str(k).strip().lower(): str(v) for k, v in getattr(mod, "LABEL_DEFS")}
    with open(path, encoding="utf-8") as f:
        return {str(k).strip().lower(): str(v) for k, v in json.load(f).items()}


def write_report(out_dir, fields, args, defs, labels, counts, n, dup_ratio, cooc):
    lines = ["# 标签分布与定义解析", "",
             f"- 输入：`{fields['input']}`（text=`{fields['text_col']}` label=`{fields['label_col']}`）",
             f"- 有效行：{n:,}｜标签数：{len(labels)}｜归一化句子重复率：{dup_ratio:.1%}",
             f"- 归纳方式：每标签 ≤{args.per_label} 例句，由 LLM 归纳"
             + (f"并对照现有定义 `{args.definitions}`" if args.definitions else ""), "",
             "## 标签分布", "", "| label | 样本 | 占比 | 归纳定义（首句） |", "|---|---|---|---|"]
    for lab in sorted(labels, key=lambda l: -counts[l]):
        d = (defs[lab]["induced"] or {}).get("definition") or "—"
        lines.append(f"| {lab} | {counts[lab]:,} | {100 * counts[lab] / n:.1f}% | {d[:120]} |")
    if cooc:
        lines += ["", "## 主→副标签共现 Top", ""]
        lines += [f"- {a} → {b}: {c:,}" for (a, b), c in cooc.most_common(10)]
    lines += ["", "## 逐标签定义（LLM 归纳）", ""]
    for lab in sorted(labels, key=lambda l: -counts[l]):
        ind = defs[lab]["induced"] or {}
        lines.append(f"### {lab}（{counts[lab]:,} 条，{100 * counts[lab] / n:.1f}%）")
        lines.append(f"- 定义：{ind.get('definition') or '（解析失败，重跑本脚本续）'}")
        for key, title in (("include", "适用"), ("exclude", "排除"), ("boundary", "边界存疑")):
            items = ind.get(key) or []
            if items:
                lines.append(f"- {title}：{'；'.join(str(x) for x in items)}")
        if defs[lab]["given"]:
            ag = ind.get("agreement") or "n/a"
            div = f" — {ind.get('divergence')}" if ind.get("divergence") else ""
            lines.append(f"- 与给定定义：`{ag}`{div}")
        lines.append("")
    warns = []
    for lab in labels:
        if counts[lab] < args.min_support:
            warns.append(f"- ⚠️ {lab}：仅 {counts[lab]:,} 条（<{args.min_support}），小类，分布与评测置信度都低")
        if counts[lab] / max(1, n) > args.max_share:
            warns.append(f"- ⚠️ {lab}：占比 {100 * counts[lab] / n:.0f}%，类别失衡，考虑再拆分或训练加权")
        ind = defs[lab]["induced"] or {}
        if ind.get("agreement") == "conflict":
            warns.append(f"- ⚠️ {lab}：归纳定义与给定定义冲突 — {ind.get('divergence', '')}")
    lines += ["", "## 可疑标签清单", ""] + (warns or ["（无）", ""])
    with open(os.path.join(out_dir, "definitions_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--per-label", type=int, default=12, help="每个标签送给 LLM 归纳的例句数")
    ap.add_argument("--definitions", default=None, help="现有定义：JSON {label: text} 或含 LABEL_DEFS 的 .py")
    ap.add_argument("--min-support", type=int, default=50, help="样本数低于此值记为小类")
    ap.add_argument("--max-share", type=float, default=0.5, help="占比高于此值提示类别失衡")
    ap.add_argument("--drop-labels", default="", help="逗号分隔；主标签命中即整行剔除（默认全量分析）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()
    set_seed(args.seed)

    out_dir = resolve_out_dir(args)
    df, fields = load_dataset(out_dir, drop_labels=args.drop_labels)
    n = len(df)
    counts = Counter(df["primary"])
    labels = sorted(counts)
    dup_ratio = 1 - df["text"].nunique() / n if n else 0.0
    cooc = Counter()
    for labs in df["_labels"]:
        if len(labs) > 1:
            cooc[(labs[0], labs[1])] += 1
    print(f"读入 {n:,} 行 | {len(labels)} 个标签 | text={fields['text_col']} label={fields['label_col']}")

    rng = random.Random(args.seed)
    examples = {}
    for lab in labels:
        texts = df.loc[df["primary"] == lab, "text"].tolist()
        examples[lab] = [t[:300] for t in rng.sample(texts, min(args.per_label, len(texts)))]

    given = load_given(args.definitions)
    jobs = []
    for lab in labels:
        sysmsg = INDUCE_SYSTEM.format(labels=", ".join(labels), lab=lab)
        user = "Examples:\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(examples[lab]))
        if lab in given:
            user += f"\n\nReference definition (existing): {given[lab]}"
        jobs.append((lab, [{"role": "system", "content": sysmsg}, {"role": "user", "content": user}]))
    raw = run_llm(jobs, ckpt=os.path.join(out_dir, "definitions_ckpt.jsonl"),
                  concurrency=args.concurrency)

    defs = {}
    for lab in labels:
        parsed = parse_json(raw.get(lab, "")) or {}
        defs[lab] = {"support": int(counts[lab]), "share": round(counts[lab] / n, 4) if n else 0.0,
                     "given": given.get(lab), "induced": parsed, "examples": examples[lab][:3]}
    write_json(os.path.join(out_dir, "label_definitions.json"),
               {"source": fields["input"], "label_col": fields["label_col"], "n": n,
                "definitions_ref": os.path.abspath(args.definitions) if args.definitions else None,
                "definitions": defs})
    lengths = df["text"].str.len()
    write_json(os.path.join(out_dir, "distribution.json"), {
        "rows": n, "per_label": {l: int(counts[l]) for l in labels},
        "dup_text_ratio": round(dup_ratio, 4),
        "text_len_mean": round(float(lengths.mean()), 1), "text_len_p95": float(lengths.quantile(0.95)),
        "cooccur_top": [{"primary": a, "secondary": b, "n": int(c)} for (a, b), c in cooc.most_common(15)]})
    write_report(out_dir, fields, args, defs, labels, counts, n, dup_ratio, cooc)

    small = [l for l in labels if counts[l] < args.min_support]
    big = [l for l in labels if counts[l] / max(1, n) > args.max_share]
    diff = [l for l in labels if (defs[l]["induced"] or {}).get("agreement") in ("conflict", "broader", "narrower")]
    print(f"小类 {small or '无'}｜占比过大 {big or '无'}｜与给定定义有分歧 {diff or '无/未提供定义'}")
    print("已写出:", os.path.join(out_dir, "definitions_report.md"))


if __name__ == "__main__":
    main()
