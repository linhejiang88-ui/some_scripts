#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 3 步：每标签抽样 20 条，用 LLM few-shot 复现分类，重点回答"标签定义是否合理"。

用法:
    $PY fewshot_check.py                    # 默认 --per-label 20 --shots 1，错例自动归因
    $PY fewshot_check.py --per-label 40 --no-diagnose

复现 prompt = 标签定义（label_definitions.json，第 2 步产物）+ 每标签 shots 条示例；
示例池从非评测样本抽取并排除同文本，准确率里不含直接泄漏。
错因四分类：definition_overlap / definition_gap（这两类 = 定义问题）、gold_error（标注问题）、
model_limit（定义清楚、模型没照做）。归因汇总即"定义合理性"结论，明细见 check_report.md。

产物（<out>/ 下）: fewshot_predictions.csv / check_metrics.json / check_report.md
（+ fewshot_ckpt.jsonl / diagnose_ckpt.jsonl 断点，重跑自动续）
"""
import argparse, os, random, sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (MODEL, definitions_text, load_dataset, parse_json, primary_metrics, read_json,
                    resolve_out_dir, run_llm, set_seed, top_confusions, write_json)

CAUSES = ("definition_overlap", "definition_gap", "gold_error", "model_limit", "residual")

DIAG_SYSTEM = """You audit ONE misclassification from a few-shot classification check (model vs gold label).
Label definitions:
{defs}
Decide the DOMINANT cause of the disagreement:
- definition_overlap: the two definitions do not make this boundary operable; a careful annotator could match either label
- definition_gap: the GOLD label's definition, as written, is vague / too broad / too narrow for this sentence
- gold_error: the gold label looks wrong for this sentence; the model's label is actually better
- model_limit: definitions are clear and the sentence is unambiguous, but the model ignored them
Reply ONLY JSON: {{"cause": "definition_overlap|definition_gap|gold_error|model_limit", "note": "<= 20 words"}}"""


def build_report(out_dir, args, metrics, confusions, causes, overlap_pairs, gap_labels,
                 labels, records):
    acc, base = metrics["accuracy"], metrics["majority_baseline"]
    tot = sum(causes.values()) or 1
    lines = ["# Few-shot 复现 & 标签定义体检", "",
             f"- 模型 `{MODEL}`｜样本 {metrics['n']}（每标签 ≤{args.per_label}，shots={args.shots}，"
             f"seed={args.seed}，定义源={args.defs_source}）",
             f"- 复现准确率 **{acc:.1%}**｜macro-F1 {metrics['macro_f1']:.3f}｜"
             f"多数类基线 {base:.1%}｜无效输出 {metrics['invalid']}", ""]
    if acc <= base:
        lines.append("- ❌ accuracy ≤ majority 基线：按当前定义连 LLM 都复现不了，定义大概率不可操作，重点看归因。")
    lines += ["", "## 逐标签复现", "", "| label | 样本 | 复现对 | P | R | F1 |", "|---|---|---|---|---|---|"]
    for lab in sorted(labels, key=lambda l: -metrics["per_label"][l]["support"]):
        m = metrics["per_label"][lab]
        hit = int(round(m["recall"] * m["support"]))
        lines.append(f"| {lab} | {m['support']} | {hit} | {m['precision']:.2f} | {m['recall']:.2f} | {m['f1']:.2f} |")
    lines += ["", "## Top 混淆（gold → pred）", ""]
    lines += [f"- {c['gold']} → {c['pred']}: {c['n']}" for c in confusions[:10]] or ["- （无错例）"]
    lines += ["", "## 错误归因", ""]
    if causes:
        why = {"definition_overlap": "两类定义边界不清（定义问题）",
               "definition_gap": "定义措辞宽窄不当（定义问题）",
               "gold_error": "gold 标注本身可疑（标注问题）",
               "model_limit": "定义清楚但模型没照做（模型问题）",
               "residual": "无法判定"}
        lines += ["| cause | n | 含义 |", "|---|---|---|"]
        lines += [f"| {c} | {n_}（{n_ / tot:.0%}） | {why.get(c, '')} |" for c, n_ in causes.most_common()]
        concl = []
        for (a, b), c_ in overlap_pairs.most_common(6):
            if c_ >= 2:
                concl.append(f"- 「{a} ↔ {b}」{c_} 次被判边界不清：在两条定义里互写排除条款（NOT for …）")
        for lab, c_ in gap_labels.most_common(6):
            if c_ >= 2:
                concl.append(f"- {lab} 有 {c_} 条归因定义措辞：优先重写其 definition / exclude")
        for lab in labels:
            m = metrics["per_label"][lab]
            if m["support"] and not m["recall"]:
                concl.append(f"- {lab} 抽 {m['support']} 条零复现：定义缺可操作锚点，先看错例再改定义")
        if causes.get("gold_error", 0) / tot > 0.25:
            concl.append("- gold_error 占比高：先修标注（转 llm-label-verify 复核），再谈改定义")
        if causes.get("model_limit", 0) / tot > 0.5:
            concl.append("- 错误以 model_limit 为主：标签定义总体合理，可以放心进入训练")
        lines += ["", "### 定义合理性结论", ""] + (concl or ["- 未发现明显定义问题。"])
    else:
        lines.append("- （--no-diagnose，未做错因归因）")
    lines += ["", "错例明细：`fewshot_predictions.csv`（correct=False 的行，含 cause/note）。", ""]
    with open(os.path.join(out_dir, "check_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--per-label", type=int, default=20, help="每个标签抽样复现的句子数")
    ap.add_argument("--shots", type=int, default=1, help="prompt 中每标签的 few-shot 示例数")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--drop-labels", default="", help="逗号分隔；默认全量（noise/error 也是标签，一并复现）")
    ap.add_argument("--defs-source", choices=["auto", "induced", "given"], default="auto",
                    help="prompt 用哪套定义：LLM 归纳 / 现有定义 / agreement=same 时取现有")
    ap.add_argument("--no-diagnose", dest="diagnose", action="store_false", help="跳过错因归因")
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()
    set_seed(args.seed)

    out_dir = resolve_out_dir(args)
    defs_path = os.path.join(out_dir, "label_definitions.json")
    if not os.path.exists(defs_path):
        raise SystemExit("缺少 label_definitions.json：先运行 analyze_labels.py")
    label_defs = read_json(defs_path)["definitions"]
    df, fields = load_dataset(out_dir, drop_labels=args.drop_labels)
    counts = Counter(df["primary"])
    labels = sorted(counts)
    def_text = definitions_text(label_defs, labels, args.defs_source)

    rng = random.Random(args.seed)
    by_lab = {}
    for r in df[["row_id", "text", "primary"]].to_dict("records"):
        by_lab.setdefault(r["primary"], []).append(r)
    eval_rows, eval_ids = [], set()
    for lab in labels:
        picks = rng.sample(by_lab[lab], min(args.per_label, len(by_lab[lab])))
        eval_rows += picks
        eval_ids |= {p["row_id"] for p in picks}
    eval_rows.sort(key=lambda r: (r["primary"], int(r["row_id"])))

    pool = []                                    # few-shot 示例池：优先评测集之外的样本
    for lab in labels:
        rest = [r for r in by_lab[lab] if r["row_id"] not in eval_ids]
        if len(rest) < args.shots:
            rest += [r for r in by_lab[lab] if r["row_id"] in eval_ids]
        pool += [(lab, r["text"][:220]) for r in rng.sample(rest, min(args.shots, len(rest)))]
    pool.sort()

    system = (f"You are a precise text classifier. Assign exactly ONE primary label to the sentence.\n"
              f"Label definitions:\n{def_text}\n"
              'Pick the most specific applicable label. Reply ONLY JSON: {"label": "..."}')
    jobs = []
    for r in eval_rows:
        lines = [f'- {t} -> {{"label": "{l}"}}' for l, t in pool if t != r["text"][:220]]
        user = ("Examples:\n" + "\n".join(lines) + f"\n\nSentence: {r['text'][:500]}\n"
                "Reply with the JSON only.")
        jobs.append((r["row_id"], [{"role": "system", "content": system}, {"role": "user", "content": user}]))
    print(f"few-shot 复现：{len(jobs)} 句｜{len(labels)} 类定义｜示例 {len(pool)} 条")
    raw = run_llm(jobs, ckpt=os.path.join(out_dir, "fewshot_ckpt.jsonl"), concurrency=args.concurrency)

    allowed, preds, records = set(labels), [], []
    for r, (key, _) in zip(eval_rows, jobs):
        got = str((parse_json(raw.get(key, "")) or {}).get("label", "")).strip().lower()
        pred = got if got in allowed else "<invalid>"
        preds.append(pred)
        records.append({"row_id": r["row_id"], "text": r["text"], "gold": r["primary"],
                        "pred": pred, "correct": pred == r["primary"], "cause": "", "note": ""})
    golds = [r["primary"] for r in eval_rows]
    metrics = primary_metrics(golds, preds, labels)
    confusions = top_confusions(zip(golds, preds))

    errors = [rec for rec in records if not rec["correct"]]
    if args.diagnose and errors:
        dsys = DIAG_SYSTEM.format(defs=def_text)
        djobs = [(e["row_id"],
                  [{"role": "system", "content": dsys},
                   {"role": "user", "content": (f"Sentence: {e['text'][:500]}\n"
                                                f"GOLD: {e['gold']}\nMODEL: {e['pred']}\n"
                                                "Which cause explains this disagreement best?")}])
                 for e in errors]
        draw = run_llm(djobs, ckpt=os.path.join(out_dir, "diagnose_ckpt.jsonl"),
                       concurrency=args.concurrency, max_tokens=300)
        for e in errors:
            d = parse_json(draw.get(e["row_id"], "")) or {}
            c = str(d.get("cause", "")).strip().lower()
            e["cause"] = c if c in CAUSES else "residual"
            e["note"] = str(d.get("note", ""))[:200]

    causes = Counter(e["cause"] for e in errors if e["cause"])
    overlap_pairs = Counter((e["gold"], e["pred"]) for e in errors if e["cause"] == "definition_overlap")
    gap_labels = Counter(e["gold"] for e in errors if e["cause"] == "definition_gap")
    write_json(os.path.join(out_dir, "check_metrics.json"), {
        "model": MODEL, "per_label": args.per_label, "shots": args.shots, "seed": args.seed,
        "defs_source": args.defs_source, "n": metrics["n"], "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"], "majority_baseline": metrics["majority_baseline"],
        "per_label_metrics": metrics["per_label"], "confusions": confusions, "causes": dict(causes),
        "overlap_pairs": [{"a": a, "b": b, "n": c} for (a, b), c in overlap_pairs.most_common()],
        "gap_labels": dict(gap_labels)})
    pd.DataFrame(records).to_csv(os.path.join(out_dir, "fewshot_predictions.csv"), index=False)
    build_report(out_dir, args, metrics, confusions, causes, overlap_pairs, gap_labels, labels, records)

    print(f"accuracy={metrics['accuracy']:.1%} macro-F1={metrics['macro_f1']:.3f} "
          f"基线={metrics['majority_baseline']:.1%} 错例={len(errors)} 归因={dict(causes) or '—'}")
    print("已写出:", os.path.join(out_dir, "check_report.md"))


if __name__ == "__main__":
    main()
