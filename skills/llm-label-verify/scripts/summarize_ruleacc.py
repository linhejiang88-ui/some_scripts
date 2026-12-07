#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""规则标签（out/sentences_labeled.csv 的 labels 列）准确率汇总：把 eval_verify.py 的分层抽检结果
按全量主标签分布加权回推总体准确率，并给出逐标签 P/R、混淆对与错因。

用法:
    python3 summarize_ruleacc.py --tag ruleacc810
    python3 summarize_ruleacc.py --eval out/llm_verify/eval_ruleacc810_810.csv --tag ruleacc810
输出:
    out/llm_verify/ruleacc_report_<tag>.md / ruleacc_metrics_<tag>.json
"""
import argparse, glob, json, os, sys
from collections import Counter, defaultdict

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OUT_DIR = os.environ.get("VERIFY_OUT", os.path.join(REPO, "out", "llm_verify"))
POP_CSV = os.path.join(REPO, "out", "sentences_labeled.csv")
sys.path.insert(0, HERE)
from prompts import PROMPT_VERSION  # noqa: E402

JACCARD_METRIC = "与 gold 的平均 Jaccard"


def labs(s):
    return [x for x in str(s).split("|") if x and x.lower() != "nan"]


def bad_set(s):
    return {b.split(":", 1)[0].strip().lower() for b in str(s).split("; ") if b.strip() and b.strip().lower() != "nan"}


def se(p, n):
    return (max(p * (1 - p), 0.0) / max(n, 1)) ** 0.5


def stratified(per_stratum, weights):
    num = sum(weights[l] * p for l, (p, n) in per_stratum.items() if l in weights)
    var = sum(weights[l] ** 2 * se(p, n) ** 2 for l, (p, n) in per_stratum.items() if l in weights)
    return num, var ** 0.5


def fmt(name, v):
    return f"{v:.3f}" if name == JACCARD_METRIC else f"{v:.1%}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=PROMPT_VERSION)
    ap.add_argument("--eval", default=None)
    ap.add_argument("--population", default=POP_CSV)
    ap.add_argument("--examples", type=int, default=8)
    args = ap.parse_args()

    src = args.eval
    if not src:
        cands = glob.glob(os.path.join(OUT_DIR, f"eval_{args.tag}_*.csv"))
        if not cands:
            sys.exit(f"找不到 {OUT_DIR}/eval_{args.tag}_*.csv")
        src = max(cands, key=os.path.getmtime)
    df = pd.read_csv(src)
    print("eval:", src, "rows:", len(df))

    pop = pd.read_csv(args.population)
    counts = pop["labels"].astype(str).str.split("|").str[0].value_counts()
    weights = (counts / counts.sum()).to_dict()

    df["rule"] = df["rule_labels"].map(labs)
    df["gold"] = df["gold_labels"].map(labs)
    df["primary"] = df["rule"].str[0]
    df["gold_primary"] = df["gold"].str[0]
    df["miss"] = df["rule_missing"].map(labs)
    df["bad"] = df["rule_bad_labels"].map(bad_set)
    df["strict_pass"] = df["rule_all_ok"].astype(bool)
    df["primary_hit"] = df["primary"] == df["gold_primary"]
    df["exact_hit"] = df.apply(lambda r: bool(r["gold"]) and set(r["rule"]) == set(r["gold"]), axis=1)
    df["any_hit"] = df.apply(lambda r: bool(set(r["rule"]) & set(r["gold"])), axis=1)
    df["jac"] = df["rule_vs_gold_jaccard"].astype(float)

    metrics = {
        "strict_pass": "严格通过率（标签全被定义支持且无遗漏）",
        "primary_hit": "主标签命中（rule 主标签 = gold 主标签）",
        "exact_hit": "标签集完全一致",
        "any_hit": "至少命中一个 gold 标签",
        "jac": JACCARD_METRIC,
    }
    head = []
    for key, name in metrics.items():
        per = {l: (float(g[key].mean()), len(g)) for l, g in df.groupby("primary")}
        p, s = stratified(per, weights)
        head.append({"metric": name, "weighted": p, "se": s, "raw": float(df[key].mean())})

    lab_stat = defaultdict(lambda: {"seen": 0, "ok": 0, "gold": 0, "recall_hit": 0, "missing": 0})
    for _, r in df.iterrows():
        for l in r["rule"]:
            lab_stat[l]["seen"] += 1
            lab_stat[l]["ok"] += int(l not in r["bad"])
        for l in r["gold"]:
            lab_stat[l]["gold"] += 1
            lab_stat[l]["recall_hit"] += int(l in r["rule"])
        for l in r["miss"]:
            lab_stat[l]["missing"] += 1

    conf = Counter()
    for _, r in df[~df["primary_hit"]].iterrows():
        conf[(r["primary"], r["gold_primary"])] += 1

    err_labels = Counter()
    for s in df["rule_bad_labels"].dropna():
        for b in str(s).split("; "):
            if ":" in b:
                err_labels[b.split(":", 1)[0].strip().lower()] += 1

    grp = df.groupby("primary").size()
    L = []
    L.append(f"# 规则标签准确率报告（{os.path.basename(args.population)}）\n")
    L.append("- 审查方式：`eval_verify.py` 远程 judge 逐条审标签是否被定义支持，并独立给出 gold 标签"
             f"（prompt 版本 `{PROMPT_VERSION}`，temperature=0）")
    L.append(f"- 抽检：{len(df)} 条，按 rule 主标签分层（每层 {grp.min()}-{grp.max()} 条）；"
             f"总体指标按全量 {len(pop):,} 句的主标签分布加权回推")
    L.append(f"- 明细：`{src}`\n")
    L.append("## Headline（总体 = 分层加权）\n")
    L.append("| 指标 | 加权估计 | 95% CI | 抽检原值 |")
    L.append("|---|---|---|---|")
    for r in head:
        ci = 1.96 * r["se"]
        ci_s = f"±{ci:.3f}" if r["metric"] == JACCARD_METRIC else f"±{ci:.1%}"
        L.append(f"| {r['metric']} | {fmt(r['metric'], r['weighted'])} | {ci_s} | {fmt(r['metric'], r['raw'])} |")

    def bucket(r):
        wrong = bool(r["bad"])
        miss = bool(r["miss"])
        if not wrong and not miss:
            return "完全正确（无错标无漏标）"
        if wrong and miss:
            return "错标 + 漏标"
        if wrong:
            return "有标签不被定义支持（错标/过标）"
        return "漏标（给的都对但少给）"

    comp = df.apply(bucket, axis=1).value_counts()
    L.append("\n## 口径说明\n")
    L.append("- 严格通过率 = judge 认为该行**所有**标签都被 v3 定义支持且**没有漏标**；只错一个次要标签或漏一个都算不通过，"
             "因此它明显低于“主标签命中率”，两者不要混用。")
    L.append("- 被审的是 regex 规则标签，judge 是远程 LLM（非同源），不存在自我偏好；但 judge 本身有抖动，"
             "同一 prompt 版本内 ±2pt 的差异不当结论。")
    L.append("- 抽样单位是 CSV 的**行**（重复句按出现频次计入），分层内随机，故加权估计对应“随机取一行的准确率”。")
    L.append("- 与 `eval_summary_v3.md`（随机 200 行，rule 严格通过 48.0% / 主标签 51.5%）同一 prompt 版本，可直接对比。")

    L.append("\n## 失败构成\n")
    L.append("| 类型 | 条数 | 占比 |")
    L.append("|---|---|---|")
    for k in ["完全正确（无错标无漏标）", "错标 + 漏标", "有标签不被定义支持（错标/过标）", "漏标（给的都对但少给）"]:
        L.append(f"| {k} | {comp.get(k, 0)} | {comp.get(k, 0) / len(df):.1%} |")

    L.append("\n## 逐标签（分层内）\n")
    L.append("| label | 抽检 n | 精确率（该标签出现即被支持） | gold 出现 | 召回率 | 被判漏标次数 | 全量主标签占比 |")
    L.append("|---|---|---|---|---|---|---|")
    for l, s in sorted(lab_stat.items(), key=lambda kv: -kv[1]["seen"]):
        prec = f"{s['ok'] / s['seen']:.0%}" if s["seen"] else "-"
        rec = f"{s['recall_hit'] / s['gold']:.0%}" if s["gold"] else "-"
        L.append(f"| {l} | {s['seen']} | {prec} | {s['gold']} | {rec} | {s['missing']} | {weights.get(l, 0):.1%} |")

    pop_counts = counts.to_dict()
    strat_rows = []
    total_err = 0.0
    for l, g in df.groupby("primary"):
        w = weights.get(l, 0.0)
        fail = 1 - float(g["strict_pass"].mean())
        strat_rows.append({"label": l, "rows": pop_counts.get(l, 0), "w": w, "n": len(g),
                           "pass": float(g["strict_pass"].mean()),
                           "primary_hit": float(g["primary_hit"].mean()),
                           "contrib": w * fail})
        total_err += w * fail
    strat_rows.sort(key=lambda r: -r["contrib"])
    L.append("\n## 按主标签分层：通过率与对总体错误的贡献\n")
    L.append("| rule 主标签 | 全量行数 | 占比 | 抽检 n | 严格通过率 | 主标签命中 | 占总错误比重 |")
    L.append("|---|---|---|---|---|---|---|")
    for r in strat_rows:
        L.append(f"| {r['label']} | {r['rows']:,} | {r['w']:.1%} | {r['n']} | {r['pass']:.0%} | "
                 f"{r['primary_hit']:.0%} | {r['contrib'] / total_err:.1%} |")

    L.append("\n## 主标签混淆 Top（rule → gold，仅不一致行）\n")
    L.append("| rule 主标签 | gold 主标签 | 次数 |")
    L.append("|---|---|---|")
    for (a, b), c in conf.most_common(15):
        L.append(f"| {a} | {b} | {c} |")

    L.append("\n## 被否标签次数（精确率失败来源）\n")
    for l, c in err_labels.most_common(12):
        L.append(f"- `{l}`: {c}")

    L.append("\n## 抽检错例（judge 判 rule 不通过，含理由）\n")
    for _, r in df[~df["strict_pass"]].head(args.examples).iterrows():
        L.append(f"- rule `{r['rule_labels']}` → gold `{r['gold_labels']}`｜{str(r['sentence'])[:120]}")
        if str(r["rule_bad_labels"]) != "nan":
            L.append(f"  - 问题：{str(r['rule_bad_labels'])[:220]}")
        if r["miss"]:
            L.append(f"  - 漏标：{'|'.join(r['miss'])}")
    L.append("")

    out_md = os.path.join(OUT_DIR, f"ruleacc_report_{args.tag}.md")
    with open(out_md, "w") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(OUT_DIR, f"ruleacc_metrics_{args.tag}.json"), "w") as f:
        json.dump({"eval_csv": src, "n": int(len(df)), "population": args.population,
                   "prompt_version": PROMPT_VERSION, "headline": head,
                   "per_label": dict(lab_stat),
                   "per_stratum": strat_rows,
                   "top_confusions": [{"rule": a, "gold": b, "n": c} for (a, b), c in conf.most_common(20)]},
                  f, ensure_ascii=False, indent=2)
    print("\n".join(L))
    print("\nreport:", out_md)


if __name__ == "__main__":
    main()
