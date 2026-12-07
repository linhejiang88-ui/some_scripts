#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用远程 LLM 严格审计规则标签（regex 产出）的准确性：分层抽检 → 逐标签判定 → 准确率报告。

与 eval_verify.py 的区别：那边比 rule vs llm 两套标签（要先跑本地 vLLM），
这边只需要一份带规则标签的 CSV，直接回答"规则标签到底有多少是对的"。

    PY=/root/miniconda3/envs/py312/bin/python
    $PY audit_labels.py                                    # 默认 out/sentences_labeled.csv，每类 20 条
    $PY audit_labels.py --per-label 40 --tag rule40        # 加大样本
    $PY audit_labels.py --input other.csv --labels-col rule_labels --tag foo
    $PY audit_labels.py --n 200 --tag rule_rand            # 随机抽样（与 eval_summary_v3 同口径）

产物（默认 out/llm_verify/，VERIFY_OUT 可覆盖）：
    audit_<tag>.csv / audit_summary_<tag>.md / audit_ckpt_<tag>.jsonl / audit_meta_<tag>.json
标签定义唯一来源 prompts.py；API 并发/重试/断点复用 skills/llm-as-judge/scripts/judge_lib.py。
"""
import argparse, hashlib, json, os, sys, time
from collections import Counter

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OUT_DIR = os.environ.get("VERIFY_OUT", os.path.join(REPO, "out", "llm_verify"))
DEF_INPUT = os.path.join(REPO, "out", "sentences_labeled.csv")

sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "skills", "llm-as-judge", "scripts"))
from prompts import ALLOWED, LABEL_DEFS, PROMPT_VERSION   # noqa: E402  标签定义唯一来源
import judge_lib as J                                     # noqa: E402

DEF_TEXT = "\n".join(f"- {n}: {d}" for n, d in LABEL_DEFS)

AUDIT_SYSTEM = f"""You are a STRICT auditor for a maritime dry-bulk shipping sentence-labeling project.
Label definitions (1-2 labels per sentence, most specific first):
{DEF_TEXT}

You will see ONE sentence plus the RULE labels assigned by a regex/keyword pipeline.
1. "verdicts": one entry per RULE label. supported=true ONLY if the sentence clearly falls under that
   label's definition above — do NOT accept a label just because a trigger word appears out of context,
   and enforce every "NOT for / does NOT count" exclusion strictly; when false, give a short issue.
2. "missing": labels a careful annotator would assign that the RULE set omits ([] if none).
3. "gold": the 1-2 correct labels for this sentence under these definitions, most specific first
   (generic_followup only if there is no concrete topic at all; other only for real business content
   matching no topic; noise only for marketing/tracking junk).
Reply with ONLY a JSON object, no markdown fences:
{{"verdicts": [{{"label": "...", "supported": true, "issue": "short reason or empty"}}],
 "missing": [], "gold": ["...", "..."]}}"""


def audit_user(sentence, labels):
    return f"Sentence: {sentence}\n\nRULE labels: {'|'.join(labels)}"


def norm_labels(lst):
    out, seen = [], set()
    for x in (lst or []):
        x = str(x).strip().lower()
        if x in ALLOWED and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


def wilson(k, n, z=1.96):
    """二项比例 95% 置信区间（样本小，别把点估计当准数）。"""
    if not n:
        return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return (max(0.0, (c - m) / d), min(1.0, (c + m) / d))


def parse_record(text):
    obj = J.parse_json(text)
    if not isinstance(obj, dict):
        return None
    return {"verdicts": obj.get("verdicts") if isinstance(obj.get("verdicts"), list) else [],
            "missing": norm_labels(obj.get("missing")),
            "gold": norm_labels(obj.get("gold"))}


def build_sample(df, args):
    """-> (sample, weight_col_note)；分层抽样后按主标签总体占比做 post-stratification 加权。"""
    df = df.copy()
    df["rule_labels"] = df[args.labels_col].astype(str).str.strip()
    df["primary"] = df["rule_labels"].str.split("|").str[0]
    if not args.keep_dupes:
        agg = (df.groupby("sentence", as_index=False)
                 .agg(n_occ=(args.labels_col, "size"), primary=("primary", "first"),
                      rule_labels=("rule_labels", "first"), thread_id=("thread_id", "first"),
                      msg_idx=("msg_idx", "first"), role=("role", "first")))
        agg["base"] = agg["n_occ"]
        print(f"[dedupe] {len(df)} 行 -> {len(agg)} 条唯一句子（句子→标签集一一对应，按出现次数加权）")
    else:
        agg = df.reset_index(drop=True)
        agg["n_occ"] = 1
        agg["base"] = 1
    agg["row_id"] = range(len(agg))
    corpus = agg.groupby("primary").base.sum()             # 全量各主标签行数（= sum n_occ）

    if args.n:                                             # 随机抽样：本身代表全量，只按出现次数加权
        out = agg.sample(min(args.n, len(agg)), random_state=args.seed)
        out = out.copy()
        out["weight"] = out["base"]
        note = f"随机 {len(out)} 条（seed={args.seed}）｜加权列=按句子出现次数"
    else:                                                  # 分层抽样：按总体主标签占比校正
        parts = [blk.sample(min(args.per_label, len(blk)), random_state=args.seed)
                 for _, blk in agg.groupby("primary")]
        out = pd.concat(parts).copy()
        sampled = out.groupby("primary").base.sum()
        out["weight"] = (out["primary"].map(corpus) * out["base"] / out["primary"].map(sampled)).astype(float)
        note = (f"按主标签分层，每类 ≤{args.per_label} 条，共 {len(out)} 条（seed={args.seed}）"
                "｜加权列=按全量主标签分布校正（post-stratification）")
    return out, note


def build_jobs(sample):
    """-> (jobs, audit_prompt_hash)；key 带 hash，改标签定义/审计口径后旧判定自动失效。"""
    ph = hashlib.sha1((AUDIT_SYSTEM + "::" + PROMPT_VERSION).encode()).hexdigest()[:10]
    jobs = [(f"{int(row['row_id'])}::{ph}",
             [{"role": "system", "content": AUDIT_SYSTEM},
              {"role": "user", "content": audit_user(row["sentence"], str(row["rule_labels"]).split("|"))}])
            for _, row in sample.iterrows()]
    return jobs, ph


def to_detail(sample, results, keys):
    recs, failed = [], 0
    for (_, row), key in zip(sample.iterrows(), keys):
        parsed = parse_record((results.get(key) or {}).get("text", ""))
        if parsed is None:
            failed += 1
            continue
        rule = [x for x in str(row["rule_labels"]).split("|") if x in ALLOWED]
        gold = parsed["gold"] or rule
        verdicts = {}
        for v in parsed["verdicts"]:
            if isinstance(v, dict):
                lab = str(v.get("label", "")).strip().lower()
                if lab in ALLOWED:
                    verdicts[lab] = (bool(v.get("supported")), str(v.get("issue", "")).strip())
        bad = [(lab, verdicts.get(lab, (False, "judge 未给该标签判定"))[1]) for lab in rule
               if not verdicts.get(lab, (False, ""))[0]]
        missing = [m for m in parsed["missing"] if m not in rule]
        recs.append({
            "row_id": int(row["row_id"]), "thread_id": row.get("thread_id", ""), "msg_idx": row.get("msg_idx", ""),
            "role": row.get("role", ""), "sentence": row["sentence"], "rule_labels": row["rule_labels"],
            "primary": rule[0], "n_occ": int(row["n_occ"]), "weight": float(row["weight"]),
            "gold_labels": "|".join(gold), "all_ok": not bad and not missing,
            "primary_ok": rule[0] == gold[0], "overlap": int(bool(set(rule) & set(gold))),
            "jaccard": round(jaccard(rule, gold), 3),
            "bad_labels": "|".join(lab for lab, _ in bad),
            "unsupported": " ‖ ".join(f"{lab}: {issue}" for lab, issue in bad),
            "missing": "|".join(missing), "n_verdicts": len(verdicts),
        })
    if failed:
        print(f"[warn] {failed} 条 JSON 解析失败/未判定（重跑同一命令只补这些行）")
    return pd.DataFrame(recs)


def md_cell(text, width=100):
    text = " ".join(str(text or "").split())
    return (text[:width] + "…" if len(text) > width else text).replace("|", "\\|")


def report(res, args, meta, out_csv, path):
    n = len(res)
    w = res["weight"].values.astype(float)
    wmean = lambda col: float((res[col].astype(float).values * w).sum() / w.sum())
    lo, hi = wilson(int(res["all_ok"].sum()), n)
    wl = meta["weight_note"].split("｜")[-1].split("=", 1)[-1].strip()
    L = [f"# 规则标签准确性审计（{meta['model']} 严格审查，n={n}）", "",
         f"- 输入：`{meta['input']}`（{meta['rows_in_file']} 行 / {meta['unique_sentences']} 条唯一句子）",
         f"- 抽样：{meta['sample_note']}",
         f"- 口径：句子级审计（不看邮件上下文）；judge 依据 `prompts.py` {PROMPT_VERSION} 的 18 类定义，"
         f"逐标签判 supported + 漏标，并独立给 gold ｜ audit hash `{meta['prompt_hash']}` ｜ temperature 0",
         f"- 明细：`{out_csv}` ｜ 本批新调用 {meta['stats']['calls']}/{meta['rows_sampled']} 条"
         f" ｜ {meta['stats']['seconds']}s ｜ tokens {meta['stats']['prompt_tokens']}+{meta['stats']['completion_tokens']}",
         "", "## Headline", "",
         f"| 指标 | 抽检样本（等权） | {wl} |", "|---|---|---|",
         f"| 严格通过率（标签全被支持且无漏标） | {res['all_ok'].mean():.1%} [{lo:.0%}, {hi:.0%}] | {wmean('all_ok'):.1%} |",
         f"| 主标签 = gold 主标签 | {res['primary_ok'].mean():.1%} | {wmean('primary_ok'):.1%} |",
         f"| 至少命中一个 gold 标签 | {res['overlap'].mean():.1%} | {wmean('overlap'):.1%} |",
         f"| 与 gold 平均 Jaccard | {res['jaccard'].mean():.3f} | {wmean('jaccard'):.3f} |", "",
         f"> 单类抽检 ~{meta['per_label_n']} 条，逐类通过率的 95% 置信区间约 "
         f"±{1.96 * (0.25 / max(1, int(meta['per_label_n'] or args.per_label))) ** 0.5:.0%}"
         "（judge 为同源模型时结论偏乐观，±2pt 内不当结论）；整体看加权列，单类看相对高低。"]

    err = Counter()
    for _, r in res.iterrows():
        bad, miss = str(r["unsupported"]).strip(), str(r["missing"]).strip()
        if r["all_ok"]:
            err["完全正确（无错标无漏标）"] += 1
        elif bad and miss:
            err["错标 + 漏标"] += 1
        elif bad:
            err["标签不被定义支持（过标/错标）"] += 1
        else:
            err["漏标（给的都对但少给）"] += 1
    L += ["", "## 失败构成", "", "| 类型 | 条数 | 占比 |", "|---|---|---|"]
    L += [f"| {k} | {v} | {v / n:.1%} |" for k, v in err.most_common()]

    seen, ok, miss, goldn = Counter(), Counter(), Counter(), Counter()
    for _, r in res.iterrows():
        badset = set(str(r["bad_labels"]).split("|"))
        for lab in str(r["rule_labels"]).split("|"):
            seen[lab] += 1
            ok[lab] += int(lab not in badset)
        for lab in str(r["missing"]).split("|"):
            if lab and lab != "nan":
                miss[lab] += 1
        for lab in str(r["gold_labels"]).split("|"):
            goldn[lab] += 1
    L += ["", "## 逐标签（主/次标签都算）", "",
          "| label | 规则出现 | 通过率(≈精确率) | 漏标 | gold 出现 | 召回 |", "|---|---|---|---|---|---|"]
    for lab in sorted(seen, key=lambda x: -seen[x]):
        rec = f"{(goldn[lab] - miss[lab]) / goldn[lab]:.0%}" if goldn[lab] else "-"
        L.append(f"| {lab} | {seen[lab]} | {ok[lab] / seen[lab]:.0%} | {miss[lab]} | {goldn[lab]} | {rec} |")
    L += ["", "> 通过率 = judge 认可该标签的比例；召回 = judge 认为该出现的标签里规则实际给了多少（漏标按抽检条数计）。"]

    scale = meta["rows_in_file"] / max(1e-9, float(w.sum()))
    appear, badw, missw = Counter(), Counter(), Counter()
    for i, r in res.iterrows():
        wt = float(r["weight"]) * scale
        for lab in str(r["rule_labels"]).split("|"):
            appear[lab] += wt
        for lab in str(r["bad_labels"]).split("|"):
            if lab and lab != "nan":
                badw[lab] += wt
        for lab in str(r["missing"]).split("|"):
            if lab and lab != "nan":
                missw[lab] += wt
    L += ["", "## 折算到全量：哪条规则最该修", "",
          "| label | 全量出现(行) | 其中不被支持(行) | 错标率 | 漏标(行) |", "|---|---|---|---|---|"]
    for lab in sorted(appear, key=lambda x: -badw[x])[:12]:
        rate = badw[lab] / appear[lab] if appear[lab] else 0
        L.append(f"| {lab} | {appear[lab]:,.0f} | {badw[lab]:,.0f} | {rate:.0%} | {missw[lab]:,.0f} |")
    L += ["", f"> 折算方式：每条抽检结论 × 该条代表的行数（post-stratification），"
          f"合计口径 = 输入文件 {meta['rows_in_file']:,} 行；漏标行 = judge 认为该出现但规则没给。"]

    conf = Counter((r["primary"], str(r["gold_labels"]).split("|")[0])
                   for _, r in res.iterrows() if not r["primary_ok"])
    L += ["", "## 主标签错成什么（top 15）", "", "| rule primary | gold primary | 次数 |", "|---|---|---|"]
    L += [f"| {a} | {b} | {c} |" for (a, b), c in conf.most_common(15)]

    shown, rows = Counter(), []
    for _, r in res.iterrows():
        for chunk in str(r["unsupported"]).split("‖"):
            chunk = chunk.strip()
            if not chunk or chunk == "nan":
                continue
            lab = chunk.split(":", 1)[0].strip()
            if shown[lab] >= 2 or lab not in ALLOWED:
                continue
            shown[lab] += 1
            issue = chunk.split(":", 1)[1].strip() if ":" in chunk else chunk
            rows.append(f"| {lab} | {md_cell(r['sentence'], 70)} | {md_cell(issue, 120)} |")
    if rows:
        L += ["", "## 高频错标理由（每个标签 2 例）", "", "| label | sentence | judge 依据 |", "|---|---|---|"] + rows

    picked, rows = Counter(), []
    for _, r in res[~res["primary_ok"]].iterrows():
        pk = (r["primary"], str(r["gold_labels"]).split("|")[0])
        if picked[pk] >= 2:
            continue
        picked[pk] += 1
        why = (r["unsupported"] if str(r["bad_labels"]).strip() not in ("", "nan") and str(r["bad_labels"]).strip()
               else "") or f"漏标 {r['missing']}"
        rows.append(f"| `{r['rule_labels']}` → `{r['gold_labels']}` | {md_cell(r['sentence'], 80)} "
                    f"| {md_cell(why, 110)} |")
        if len(picked) >= 16:
            break
    if rows:
        L += ["", "## 典型错标样例（主标签混淆，各 2 条）", "",
              "| rule → gold | sentence | judge 依据 |", "|---|---|---|"] + rows
    L += ["", f"_生成于 {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC_", ""]
    open(path, "w", encoding="utf-8").write("\n".join(L))
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=DEF_INPUT)
    ap.add_argument("--labels-col", default="labels", help="规则标签列（值形如 rate_quote|cargo_spec）")
    ap.add_argument("--per-label", type=int, default=20, help="按主标签分层，每类抽几条")
    ap.add_argument("--n", type=int, help="改为随机抽 N 条（与 eval_summary_v3 同口径）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--model")
    ap.add_argument("--tag", default=f"rule_{PROMPT_VERSION}")
    ap.add_argument("--keep-dupes", action="store_true", help="不按句子去重")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    if args.labels_col not in df.columns:
        sys.exit(f"--labels-col {args.labels_col} 不在 {args.input} 的列里：{list(df.columns)}")
    sample, note = build_sample(df, args)
    jobs, ph = build_jobs(sample)
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"[audit] {note} ｜ 计划调用 {len(jobs)} 次 → {OUT_DIR}/audit_{args.tag}.csv")

    results, stats = J.run_llm(jobs, ckpt=os.path.join(OUT_DIR, f"audit_ckpt_{args.tag}.jsonl"),
                               model=args.model, concurrency=args.concurrency,
                               max_tokens=args.max_tokens, label=args.tag)
    res = to_detail(sample, results, [k for k, _ in jobs])
    if res.empty:
        sys.exit("没有一条判定成功：检查 LLM_API_KEY / 端点是否可用")
    out_csv = os.path.join(OUT_DIR, f"audit_{args.tag}.csv")
    out_md = os.path.join(OUT_DIR, f"audit_summary_{args.tag}.md")
    meta = {"input": os.path.abspath(args.input), "rows_in_file": int(len(df)),
            "unique_sentences": int(df["sentence"].nunique()), "model": args.model or J.MODEL,
            "base": J.API_BASE, "temperature": 0.0, "seed": args.seed, "per_label": args.per_label,
            "prompt_version": PROMPT_VERSION, "prompt_hash": ph, "sample_note": note, "weight_note": note,
            "labels": [name for name, _ in LABEL_DEFS], "stats": stats,
            "deduped": not args.keep_dupes, "rows_sampled": int(len(sample)), "per_label_n": int(res.groupby("primary").size().median()),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    res.to_csv(out_csv, index=False)
    json.dump(meta, open(os.path.join(OUT_DIR, f"audit_meta_{args.tag}.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(report(res, args, meta, out_csv, out_md))
    print(f"\n[out] {out_csv}\n[out] {out_md}")


if __name__ == "__main__":
    main()
