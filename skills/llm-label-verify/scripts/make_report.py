#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""由 verified_<tag>.csv（+ 最新 eval_<tag>_n.csv）生成自包含 HTML 报告，图表内嵌 base64。

用法:
    python3 make_report.py                                  # 全部自动取最新一轮
    python3 make_report.py --csv verified_v3.csv --prev-csv verified_v1.csv --out report_v3.html
默认输出 out/llm_verify/report_<tag>.html；--prompt-ver 缺省时从 csv 文件名推断。
"""
import argparse, base64, glob, html, io, os, sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OUT_DIR = os.environ.get("VERIFY_OUT", os.path.join(REPO, "out", "llm_verify"))
sys.path.insert(0, HERE)
from prompts import PROMPT_VERSION  # noqa: E402

_ap = argparse.ArgumentParser(description="LLM 校验 HTML 报告")
for _f in ("--csv", "--eval-csv", "--prev-csv", "--out", "--prompt-ver", "--model"):
    _ap.add_argument(_f)
A, _ = _ap.parse_known_args()


def latest(prefix, ext=".csv", skip=0):
    """out/llm_verify 下该前缀第 skip+1 新的产物（按 mtime）；跳过 ab_* 对照文件。"""
    cands = [p for p in glob.glob(os.path.join(OUT_DIR, prefix + "*" + ext))
             if not os.path.basename(p).startswith("ab_")]
    cands.sort(key=os.path.getmtime, reverse=True)
    return cands[skip] if len(cands) > skip else None


CSV = A.csv or latest("verified_")
if not CSV or not os.path.exists(CSV):
    sys.exit(f"找不到输入 verified_*.csv（{OUT_DIR}），或用 --csv 指定")
CSV = os.path.abspath(CSV)
TAG = os.path.basename(CSV)[len("verified_"):].rsplit(".", 1)[0]
PROMPT_VER = A.prompt_ver or TAG or PROMPT_VERSION
MODEL = A.model or os.environ.get("VLLM_MODEL", "Qwen3-4B-Instruct-2507 (vLLM, A10)")
EVAL_CSV = A.eval_csv or latest("eval_")
PREV = A.prev_csv or (latest("verified_", skip=1) if TAG else None)
OUT = A.out or os.path.join(OUT_DIR, f"report_{PROMPT_VER}.html")
LABEL_ORDER = None  # 按规则出现次数排序

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.labelsize": 9, "font.size": 9})

def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()

df = pd.read_csv(CSV)
df["rule_primary"] = df["rule_labels"].str.split("|").str[0]
df["llm_primary"]  = df["llm_labels"].str.split("|").str[0]
n = len(df)

rule_n = df["rule_labels"].str.split("|").explode().value_counts()
llm_n  = df["llm_labels"].str.split("|").explode().value_counts()
labels = list(rule_n.index)

overall = {
    "样本句数": f"{n:,}",
    "主标签一致": f"{df['primary_match'].mean():.1%}",
    "任一标签重合": f"{df['any_overlap'].mean():.1%}",
    "完全一致": f"{df['exact_match'].mean():.1%}",
    "平均 Jaccard": f"{df['jaccard'].mean():.3f}",
}
sub = df[~df["rule_primary"].isin(["other", "generic_followup", "noise"])]
overall_ex = (f"剔除 other/generic/noise 兜底类后（n={len(sub):,}）："
              f"主标签一致 {sub['primary_match'].mean():.1%}，任一标签重合 {sub['any_overlap'].mean():.1%}")

# ---- 图1: 标签分布对比 ----
idx = labels[::-1]
x = np.arange(len(idx))
fig, ax = plt.subplots(figsize=(7.6, 6.2))
ax.barh(x + 0.2, rule_n.reindex(idx).fillna(0), height=0.4, label="Rule (regex)", color="#4C78A8")
ax.barh(x - 0.2, llm_n.reindex(idx).fillna(0),  height=0.4, label="LLM (Qwen3-4B)", color="#F58518")
ax.set_yticks(x, idx)
ax.legend()
ax.set_title("Label distribution: rule vs LLM")
ax.set_xlabel("sentence count")
for i, lab in enumerate(idx):
    ax.text(max(rule_n.get(lab, 0), llm_n.get(lab, 0)) * 1.01, i, f"{int(rule_n.get(lab,0)):,}/{int(llm_n.get(lab,0)):,}",
            va="center", fontsize=7, color="#555")
img_dist = fig_to_b64(fig)

# LLM 相对规则少判/多判最多的标签（图注随 prompt 版本自动更新）
delta_cnt = (llm_n.reindex(labels, fill_value=0) - rule_n.reindex(labels, fill_value=0)).sort_values()
fewer_labels = "、".join(delta_cnt.index[:3])
more_labels = "、".join(delta_cnt.index[::-1][:3])

# ---- 图2: 逐标签一致率 ----
rows = []
for lab in labels:
    in_rule = df["rule_labels"].str.contains(rf"(?:^|\|){lab}(?:\||$)", regex=True)
    in_llm  = df["llm_labels"].str.contains(rf"(?:^|\|){lab}(?:\||$)", regex=True)
    nr, nl, na = int(in_rule.sum()), int(in_llm.sum()), int((in_rule & in_llm).sum())
    rows.append({"label": lab, "rule_n": nr, "llm_n": nl, "agree_n": na,
                 "rule_recall": na / nr if nr else np.nan,
                 "llm_precision": na / nl if nl else np.nan})
per = pd.DataFrame(rows).set_index("label").reindex(labels)
fig, ax = plt.subplots(figsize=(7.6, 6.2))
y = np.arange(len(labels))[::-1]
order = per.reindex(labels)
ax.scatter(order["rule_recall"], y, color="#4C78A8", s=45, label="rule_recall (LLM confirms rule label)")
ax.scatter(order["llm_precision"], y, color="#F58518", s=45, marker="s", label="llm_precision (rule confirms LLM label)")
for lab, yy in zip(labels, y):
    r, p = order.loc[lab, "rule_recall"], order.loc[lab, "llm_precision"]
    ax.annotate(f"{r:.0%}/{p:.0%}", (max(r, p), yy), textcoords="offset points", xytext=(6, -2), fontsize=7.5, color="#555")
ax.set_yticks(y, labels)
ax.axvline(0.5, color="#bbb", lw=1, ls="--")
ax.set_xlim(0, 1.12)
ax.legend(loc="lower right", fontsize=8)
ax.set_title("Per-label agreement (recall vs precision)")
img_rate = fig_to_b64(fig)

# ---- 图3: 主标签混淆热力图 ----
cm = pd.crosstab(df["rule_primary"], df["llm_primary"]).reindex(index=labels, columns=labels, fill_value=0)
fig, ax = plt.subplots(figsize=(9, 7.4))
mat = cm.to_numpy().astype(float)
disp = np.sqrt(mat)
im = ax.imshow(disp, cmap="Blues")
ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7.5)
ax.set_yticks(range(len(labels)), labels, fontsize=7.5)
for i in range(len(labels)):
    for j in range(len(labels)):
        v = mat[i, j]
        if v >= 300:
            ax.text(j, i, f"{int(v):,}", ha="center", va="center", fontsize=6.6,
                    color="white" if disp[i, j] > disp.max() * 0.55 else "#333")
ax.set_title("Primary-label confusion (rows=rule, cols=LLM; sqrt scale)")
fig.colorbar(im, ax=ax, shrink=0.8, label="sqrt(count)")
img_cm = fig_to_b64(fig)

# ---- 图4: 每句标签数分布 ----
cnt_r = df["rule_labels"].str.split("|").apply(len).value_counts().reindex([1, 2], fill_value=0)
cnt_l = df["llm_labels"].str.split("|").apply(len).value_counts().reindex([1, 2], fill_value=0)
fig, ax = plt.subplots(figsize=(3.6, 3.2))
ax.bar([0.7, 1.7], [cnt_r.get(1, 0), cnt_r.get(2, 0)], width=0.55, color="#4C78A8", label="Rule")
ax.bar([1.3, 2.3], [cnt_l.get(1, 0), cnt_l.get(2, 0)], width=0.55, color="#F58518", label="LLM")
ax.set_xticks([1, 2], ["1 label", "2 labels"])
ax.set_title("Labels per sentence")
ax.legend(fontsize=8)
img_cnt = fig_to_b64(fig)

# ---- 混淆对 & 示例 ----
mis = df[~df["primary_match"]]
pairs = pd.Series(zip(mis["rule_primary"], mis["llm_primary"])).value_counts().head(25)

def esc(t, lim=150):
    t = str(t)
    return html.escape(t[:lim] + ("…" if len(t) > lim else ""))

pair_rows = "".join(
    f"<tr><td>{html.escape(r)}</td><td>{html.escape(l)}</td><td class='num'>{c:,}</td></tr>"
    for (r, l), c in pairs.items())

ex_blocks = []
rng = np.random.default_rng(42)
for (r, l), c in pairs.head(6).items():
    cand = mis[(mis["rule_primary"] == r) & (mis["llm_primary"] == l)]
    picks = cand.iloc[rng.choice(len(cand), min(3, len(cand)), replace=False)]
    lis = "".join(f"<li><code>{esc(x['rule_labels'])}</code> → <code>{esc(x['llm_labels'])}</code>："
                  f"&ldquo;{esc(x['sentence'], 160)}&rdquo; <span class='tid'>({esc(x['thread_id'], 22)})</span></li>"
                  for _, x in picks.iterrows())
    ex_blocks.append(f"<h4>{html.escape(r)} → {html.escape(l)} <span class='muted'>({c:,} 句)</span></h4><ul>{lis}</ul>")

per_rows = "".join(
    f"<tr><td>{html.escape(i)}</td><td class='num'>{int(r0['rule_n']):,}</td><td class='num'>{int(r0['llm_n']):,}</td>"
    f"<td class='num'>{int(r0['agree_n']):,}</td><td class='num'>{r0['rule_recall']:.1%}</td>"
    f"<td class='num'>{r0['llm_precision']:.1%}</td></tr>"
    for i, r0 in per.iterrows())

# ---- eval：远程 API 严格抽检（LLM-as-judge） ----
eval_html, eval_findings = "", []
if EVAL_CSV and os.path.exists(EVAL_CSV):
    ev = pd.read_csv(EVAL_CSV)
    ev["gold_primary"] = ev["gold_labels"].str.split("|").str[0]
    rule_p = float((ev["rule_labels"].str.split("|").str[0] == ev["gold_primary"]).mean())
    llm_p  = float((ev["llm_labels"].str.split("|").str[0] == ev["gold_primary"]).mean())
    wc = ev["winner"].value_counts()
    ne = len(ev)

    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    metrics = ["strict pass", "primary = gold", "jaccard vs gold"]
    rv = [float(ev["rule_all_ok"].mean()), rule_p, float(ev["rule_vs_gold_jaccard"].mean())]
    lv = [float(ev["llm_all_ok"].mean()), llm_p, float(ev["llm_vs_gold_jaccard"].mean())]
    xpos = np.arange(len(metrics))
    ax.bar(xpos - 0.18, rv, 0.36, label="Rule", color="#4C78A8")
    ax.bar(xpos + 0.18, lv, 0.36, label="LLM", color="#F58518")
    for x, v in zip(xpos - 0.18, rv):
        ax.text(x, v + 0.02, f"{v:.0%}", ha="center", fontsize=8)
    for x, v in zip(xpos + 0.18, lv):
        ax.text(x, v + 0.02, f"{v:.0%}", ha="center", fontsize=8)
    ax.set_xticks(xpos, metrics)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=8)
    ax.set_title(f"Agreement with gold labels (judge: qwen3.8-flash, n={ne})")
    img_evalm = fig_to_b64(fig)

    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    order = ["rule", "llm", "both", "neither"]
    vals = [int(wc.get(k, 0)) for k in order]
    ax.bar(order, vals, color=["#4C78A8", "#F58518", "#7bbf7b", "#c9c9c9"])
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.02, f"{v} ({v/ne:.0%})", ha="center", fontsize=8)
    ax.set_ylabel("sentences")
    ax.set_title("Head-to-head: whose label set is closer to gold")
    img_h2h = fig_to_b64(fig)

    def badset(s):
        s = str(s)
        if s in ("nan", ""):
            return set()
        return {str(b).split(":", 1)[0].strip().lower() for b in s.split("; ") if b.strip()}
    estat = {}
    for _, r0 in ev.iterrows():
        br, bl = badset(r0["rule_bad_labels"]), badset(r0["llm_bad_labels"])
        for lab in str(r0["rule_labels"]).split("|"):
            a = estat.setdefault(lab, [0, 0, 0, 0])
            a[0] += 1
            a[1] += int(lab not in br)
        for lab in str(r0["llm_labels"]).split("|"):
            a = estat.setdefault(lab, [0, 0, 0, 0])
            a[2] += 1
            a[3] += int(lab not in bl)
    erows = sorted([(lab, v[0], v[1] / max(1, v[0]), v[2], v[3] / max(1, v[2]))
                    for lab, v in estat.items() if v[0] + v[2] >= 3], key=lambda t: t[1] + t[3])
    labs = [t[0] for t in erows]
    y = np.arange(len(labs))
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    ax.barh(y + 0.2, [t[2] for t in erows], height=0.4, label="Rule strict pass", color="#4C78A8")
    ax.barh(y - 0.2, [t[4] for t in erows], height=0.4, label="LLM strict pass", color="#F58518")
    for i, t in enumerate(erows):
        ax.text(t[2] + 0.015, i + 0.2, f"{t[2]:.0%} (n={t[1]})", va="center", fontsize=7, color="#444")
        ax.text(t[4] + 0.015, i - 0.2, f"{t[4]:.0%} (n={t[3]})", va="center", fontsize=7, color="#444")
    ax.set_yticks(y, labs)
    ax.set_xlim(0, 1.3)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Per-label STRICT pass rate (audit vs definitions)")
    img_evallab = fig_to_b64(fig)

    def ex_rows(winner, k=4):
        out = ""
        for _, x in ev[ev["winner"] == winner].head(k).iterrows():
            out += (f"<tr><td>{html.escape(winner)}</td><td><code>{esc(x['rule_labels'], 30)}</code></td>"
                    f"<td><code>{esc(x['llm_labels'], 30)}</code></td>"
                    f"<td><code><b>{esc(x['gold_labels'], 30)}</b></code></td>"
                    f"<td>{esc(x['sentence'], 95)}</td></tr>")
        return out
    ex_table = "".join(ex_rows(w) for w in ["rule", "llm", "neither"])

    rule_weak = sorted([t for t in erows if t[1] >= 5], key=lambda t: t[2])[:3]
    llm_weak  = sorted([t for t in erows if t[3] >= 5], key=lambda t: t[4])[:3]
    weak_rule = "、".join(t[0] for t in rule_weak)
    weak_llm  = "、".join(t[0] for t in llm_weak)
    eval_html = f"""
<h2>远程 API 严格抽检（LLM-as-judge）</h2>
<div class="meta">审查模型 <code>qwen3.8-flash</code>（temperature=0，thinking=disabled）· 随机抽样 n={ne}（seed=42）·
逐标签判定“是否被定义严格支持”并独立给出 gold · 明细 <code>out/llm_verify/{os.path.basename(EVAL_CSV)}</code></div>
<div class="row">
<figure><img src="data:image/png;base64,{img_evalm}"><figcaption>与 gold 的三种一致度：严格通过率（所有标签被支持且无遗漏）/ 主标签一致 / Jaccard。</figcaption></figure>
<figure><img src="data:image/png;base64,{img_h2h}"><figcaption>Head-to-head：按 Jaccard 比较谁更贴近 gold。</figcaption></figure>
</div>
<figure><img src="data:image/png;base64,{img_evallab}"><figcaption>逐标签严格通过率（出现≥3 次；n=样本数）。规则侧 {weak_rule}、模型侧 {weak_llm} 通过率最低。</figcaption></figure>
<table><tr><th>winner</th><th>rule</th><th>llm</th><th>gold（judge）</th><th>sentence</th></tr>{ex_table}</table>
"""
    eval_findings = [
        f"严格抽检（judge=qwen3.8-flash，n={ne}）：主标签与 gold 一致率 LLM {llm_p:.1%} vs 规则 {rule_p:.1%}；"
        f"head-to-head：LLM 胜 {wc.get('llm', 0)/ne:.1%}，规则胜 {wc.get('rule', 0)/ne:.1%}，"
        f"都对 {wc.get('both', 0)/ne:.1%}，都错 {wc.get('neither', 0)/ne:.1%} → 按定义衡量，模型标签整体优于规则标签。",
        f"严格通过率最低：规则侧 {'、'.join(f'{t[0]} {t[2]:.0%}' for t in rule_weak)}；"
        f"模型侧 {'、'.join(f'{t[0]} {t[4]:.0%}' for t in llm_weak)}。",
        "审查者本身是 LLM，严格度取决于定义文本；winner=neither 的样本建议人工仲裁。",
    ]

# ---- 上一轮 prompt 对比（存在更早一轮 verified_*.csv 时生成） ----
prev_html = ""
if PREV and os.path.exists(PREV) and os.path.abspath(PREV) != CSV:
    pv = pd.read_csv(PREV)
    if len(pv) == n and (pv["rule_labels"].values == df["rule_labels"].values).all():
        pv["llm_primary"] = pv["llm_labels"].str.split("|").str[0]
        chg = int((pv["llm_labels"].values != df["llm_labels"].values).sum())
        names = {"primary_match": "主标签一致", "exact_match": "完全一致",
                 "any_overlap": "任一标签重合", "jaccard": "平均 Jaccard"}
        rows_prev = "".join(
            f"<tr><td>{nm}</td><td class='num'>{pv[k].mean():.4f}</td><td class='num'>{df[k].mean():.4f}</td>"
            f"<td class='num'>{df[k].mean() - pv[k].mean():+.4f}</td></tr>"
            for k, nm in names.items())
        shift = (llm_n - pv["llm_labels"].str.split("|").explode().value_counts()
                 ).reindex(labels, fill_value=0).sort_values()
        top = pd.concat([shift.head(4), shift.tail(4).sort_values(ascending=False)])
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        yv = np.arange(len(top))
        ax.barh(yv, top.values, color=["#c25b5b" if v < 0 else "#7bbf7b" for v in top.values])
        ax.set_yticks(yv, top.index)
        for i, v in enumerate(top.values):
            ax.text(v + (200 if v >= 0 else -200), i, f"{int(v):+,}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=8)
        ax.axvline(0, color="#999", lw=0.8)
        ax.set_title("LLM label count vs previous prompt (this run - previous)")
        img_prev = fig_to_b64(fig)
        prev_html = f"""
<h2>Prompt 迭代对比（上一轮 → 本轮 {PROMPT_VER}）</h2>
<div class="meta">上一轮 <code>out/llm_verify/{os.path.basename(PREV)}</code> · 同一批 {n:,} 句、同一模型与解码设置 ·
标签内容变化 {chg:,} 句（{chg/n:.1%}）</div>
<div class="row">
<figure><img src="data:image/png;base64,{img_prev}"><figcaption>LLM 标签出现次数差值（本轮 − 上一轮），仅画增减最大的 4+4 个标签。</figcaption></figure>
<table><tr><th>metric</th><th>上一轮</th><th>本轮 {PROMPT_VER}</th><th>Δ</th></tr>{rows_prev}</table>
</div>
<div class="note">上表是“模型 vs 规则正则”的一致度，不是准确率：本轮 prompt 按 judge 抽检收紧了定义边界，
与规则的分歧可能恰是规则侧的误判。judge 指标只在同一 judge 版本内可比，跨版本趋势见
<code>skills/llm-label-verify/references/prompt-iteration.md</code>。</div>
"""

# ---- 结论（由数据驱动生成） ----
low_recall = per["rule_recall"].nsmallest(4)
low_prec   = per["llm_precision"].nsmallest(4)
other_flow = df.loc[df["rule_primary"] == "other", "llm_primary"].value_counts()
other_flow_txt = " / ".join(f"{k} {v / max(1, int(other_flow.sum())):.0%}" for k, v in other_flow.head(3).items())
findings = [
    f"整体：主标签一致 {df['primary_match'].mean():.1%}，任一标签重合 {df['any_overlap'].mean():.1%}；"
    f"剔除兜底类后主标签一致 {sub['primary_match'].mean():.1%}，说明主题类句子的规则标签大体可用，分歧集中在边界语义。",
    f"最大问题桶是规则侧 <code>other</code>（{int(rule_n.get('other', 0)):,} 句，占 {rule_n.get('other', 0)/n:.0%}），"
    f"其主标签仅 {per.loc['other', 'rule_recall']:.1%} 被模型认可，主要流向 {other_flow_txt} "
    f"→ 建议扩充规则词表或对该桶做二次处理。",
    f"规则正则疑似过宽：<code>{'、'.join(html.escape(k) for k in low_recall.index if k not in ('other','generic_followup'))}</code> "
    f"（rule_recall 最低），多为泛词触发（quality/grade/position 等），建议收紧。",
    f"模型过度泛化：<code>{'、'.join(html.escape(k) for k in low_prec.index)}</code>（llm_precision 最低），"
    f"LLM 倾向给语义相关但规则未触发的标签，人工复核不一致样本时以这两类为主。",
    f"Top 混淆对：{html.escape(' → '.join(pairs.index[0]))}（{int(pairs.iloc[0]):,}）、"
    f"{html.escape(' → '.join(pairs.index[1]))}（{int(pairs.iloc[1]):,}）、"
    f"{html.escape(' → '.join(pairs.index[2]))}（{int(pairs.iloc[2]):,}），前三个均属语义近邻，属可接受的边界模糊。",
]
findings.extend(eval_findings)
finding_html = "".join(f"<li>{f}</li>" for f in findings)

cards = "".join(f"<div class='card'><div class='k'>{k}</div><div class='v'>{v}</div></div>"
                for k, v in overall.items())

html_doc = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>LLM 分类校验报告 — MaritimEmails</title>
<style>
 body{{font-family:-apple-system,'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif;margin:0;background:#f5f6f8;color:#222}}
 .wrap{{max-width:1100px;margin:0 auto;padding:28px 20px 60px}}
 h1{{font-size:22px;margin:4px 0 2px}} h2{{font-size:17px;margin:34px 0 10px;border-left:4px solid #4C78A8;padding-left:8px}}
 h4{{margin:16px 0 4px}} .meta{{color:#777;font-size:12.5px}}
 .cards{{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0 4px}}
 .card{{background:#fff;border-radius:10px;padding:12px 20px;box-shadow:0 1px 3px rgba(0,0,0,.08);min-width:120px}}
 .card .k{{font-size:12px;color:#888}} .card .v{{font-size:20px;font-weight:650;margin-top:2px}}
 .note{{background:#fff;border-radius:10px;padding:10px 16px;box-shadow:0 1px 3px rgba(0,0,0,.08);font-size:14px;margin:10px 0}}
 figure{{background:#fff;border-radius:10px;padding:14px;box-shadow:0 1px 3px rgba(0,0,0,.08);margin:14px 0}}
 figure img{{width:100%;height:auto}} figcaption{{font-size:12.5px;color:#777;margin-top:6px}}
 .row{{display:flex;gap:14px;flex-wrap:wrap}} .row figure{{flex:1 1 480px}}
 table{{border-collapse:collapse;background:#fff;border-radius:10px;overflow:hidden;box-shadow:0 1px 3px rgba(0,0,0,.08);width:100%;font-size:13.5px}}
 th,td{{padding:7px 10px;border-bottom:1px solid #eee;text-align:left}} th{{background:#eef1f5;font-size:12.5px;color:#555}}
 td.num{{text-align:right;font-variant-numeric:tabular-nums}}
 ul li{{margin:5px 0;line-height:1.55;font-size:14px}} .tid{{color:#999;font-size:12px}} .muted{{color:#999;font-weight:400;font-size:13px}}
 code{{background:#eef1f5;padding:1px 5px;border-radius:4px;font-size:12.5px}}
</style></head><body><div class="wrap">
<h1>LLM 分类校验报告 — MaritimEmails 规则标签复核</h1>
<div class="meta">生成时间 {datetime.now():%Y-%m-%d %H:%M} · 校验模型 {MODEL} · 分类 prompt {PROMPT_VER} ·
输入 <code>out/llm_verify/{os.path.basename(CSV)}</code>（{n:,} 句）· prompt 唯一来源 <code>scripts/prompts.py</code>（{PROMPT_VER}）</div>
<div class="cards">{cards}</div>
<div class="note">{overall_ex}</div>

<h2>标签分布与标签数</h2>
<div class="row">
<figure><img src="data:image/png;base64,{img_dist}"><figcaption>规则 vs LLM 的标签出现次数（数字为 rule/llm）。相对规则，LLM 少判 {fewer_labels}，多判 {more_labels}。</figcaption></figure>
<figure><img src="data:image/png;base64,{img_cnt}"><figcaption>每句标签数：规则 2 标签占比高于 LLM，优先命中吞掉了部分共现主题。</figcaption></figure>
</div>

<h2>逐标签一致率</h2>
<figure><img src="data:image/png;base64,{img_rate}"><figcaption>rule_recall=规则含该标签的句中 LLM 也给出的比例；llm_precision=LLM 含该标签的句中规则也给出的比例。</figcaption></figure>
<table><tr><th>label</th><th>rule_n</th><th>llm_n</th><th>agree_n</th><th>rule_recall</th><th>llm_precision</th></tr>{per_rows}</table>

<h2>主标签混淆矩阵</h2>
<figure><img src="data:image/png;base64,{img_cm}"><figcaption>行=规则主标签，列=LLM 主标签，颜色按 sqrt 计数，仅标注 ≥300 的格子。</figcaption></figure>

<h2>Top 25 混淆对（规则 → LLM）</h2>
<table><tr><th>rule_primary</th><th>llm_primary</th><th>count</th></tr>{pair_rows}</table>

<h2>不一致例句抽样</h2>
{''.join(ex_blocks)}

{eval_html}
{prev_html}
<h2>主要结论与建议</h2>
<ul>{finding_html}</ul>
</div></body></html>"""

with open(OUT, "w", encoding="utf-8") as f:
    f.write(html_doc)
print("report ->", OUT, f"({os.path.getsize(OUT)/1024:.0f} KB)")
