#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 5 步（可选）：把分析结论汇总成单文件 HTML，方便直接发人。

用法:
    $PY make_html_report.py --tag simple_chinese_emo

只读 <out>/ 下已有产物，不调 LLM：fields / distribution / label_definitions /
check_metrics(_vN) / fewshot_predictions / splits。自动做多轮对比：
`check_metrics.json`（无后缀）算最新一轮，`check_metrics_vN.json` 按版本号排历史。
产物: <out>/analysis_report.html（自包含 CSS，浏览器直接打开）。
"""
import argparse, glob, html, os, re, sys, time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODEL, read_json, resolve_out_dir

CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#1f2329;--sub:#646a73;--line:#e5e7eb;
--ok:#16a34a;--bad:#dc2626;--warn:#d97706;--accent:#2563eb}
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",
"Microsoft YaHei",sans-serif;background:var(--bg);color:var(--ink);line-height:1.65}
.wrap{max-width:1080px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 12px;
padding-left:10px;border-left:4px solid var(--accent)}
.meta{color:var(--sub);font-size:13px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:18px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px}
.card .k{font-size:12px;color:var(--sub)}.card .v{font-size:22px;font-weight:650;margin-top:2px}
.verdict{border-radius:10px;padding:12px 16px;margin:14px 0;font-weight:600}
.verdict.ok{background:#dcfce7;color:#14532d}.verdict.warn{background:#fef3c7;color:#78350f}
.verdict.bad{background:#fee2e2;color:#7f1d1d}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);
border-radius:10px;overflow:hidden;font-size:14px;margin:10px 0}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{background:#f0f3f8;font-weight:600;white-space:nowrap}tr:last-child td{border-bottom:none}
.barwrap{background:#eceef1;border-radius:4px;width:180px;height:8px}
.bar{height:8px;border-radius:4px;background:var(--accent)}
.up{color:var(--ok);font-weight:650}.down{color:var(--bad);font-weight:650}.flat{color:var(--sub)}
.pill{display:inline-block;padding:1px 10px;border-radius:999px;font-size:12px;font-weight:600}
.pill.ok{background:#dcfce7;color:#166534}.pill.bad{background:#fee2e2;color:#991b1b}
.pill.warn{background:#fef3c7;color:#92400e}.pill.info{background:#dbeafe;color:#1e40af}
.def-card{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:14px 18px;margin:10px 0}
.def-card h3{margin:0 0 6px;font-size:16px}.def-card p{margin:4px 0}
.lab{color:var(--sub);font-size:13px;font-weight:600}
.stack{display:flex;height:24px;border-radius:6px;overflow:hidden;margin:10px 0;
font-size:12px;color:#fff}
.stack div{display:flex;align-items:center;justify-content:center;overflow:hidden;white-space:nowrap}
details{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:10px 14px;margin:8px 0}summary{cursor:pointer;font-weight:600}
footer{margin-top:44px;color:var(--sub);font-size:12px}
code{background:#eef1f5;border-radius:4px;padding:1px 5px;font-size:13px}
"""
CAUSE_COLOR = {"definition_overlap": "#dc2626", "definition_gap": "#f59e0b",
               "gold_error": "#8b5cf6", "model_limit": "#3b82f6", "residual": "#6b7280"}
CAUSE_ZH = {"definition_overlap": "定义边界不清", "definition_gap": "定义措辞问题",
            "gold_error": "标注可疑", "model_limit": "模型没照做", "residual": "无法判定"}
esc = lambda x: html.escape(str(x))


def fmt_pct(x):
    return f"{100 * x:.1f}%"


def split_csv(out_dir, name):
    """新布局 splits/<name>/data.csv；兼容旧布局 splits/<name>.csv。"""
    for rel in (f"{name}/data.csv", f"{name}.csv"):
        p = os.path.join(out_dir, "splits", rel)
        if os.path.exists(p):
            return p
    return None


def load_versions(out_dir):
    """check_metrics(_vN).json -> [(版本名, dict)]，按版本升序，无后缀 = 最新。"""
    cands = glob.glob(os.path.join(out_dir, "check_metrics*.json"))
    def vname(p):
        m = re.search(r"check_metrics(?:_v(\d+))?\.json$", os.path.basename(p))
        return int(m.group(1)) if m and m.group(1) else 10 ** 6
    return [(f"v{vname(p)}" if vname(p) < 10 ** 6 else "最新", read_json(p, {})) for p in sorted(cands, key=vname)]


def verdict_html(m):
    causes = m.get("causes") or {}
    tot = sum(causes.values()) or 1
    defshare = (causes.get("definition_overlap", 0) + causes.get("definition_gap", 0)) / tot
    gold, ml = causes.get("gold_error", 0) / tot, causes.get("model_limit", 0) / tot
    if m["accuracy"] <= m["majority_baseline"]:
        return "bad", "❌ accuracy ≤ 多数类基线：按当前定义连 LLM 都复现不了，标签体系不可直接用。"
    if defshare >= 0.5:
        return "warn", (f"⚠️ 错例 {defshare:.0%} 归因于定义边界/措辞（overlap {causes.get('definition_overlap', 0)}"
                        f" + gap {causes.get('definition_gap', 0)}）：按下方混淆对补互斥条款后重测，再进入训练。")
    if gold >= 0.25:
        return "warn", f"⚠️ 错例 {gold:.0%} 是标注本身可疑：先修标注（可转 llm-label-verify），再谈改定义。"
    return "ok", (f"✅ 标签定义基本可操作（错误以模型能力为主 {ml:.0%}），可进入训练；"
                  "残余混淆对可在 prompt/训练里持续微调。")


def sec_overview(fields, dist, versions, splits_info):
    name, m = versions[-1]
    tone, txt = verdict_html(m)
    cards = [("有效样本", f"{dist.get('rows', m.get('n', 0)):,}"), ("标签数", len(m.get("per_label_metrics", {}))),
             (f"复现准确率（{name}）", fmt_pct(m["accuracy"])), ("macro-F1", f"{m['macro_f1']:.3f}"),
             ("多数类基线", fmt_pct(m["majority_baseline"])),
             ("train / test", f"{splits_info['train']:,} / {splits_info['test']:,}" if splits_info else "未切分")]
    h = ['<div class="cards">' + "".join(
        f'<div class="card"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div></div>' for k, v in cards) + "</div>"]
    h.append(f'<div class="verdict {tone}">{txt}</div>')
    return "".join(h)


def sec_distribution(dist):
    per = dist.get("per_label") or {}
    if not per:
        return ""
    rows = sum(per.values()) or 1
    mx = max(per.values()) or 1
    h = [f"<p class='meta'>归一化句子重复率 {fmt_pct(dist.get('dup_text_ratio', 0))}"
         f"｜句长均值 {dist.get('text_len_mean', '—')} 字符</p>",
         "<table><tr><th>label</th><th>样本</th><th>占比</th><th></th></tr>"]
    for lab, n in sorted(per.items(), key=lambda kv: -kv[1]):
        h.append(f"<tr><td><code>{esc(lab)}</code></td><td>{n:,}</td><td>{fmt_pct(n / rows)}</td>"
                 f"<td><div class='barwrap'><div class='bar' style='width:{100 * n / mx:.0f}%'></div></div></td></tr>")
    return "".join(h) + "</table>"


def sec_versions(versions):
    if len(versions) < 2:
        return ""
    first, last = versions[0], versions[-1]
    h = [f"<p class='meta'>对比 {esc(first[0])} → {esc(last[0])}："
         f"accuracy {fmt_pct(first[1]['accuracy'])} → {fmt_pct(last[1]['accuracy'])}，"
         f"macro-F1 {first[1]['macro_f1']:.3f} → {last[1]['macro_f1']:.3f}</p>",
         "<table><tr><th>label</th><th>F1 " + esc(first[0]) + "</th><th>F1 " + esc(last[0]) + "</th><th>Δ</th></tr>"]
    labs = sorted(set(first[1]["per_label_metrics"]) | set(last[1]["per_label_metrics"]))
    for lab in labs:
        a = first[1]["per_label_metrics"].get(lab, {}).get("f1")
        b = last[1]["per_label_metrics"].get(lab, {}).get("f1")
        d = (b or 0) - (a or 0)
        cls = "up" if d > 0.01 else ("down" if d < -0.01 else "flat")
        h.append(f"<tr><td><code>{esc(lab)}</code></td><td>{a:.2f}</td><td>{b:.2f}</td>"
                 f"<td class='{cls}'>{d:+.2f}</td></tr>")
    return "".join(h) + "</table>"


def sec_check(m):
    h = []
    causes = m.get("causes") or {}
    if causes:
        tot = sum(causes.values())
        segs = "".join(f"<div style='width:{100 * n / tot:.1f}%;background:{CAUSE_COLOR.get(c, '#6b7280')}'>"
                       f"{esc(CAUSE_ZH.get(c, c))} {n}</div>" for c, n in sorted(causes.items(), key=lambda kv: -kv[1]))
        h.append(f"<div class='stack'>{segs}</div>")
    conf = m.get("confusions") or []
    if conf:
        mx = conf[0]["n"] or 1
        h.append("<table><tr><th>gold → pred</th><th>次数</th><th></th></tr>")
        for c in conf[:8]:
            h.append(f"<tr><td><code>{esc(c['gold'])}</code> → <code>{esc(c['pred'])}</code></td><td>{c['n']}</td>"
                     f"<td><div class='barwrap'><div class='bar' style='width:{100 * c['n'] / mx:.0f}%;background:#dc2626'></div></div></td></tr>")
        h.append("</table>")
    h.append("<table><tr><th>label</th><th>样本</th><th>复现对</th><th>P</th><th>R</th><th>F1</th></tr>")
    for lab, x in sorted(m["per_label_metrics"].items(), key=lambda kv: -kv[1]["support"]):
        hit = int(round(x["recall"] * x["support"]))
        h.append(f"<tr><td><code>{esc(lab)}</code></td><td>{x['support']}</td><td>{hit}</td>"
                 f"<td>{x['precision']:.2f}</td><td>{x['recall']:.2f}</td><td>{x['f1']:.2f}</td></tr>")
    return "".join(h) + "</table>"


def sec_definitions(ldefs):
    h = []
    for lab, d in sorted(ldefs.items(), key=lambda kv: -kv[1].get("support", 0)):
        ind = d.get("induced") or {}
        badges = []
        if ind.get("revised"):
            badges.append("<span class='pill info'>已修订</span>")
        if d.get("given"):
            ag = ind.get("agreement") or "n/a"
            cls = {"same": "ok", "conflict": "bad", "broader": "warn", "narrower": "warn"}.get(ag, "")
            badges.append(f"<span class='pill {cls}'>vs 给定: {esc(ag)}</span>")
        if d.get("support", 0) < 50:
            badges.append("<span class='pill bad'>小类</span>")
        h.append(f"<div class='def-card'><h3><code>{esc(lab)}</code>（{d.get('support', 0):,} 条）"
                 + " " + " ".join(badges) + "</h3>")
        h.append(f"<p><span class='lab'>定义：</span>{esc(ind.get('definition') or d.get('given') or '（缺）')}</p>")
        for key, title in (("include", "适用"), ("exclude", "排除"), ("boundary", "边界存疑")):
            items = ind.get(key) or []
            if items:
                h.append(f"<p><span class='lab'>{title}：</span>{esc('；'.join(str(x) for x in items))}</p>")
        if ind.get("revised"):
            h.append(f"<p class='meta'>{esc(ind['revised'])}</p>")
        for ex in (d.get("examples") or [])[:1]:
            h.append(f"<p class='meta'>示例：{esc(ex[:120])}</p>")
        h.append("</div>")
    return "".join(h)


def sec_splits(out_dir):
    info, h = {}, []
    for name in ("train", "dev", "test"):
        p = split_csv(out_dir, name)
        if p:
            info[name] = sum(1 for _ in open(p, encoding="utf-8")) - 1
    rep = os.path.join(out_dir, "splits", "meta", "data_report.md")
    if not os.path.exists(rep):
        rep = os.path.join(out_dir, "splits", "data_report.md")
    if os.path.exists(rep):
        body = open(rep, encoding="utf-8").read()
        for ok, name in re.findall(r"- (PASS|FAIL) — (\w+)", body):
            cls = "ok" if ok == "PASS" else "bad"
            h.append(f"<span class='pill {cls}'>{esc(name)} {ok}</span> ")
    man = read_json(os.path.join(out_dir, "splits", "meta", "manifest.json"), {})
    if man:
        p = man.get("params", {})
        h.append(f"<p class='meta'>源文件 md5 <code>{esc((man.get('source') or {}).get('md5', '')[:12])}</code>"
                 f"｜seed={esc(p.get('seed'))} test={esc(p.get('test_size'))} dev={esc(p.get('dev_size'))}"
                 f" 去重={esc(p.get('dedup'))}｜全量元数据：<code>splits/meta/manifest.json</code></p>")
    cards = "".join(f"<div class='card'><div class='k'>{k}</div><div class='v'>{v:,}</div></div>"
                    for k, v in info.items())
    return f'<div class="cards">{cards}</div><p>{"".join(h)}</p>' if info else ""


def sec_errors(out_dir, cap=40):
    p = os.path.join(out_dir, "fewshot_predictions.csv")
    if not os.path.exists(p):
        return ""
    df = pd.read_csv(p)
    df = df[~df["correct"].astype(bool)]
    h = [f"<p class='meta'>共 {len(df)} 条错例，展示前 {min(cap, len(df))} 条（完整见 fewshot_predictions.csv）</p>"]
    for _, r in df.head(cap).iterrows():
        c = str(r.get("cause") or "")
        style = f"background:{CAUSE_COLOR.get(c, '#6b7280')};color:#fff" if c in CAUSE_COLOR else ""
        pill = f"<span class='pill' style='{style}'>{esc(CAUSE_ZH.get(c, c))}</span>" if c else ""
        h.append(f"<details><summary>{esc(r['text'][:64])} {pill}</summary>"
                 f"<p><span class='lab'>全文：</span>{esc(r['text'])}</p>"
                 f"<p><span class='lab'>gold：</span><code>{esc(r['gold'])}</code> → "
                 f"<span class='lab'>模型：</span><code>{esc(r['pred'])}</code></p>"
                 f"<p><span class='lab'>归因备注：</span>{esc(r.get('note') or '—')}</p></details>")
    return "".join(h)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--output", default="analysis_report.html")
    args = ap.parse_args()
    out_dir = resolve_out_dir(args)
    fields = read_json(os.path.join(out_dir, "fields.json"), {})
    dist = read_json(os.path.join(out_dir, "distribution.json"), {})
    ldefs = read_json(os.path.join(out_dir, "label_definitions.json"), {}).get("definitions", {})
    versions = load_versions(out_dir)
    if not versions:
        raise SystemExit("还没有 check_metrics*.json：先运行 fewshot_check.py")
    m = versions[-1][1]
    splits_info = {}
    for name in ("train", "test"):
        pp = split_csv(out_dir, name)
        if pp:
            splits_info[name] = sum(1 for _ in open(pp, encoding="utf-8")) - 1

    body = [f"<h1>文本分类数据分析报告</h1><p class='meta'>输入 <code>{esc(fields.get('input', '?'))}</code>"
            f"｜text=<code>{esc(fields.get('text_col'))}</code> label=<code>{esc(fields.get('label_col'))}</code>"
            f" group=<code>{esc(fields.get('group_col') or '无')}</code>"
            f"｜模型 <code>{esc(m.get('model', MODEL))}</code>｜生成于 {time.strftime('%Y-%m-%d %H:%M')}</p>"]
    for title, content in (("总览与结论", sec_overview(fields, dist, versions, splits_info)),
                           ("标签分布", sec_distribution(dist)),
                           ("定义修订前后对比", sec_versions(versions)),
                           ("few-shot 复现与错因", sec_check(m)),
                           ("标签定义", sec_definitions(ldefs)),
                           ("切分与泄漏检查", sec_splits(out_dir)),
                           ("错例明细", sec_errors(out_dir))):
        if content:
            body += [f"<h2>{title}</h2>", content]
    out_path = os.path.join(out_dir, args.output)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
                "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                f"<title>文本分类数据分析报告</title><style>{CSS}</style></head><body><div class='wrap'>"
                + "".join(x for x in body if x)
                + "<footer>由 text-label-analysis skill 汇总生成；数据文件位于本目录。标注为“已修订”的定义"
                  "来自人工边界修订（见 label_definitions.json 的 revision_log）。</footer>"
                  "</div></body></html>")
    print("已写出:", out_path)


if __name__ == "__main__":
    main()
