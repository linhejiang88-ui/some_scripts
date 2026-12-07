#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评测已训练的分类器：逐类 P/R/F1、基线对比、混淆 Top-K、错例导出。

用法:
    ./eval_bert.py                                   # 最新 run 在 test 上评测
    ./eval_bert.py --model full --split dev
    ./eval_bert.py --model full --input out/llm_verify/verified_v3.csv --label-col rule_labels
        ^ 拿模型预测去对另一套标签（规则标签），看蒸馏后到底更像谁

产物（写在 out/text_classify/<project>/runs/<run-name>/ 下）:
    eval_<split>.json     指标 + 混淆 + 元信息
    errors_<split>.csv    错例（gold/pred/text，最多 --max-errors 行）
    eval_<split>.html     单文件评测报告（自包含 CSS，可直接发人）

口径与训练完全一致：labels/max_len/mode 从 model/label_map.json 读，不重新 sorted() 一遍。
"""
import argparse, glob, os, sys, time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DEF_TEXT_COL, calibration_metrics, find_run, legacy_hint, load_spec, prf_report,
                    print_report, project_name, read_json, resolve_data_dir, resolve_label_col,
                    runs_roots, set_seed,
                    top_confusions, write_json)
from train_bert import HF_ENV, encode, evaluate, load_kwargs, make_loader, targets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="run 名或模型目录；缺省取 runs/ 下最新")
    ap.add_argument("--project", default=None, help="项目名；缺省读 model/label_map.json 里的 project")
    ap.add_argument("--data-dir", default=None, help="缺省按 <out>/<project>/data 推导（与 --input 二选一）")
    ap.add_argument("--split", default="test", choices=["train", "dev", "test"])
    ap.add_argument("--input", default=None, help="改评任意 CSV（需含文本列/标签列）")
    ap.add_argument("--text-col", default=DEF_TEXT_COL)
    ap.add_argument("--label-col", default=None, help="缺省沿用训练时的标签列（model/label_map.json 里记的）")
    ap.add_argument("--compare-col", default="rule_labels",
                    help="额外统计与该列的一致率（可与训练标签不同源）；留空跳过")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=None, help="缺省用训练时的 max_len")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="fp32", choices=["auto", "fp32", "bf16", "fp16"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-errors", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    for key, value in HF_ENV.items():
        os.environ.setdefault(key, value)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    set_seed(args.seed)
    model_dir = find_run(args.model or latest_run(args.project), args.project)
    run_dir = args.out_dir or (os.path.dirname(model_dir) if os.path.basename(model_dir) == "model" else model_dir)
    spec = load_spec(model_dir)
    labels, mode = spec["labels"], spec.get("mode", "primary")
    project = args.project or spec.get("project")
    if not args.data_dir:
        args.data_dir = resolve_data_dir(project)
    label2id = {l: i for i, l in enumerate(labels)}
    max_len = args.max_len or spec.get("max_len", 64)
    threshold = spec.get("threshold", 0.5)
    device = torch.device(args.device) if args.device != "auto" else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    scope = "input" if args.input else args.split
    print(f"model={model_dir} mode={mode} max_len={max_len} device={device} split={scope}")

    if args.input:
        df = pd.read_csv(args.input)
        label_col = resolve_label_col(df.columns, args.label_col or spec.get("label_col") or "labels")
        df["text"] = df[args.text_col].astype(str)
        df["labels"] = df[label_col].astype(str)
        df["primary"] = df["labels"].str.split("|").str[0].str.lower()
    else:
        df = pd.read_csv(os.path.join(args.data_dir, f"{args.split}.csv"))
        label_col = args.label_col or "labels"
    tag = scope
    if args.label_col and args.label_col in df.columns:
        df["labels"] = df[args.label_col].astype(str)
        df["primary"] = df["labels"].str.split("|").str[0].str.lower()
    df = df[df["primary"].isin(label2id) & (df["labels"].map(len) > 0)].reset_index(drop=True)
    if args.limit:
        df = df.sample(min(len(df), args.limit), random_state=args.seed).reset_index(drop=True)
    df["label_list"] = df["labels"].map(lambda v: [l for l in str(v).split("|") if l in label2id])
    if df.empty:
        raise SystemExit(f"没有可评测的行（标签列 {label_col} 与 label_map 无交集？）")

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).to(device).eval()
    loader = make_loader(encode(df["text"].tolist(), tok, max_len), targets(df, label2id, mode),
                         args.batch_size, False, mode, 0)
    t0 = time.time()
    golds, preds, probs = evaluate(model, loader, mode, threshold, device,
                                   lambda: torch.autocast(device_type=device.type, dtype=torch.float32, enabled=False),
                                   return_probs=True)
    report = prf_report(golds, preds, labels)
    cal = calibration_metrics(golds, probs, mode, threshold=threshold)
    confusions = top_confusions(golds, preds, labels, k=15)
    print_report(report, f"{os.path.basename(run_dir)} / {tag}  n={report['n']}")
    print(f"校准：ECE={cal['ece']} Brier={cal['brier']} 平均置信度={cal['mean_confidence']}"
          f"（ECE 越低越可信；换 loss 时 accuracy 接近就看这列）")

    extras = {}
    if args.compare_col and args.compare_col in df.columns:
        cmp_primary = df[args.compare_col].astype(str).str.split("|").str[0].str.lower()
        pred_primary = [labels[max(range(len(labels)), key=lambda i: p[i])] if any(p) else "none" for p in preds]
        agree_model = sum(a == b for a, b in zip(cmp_primary, pred_primary)) / len(df)
        agree_rule_llm = sum(a == b for a, b in zip(cmp_primary, df["primary"])) / len(df)
        extras["compare_col"] = {"column": args.compare_col, "model_agreement": round(agree_model, 4),
                                 "rule_vs_train_label": round(agree_rule_llm, 4)}
        print(f"\n与 {args.compare_col} 主标签一致率：model={agree_model:.4f} | "
              f"train标签({label_col}) vs {args.compare_col}={agree_rule_llm:.4f}")
    elif args.compare_col:
        print(f"[skip] 输入里没有 {args.compare_col} 列，跳过交叉一致率（--compare-col 传空可静音）")

    err_rows = []
    for i, (g, p) in enumerate(zip(golds, preds)):
        if g != p:
            hit = [labels[j] for j, v in enumerate(g) if v]
            got = [labels[j] for j, v in enumerate(p) if v]
            err_rows.append({"id": df["id"].iloc[i] if "id" in df.columns else i,
                             "gold": "|".join(hit), "pred": "|".join(got) or "none",
                             "text": df["text"].iloc[i]})
            if len(err_rows) >= args.max_errors:
                break
    pd.DataFrame(err_rows).to_csv(os.path.join(run_dir, f"errors_{tag}.csv"), index=False)
    write_json(os.path.join(run_dir, f"eval_{tag}.json"),
               {"model_dir": model_dir, "run": os.path.basename(run_dir), "split": tag,
                "project": project or project_name(),
                "n": report["n"], "mode": mode, "elapsed_sec": round(time.time() - t0, 1),
                "summary": {k: report[k] for k in ("exact_match", "macro_f1", "weighted_f1",
                                                   "hamming_loss", "majority_baseline", "majority_label")},
                "confusions": confusions, "calibration": cal, **extras})
    info = {"run": os.path.basename(run_dir), "project": project or project_name(), "model_dir": model_dir,
            "base_model": spec.get("base_model", ""), "split": tag, "mode": mode, "max_len": max_len,
            "threshold": threshold, "device": str(device), "elapsed": round(time.time() - t0, 1),
            "report": report, "confusions": confusions, "calibration": cal, "extras": extras, "errors": err_rows,
            "history": read_json(os.path.join(run_dir, "history.json"), []),
            "best_epoch": ((read_json(os.path.join(run_dir, "metrics.json"), {}) or {}).get("best") or {}).get("epoch")}
    render_eval_html(os.path.join(run_dir, f"eval_{tag}.html"), info)
    print(f"已写出: {run_dir}/eval_{tag}.json | eval_{tag}.html | errors_{tag}.csv（{len(err_rows)} 行）")
    if report["exact_match"] <= report["majority_baseline"]:
        print("[warn] exact 未过 majority 基线，见 ../references/pitfalls.md")


def latest_run(project=None):
    cands = [d for r in runs_roots(project) for d in glob.glob(os.path.join(r, "*", "model", "label_map.json"))]
    if not cands:
        where = f"（项目 {project}）" if project else "（含旧平铺 runs/）"
        raise SystemExit(f"没有任何可用的 runs 产物{where}，先跑 train_bert.py"
                         + (legacy_hint() if project else ""))
    return os.path.dirname(max(cands, key=os.path.getmtime))


HTML_CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#1f2329;--sub:#646a73;--line:#e5e7eb;--accent:#2563eb}
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
background:var(--bg);color:var(--ink);line-height:1.6}
.wrap{max-width:1000px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:34px 0 12px;padding-left:10px;border-left:4px solid var(--accent)}
.meta{color:var(--sub);font-size:13px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin:18px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px}
.card .k{font-size:12px;color:var(--sub)}.card .v{font-size:22px;font-weight:650;margin-top:2px}
.verdict{border-radius:10px;padding:12px 16px;margin:14px 0;font-weight:600}
.verdict.ok{background:#dcfce7;color:#14532d}.verdict.warn{background:#fef3c7;color:#78350f}.verdict.bad{background:#fee2e2;color:#7f1d1d}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;
overflow:hidden;font-size:14px;margin:10px 0}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{background:#f0f3f8;font-weight:600;white-space:nowrap}tr:last-child td{border-bottom:none}
tr.best td{background:#eff6ff;font-weight:650}
.barwrap{background:#eceef1;border-radius:4px;width:160px;height:8px}
.bar{height:8px;border-radius:4px;background:var(--accent)}
.pill{display:inline-block;padding:1px 10px;border-radius:999px;font-size:12px;font-weight:600}
.pill.ok{background:#dcfce7;color:#166534}.pill.bad{background:#fee2e2;color:#991b1b}
details{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;margin:8px 0}
summary{cursor:pointer}footer{margin-top:40px;color:var(--sub);font-size:12px}
.eid{color:var(--sub);font-size:12px;margin-left:10px}
code{background:#eef1f5;border-radius:4px;padding:1px 5px;font-size:13px}
"""


def render_eval_html(path, info, max_examples=50):
    """把本次 eval 结果渲染成自包含 HTML（指标/逐类/混淆/epoch 历史/错例）。"""
    import html as _html
    esc = lambda x: _html.escape(str(x))
    r = info["report"]
    # 多标签的 exact 是 subset accuracy，和 primary 的 accuracy 不同量纲，报告里要标出来
    exact_label = "exact(subset)" if info.get("mode") == "multilabel" else "exact"
    acc_ok = r["exact_match"] > r["majority_baseline"]
    if r["exact_match"] <= r["majority_baseline"]:
        tone, vtxt = "bad", f"❌ {exact_label} 未过多数类基线：模型没学到东西（排查见 references/pitfalls.md）。"
    elif r["exact_match"] < 0.8:
        tone, vtxt = "warn", f"⚠️ {exact_label} {r['exact_match']:.1%} 已过基线但偏低：看错例分型决定是修标签还是调训练。"
    else:
        tone, vtxt = "ok", f"✅ {exact_label} {r['exact_match']:.1%} / macro-F1 {r['macro_f1']:.3f}，显著高于基线 {r['majority_baseline']:.1%}。"
    out = [f"<h1>BERT 分类评测：{esc(info['run'])} / {esc(info['split'])}</h1>",
           f"<p class='meta'>project <code>{esc(info['project'])}</code>｜底座 <code>{esc(info['base_model'] or '—')}</code>"
           f"｜mode <code>{esc(info['mode'])}</code>｜max_len {esc(info['max_len'])}｜device {esc(info['device'])}"
           f"｜用时 {esc(info['elapsed'])}s｜best epoch {esc(info.get('best_epoch') or '—')}｜生成于 {time.strftime('%Y-%m-%d %H:%M')}</p>",
           f"<div class='verdict {tone}'>{vtxt}</div>",
           "<div class='cards'>" + "".join(f"<div class='card'><div class='k'>{k}</div><div class='v'>{v}</div></div>"
                                          for k, v in (("n", f"{r['n']:,}"), (exact_label, f"{r['exact_match']:.4f}"),
                                                        ("macro-F1", f"{r['macro_f1']:.4f}"),
                                                        ("weighted-F1", f"{r['weighted_f1']:.4f}"),
                                                        ("基线", f"{r['majority_baseline']:.1%} ({r['majority_label']})"),
                                                        ("hamming", f"{r['hamming_loss']:.4f}"))) + "</div>"]
    ex = info.get("extras") or {}
    if "compare_col" in ex:
        c = ex["compare_col"]
        out.append("<h2>与外部标签一致率</h2>"
                   f"<p>模型 vs <code>{esc(c['column'])}</code> 主标签一致率 <b>{c['model_agreement']:.1%}</b>"
                   f"｜训练标签 vs <code>{esc(c['column'])}</code> <b>{c['rule_vs_train_label']:.1%}</b>"
                   "（蒸馏更接近谁、天花板在哪）</p>")
    cal = info.get("calibration") or {}
    if cal:
        gap = cal["accuracy_or_posrate"] - cal["mean_confidence"]
        tone = "ok" if cal["ece"] <= 0.05 else ("warn" if cal["ece"] <= 0.1 else "bad")
        bias = "过度自信" if gap < -0.02 else ("自信不足" if gap > 0.02 else "基本一致")
        out.append("<h2>校准（说几成把握、就有几成对）</h2>"
                   "<div class='cards'>" + "".join(
                       f"<div class='card'><div class='k'>{k}</div><div class='v'>{v}</div></div>"
                       for k, v in (("ECE", f"{cal['ece']:.4f}"), ("Brier", f"{cal['brier']:.4f}"),
                                    ("平均置信度", f"{cal['mean_confidence']:.1%}"),
                                    ("实际命中率", f"{cal['accuracy_or_posrate']:.1%}"))) + "</div>")
        out.append(f"<div class='verdict {tone}'>ECE {cal['ece']:.3f} → 平均置信度比实际命中率"
                   f"高 {abs(gap):.1%}（{bias}）。换 loss / 加 label smoothing 主要就体现在这一列。</div>")
        if cal.get("bins"):
            out.append("<table><tr><th>置信度区间</th><th>n</th><th>平均置信度</th><th>实际准确率</th><th>偏差</th></tr>")
            for b in cal["bins"]:
                d = b["acc"] - b["conf"]
                out.append(f"<tr><td>{b['lo']:.2f}–{b['hi']:.2f}</td><td>{b['n']}</td>"
                           f"<td>{b['conf']:.1%}</td><td>{b['acc']:.1%}</td>"
                           f"<td>{d:+.1%}</td></tr>")
            out.append("</table><p class='meta'>偏差为正 = 该区间比模型自称的更准（保守），为负 = 过度自信。</p>")
    hist = info.get("history") or []
    if hist:
        out.append("<h2>训练历史（dev）</h2><table><tr><th>epoch</th><th>loss</th><th>secs</th>"
                   "<th>exact</th><th>macro-F1</th></tr>")
        for hrow in hist:
            cls = " class='best'" if hrow.get("epoch") == info.get("best_epoch") else ""
            out.append(f"<tr{cls}><td>{hrow.get('epoch')}</td><td>{hrow.get('loss')}</td><td>{hrow.get('secs')}</td>"
                       f"<td>{hrow.get('exact_match', 0):.4f}</td><td>{hrow.get('macro_f1', 0):.4f}</td></tr>")
        out.append("</table>")
    per = r["per_label"]
    mx = max((m["f1"] for m in per.values()), default=1) or 1
    out.append("<h2>逐类指标</h2><table><tr><th>label</th><th>support</th><th>pred</th><th>P</th><th>R</th><th>F1</th><th></th></tr>")
    for lab, m in sorted(per.items(), key=lambda kv: -kv[1]["support"]):
        out.append(f"<tr><td><code>{esc(lab)}</code></td><td>{m['support']}</td><td>{m['pred_n']}</td>"
                   f"<td>{m['precision']:.3f}</td><td>{m['recall']:.3f}</td><td>{m['f1']:.3f}</td>"
                   f"<td><div class='barwrap'><div class='bar' style='width:{100 * m['f1'] / mx:.0f}%'></div></div></td></tr>")
    out.append("</table>")
    conf = [c for c in info["confusions"] if c["n"] > 0]
    if conf:
        cmx = conf[0]["n"] or 1
        out.append("<h2>Top 混淆</h2><table><tr><th>gold → pred</th><th>n</th><th></th></tr>")
        for c in conf[:15]:
            out.append(f"<tr><td><code>{esc(c['gold'])}</code> → <code>{esc(c['pred'])}</code></td><td>{c['n']}</td>"
                       f"<td><div class='barwrap'><div class='bar' style='width:{100 * c['n'] / cmx:.0f}%;background:#dc2626'></div></div></td></tr>")
        out.append("</table>")
    errs = info.get("errors") or []
    if errs:
        grouped = sorted(errs, key=lambda e: (e["gold"], e["pred"], str(e["text"])))
        out.append(f"<h2>错例（按 真实→预测 分组，展示前 {min(max_examples, len(grouped))} / {len(grouped)} 条，"
                   f"完整见 errors_{esc(info['split'])}.csv）</h2>")
        for e in grouped[:max_examples]:
            out.append(f"<details><summary><code>{esc(e['gold'])}</code> → <code>{esc(e['pred'])}</code>"
                       f"<span class='eid'>#{esc(e.get('id'))}</span></summary><p>{esc(e['text'])}</p></details>")
    out.append(f"<footer>model_dir: <code>{esc(info['model_dir'])}</code>｜数据口径以 model/label_map.json 为准｜"
               "同目录另有 eval_*.json / errors_*.csv</footer>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
                "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                f"<title>eval {esc(info['run'])}/{esc(info['split'])}</title><style>{HTML_CSS}</style>"
                "</head><body><div class='wrap'>" + "".join(out) + "</div></body></html>")


if __name__ == "__main__":
    main()
