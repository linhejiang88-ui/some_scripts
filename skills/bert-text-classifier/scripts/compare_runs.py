#!/usr/bin/env python
"""横向对比同一项目下的多个 run（换 loss / label smoothing 的 ablation），产出一页 HTML。

用法：
    python compare_runs.py --project P --runs emo_full emo_ce_sm
    python compare_runs.py --project P --all --split test
读 `runs/<run>/eval_<split>.json` + `config.json`，所以要先跑 eval_bert.py。
注意 primary 的 exact 是 accuracy、multilabel 的是 subset accuracy，两者不同量纲，脚本会自动标注。
"""
import argparse
import glob
import json
import os
import time

from common import read_json, reports_dir_for, runs_roots, write_json

COLS = [("exact_match", "exact", "max"), ("macro_f1", "macro-F1", "max"),
        ("weighted_f1", "weighted-F1", "max"), ("ece", "ECE", "min"),
        ("brier", "Brier", "min"), ("mean_confidence", "置信度", "max")]


def discover(project, split, names=None):
    """收集带 eval_<split>.json 的 run；显式 --runs 时缺产物就报错，别静默漏。"""
    rows, missing = [], []
    for root in runs_roots(project):
        for d in sorted(glob.glob(os.path.join(root, "*"))):
            name = os.path.basename(d)
            if names and name not in names:
                continue
            eval_path = os.path.join(d, f"eval_{split}.json")
            if not os.path.isfile(eval_path) or not os.path.isdir(os.path.join(d, "model")):
                continue
            ev = read_json(eval_path)
            cfg = read_json(os.path.join(d, "config.json"), {}) or {}
            mode = ev.get("mode") or cfg.get("mode") or "primary"
            rows.append({"run": name, "dir": d, "mode": mode, "split": ev.get("split", split),
                         "loss": cfg.get("loss") or ("bce" if mode == "multilabel" else "ce"),
                         "smoothing": cfg.get("label_smoothing") or 0,
                         "n": ev.get("n"), **ev.get("summary", {}), **ev.get("calibration", {})})
    if names:
        missing = [x for x in names if x not in {r["run"] for r in rows}]
    return rows, missing


def mark_best(rows):
    """每列最优值加粗：accuracy 越高越好，ECE/Brier 越低越好。"""
    best = {}
    for key, _, direction in COLS:
        vals = [r.get(key) for r in rows if isinstance(r.get(key), (int, float))]
        if vals:
            best[key] = max(vals) if direction == "max" else min(vals)
    return best


def render_html(rows, best, out_path, project, split):
    import html as _html
    esc = lambda x: _html.escape(str(x))  # noqa: E731
    mixed = len({r["mode"] for r in rows}) > 1
    head = ("<!doctype html><html lang=zh><meta charset=utf-8>"
            f"<title>loss 对比 {esc(project)}/{esc(split)}</title><style>"
            ":root{--bg:#f6f7f9;--card:#fff;--ink:#1f2329;--sub:#646a73;--line:#e5e7eb;--accent:#2563eb}"
            "body{margin:0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC',"
            "'Microsoft YaHei',sans-serif;background:var(--bg);color:var(--ink);line-height:1.6}"
            ".wrap{max-width:1080px;margin:0 auto;padding:32px 20px 64px}h1{font-size:24px;margin:0 0 4px}"
            ".meta{color:var(--sub);font-size:13px}table{width:100%;border-collapse:collapse;"
            "background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden;font-size:14px}"
            "th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}"
            "th{background:#f0f3f8}tr:last-child td{border-bottom:none}td.n{text-align:right}"
            ".best{color:var(--accent);font-weight:650}.note{background:#fef3c7;color:#78350f;"
            "border-radius:10px;padding:10px 14px;margin:14px 0;font-size:13px}"
            "a{color:var(--accent)}footer{margin-top:28px;color:var(--sub);font-size:12px}</style><div class=wrap>")
    cols = "".join(f"<th>{esc(lbl)}</th>" for _, lbl, _ in COLS)
    body = [f"<h1>Loss 对比：{esc(project)} / {esc(split)}</h1>",
            f"<p class=meta>{len(rows)} 个 run｜n={esc(rows[0]['n']) if rows else '—'}｜"
            f"生成于 {time.strftime('%Y-%m-%d %H:%M')}｜蓝=该列最优｜同一数据切分、同 seed 才可直接横比</p>"]
    if mixed:
        body.append("<div class=note>⚠️ 表里混了 mode：multilabel 的 exact 是 <b>subset accuracy</b>，"
                    "与 primary 的 accuracy 不同量纲，只比 macro-F1 / ECE / Brier。</div>")
    body.append(f"<table><tr><th>run</th><th>loss</th><th>smoothing</th><th>mode</th>{cols}<th>报告</th></tr>")
    for r in rows:
        tds = []
        for key, _, _ in COLS:
            v = r.get(key)
            cls = " class='n best'" if v is not None and v == best.get(key) else " class='n'"
            tds.append(f"<td{cls}>{'' if v is None else format(v, '.4f')}</td>")
        rel = os.path.relpath(os.path.join(r["dir"], f"eval_{split}.html"), os.path.dirname(out_path))
        body.append(f"<tr><td>{esc(r['run'])}</td><td>{esc(r['loss'])}</td>"
                    f"<td>{esc(r['smoothing'])}</td><td>{esc(r['mode'])}</td>{''.join(tds)}"
                    f"<td><a href='{esc(rel)}'>eval</a></td></tr>")
    body.append("</table>")
    body.append("<footer>ECE=期望校准误差（越低越可信）；Brier=多类均方误差；"
                "置信度=平均 max-softmax（multilabel 为预测侧概率）。口径见 references/losses.md。</footer>")
    body.append("</div>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(head + "".join(body))
    return out_path


def main():
    ap = argparse.ArgumentParser(description="对比多个 run 的 loss/校准结果")
    ap.add_argument("--project", default=None)
    ap.add_argument("--runs", nargs="*", default=None, help="缺省配合 --all 取全部有 eval 产物的 run")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if not a.runs and not a.all:
        raise SystemExit("要么 --runs a b c，要么 --all")

    rows, missing = discover(a.project, a.split, a.runs)
    if missing:
        raise SystemExit(f"这些 run 没有 eval_{a.split}.json：{', '.join(missing)}；先跑 eval_bert.py")
    if not rows:
        raise SystemExit(f"没找到带 eval_{a.split}.json 的 run，搜索根：{' '.join(runs_roots(a.project))}")
    rows.sort(key=lambda r: (-(r.get("macro_f1") or 0), r["run"]))
    best = mark_best(rows)

    print(f"\n== loss 对比 / {a.project or 'default'} / {a.split}  n={rows[0]['n']} ==")
    print(f"{'run':16s}{'loss':10s}{'ls':>6s}{'mode':>12s}" +
          "".join(f"{lbl:>13s}" for _, lbl, _ in COLS))
    print("-" * 94)
    for r in rows:
        cells = "".join(f"{(r.get(k) if r.get(k) is not None else float('nan')):>13.4f}" for k, _, _ in COLS)
        print(f"{r['run']:16s}{r['loss']:10s}{str(r['smoothing']):>6s}{r['mode']:>12s}{cells}")
    print("-" * 94)
    print("  " + "｜".join(f"{lbl}最优 "
                          + ",".join(r["run"] for r in rows if r.get(key) == best.get(key))
                          for key, lbl, _ in COLS if best.get(key) is not None))

    first = rows[0]["dir"]
    out = a.out or os.path.join(reports_dir_for(first, a.project), f"loss_compare_{a.split}.html")
    write_json(os.path.join(os.path.dirname(out), f"loss_compare_{a.split}.json"),
               [{"run": r["run"], "loss": r["loss"], "smoothing": r["smoothing"], "mode": r["mode"],
                 **{k: r.get(k) for k, _, _ in COLS}} for r in rows])
    print("已写出:", render_html(rows, best, out, a.project, a.split))


if __name__ == "__main__":
    main()
