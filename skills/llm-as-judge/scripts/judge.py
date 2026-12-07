#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LLM-as-judge CLI：用远程 judge 模型（默认 qwen3.8-flash）给 CSV/JSONL 逐条判定并出汇总。

三种模式：
    pointwise  单条按 rubric 打分（逐 criterion + overall + verdict + issues + reason）
    pairwise   A/B 两版输出对比（默认两个位置各判一次，翻转即记 tie，量化 position bias）
    reference  与 gold 对照判对错（correct + score + error_type + reason）

用法：
    PY=/root/miniconda3/envs/py312/bin/python
    $PY judge.py --input items.csv --rubric ../assets/rubric_answer_quality.json --tag demo
    $PY judge.py --input ab.csv --mode pairwise --text-col out_a --text-col-b out_b --tag ab1
    $PY judge.py --input pred.csv --mode reference --text-col prediction --reference-col gold --tag ref1
    $PY judge.py --input items.csv --sample 50 --print-prompt          # 只看 prompt，不调 API
    $PY judge.py --text "待评文本" --criteria "correctness: 事实是否准确"   # 单条即席判定，结果打到 stdout

环境变量：LLM_API_KEY（缺省解析 repo 根 AGENTS.md）、LLM_JUDGE_BASE/LLM_JUDGE_MODEL、JUDGE_OUT。
产物：<repo>/out/llm_judge/<tag>/{judged_<tag>.csv, summary_<tag>.md, ckpt_<tag>.jsonl, run_meta_<tag>.json}
"""
import argparse, json, os, re, sys, time
from collections import Counter, defaultdict
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import judge_lib as J  # noqa: E402


def slug(name):
    return re.sub(r"[^0-9a-zA-Z_]+", "_", str(name)).strip("_").lower() or "criterion"


def clamp(value, lo, hi):
    try:
        return max(lo, min(hi, float(value)))
    except (TypeError, ValueError):
        return None


def parse_pointwise(text, rubric):
    """模型回复 -> {scores:{}, overall, verdict, issues, reason}；解析失败返回 error 字段。"""
    obj = J.parse_json(text)
    lo, hi = rubric["scale"]["min"], rubric["scale"]["max"]
    names = [c["name"] for c in rubric["criteria"]] or ["overall"]
    if not isinstance(obj, dict):
        return {"error": "PARSE_FAILED"}
    raw_scores = obj.get("scores") if isinstance(obj.get("scores"), dict) else {}
    scores = {}
    for name in names:
        val = clamp(raw_scores.get(name, obj.get(name)), lo, hi)
        if val is not None:
            scores[name] = round(val, 2)
    overall = clamp(obj.get("overall"), lo, hi)
    if overall is None and scores:
        weights = {c["name"]: c.get("weight", 1) for c in rubric["criteria"]} or {}
        num = sum(v * float(weights.get(k, 1) or 1) for k, v in scores.items())
        den = sum(float(weights.get(k, 1) or 1) for k in scores) or 1
        overall = round(num / den, 2)
    verdict = str(obj.get("verdict", "")).strip().lower()
    if verdict not in ("pass", "fail"):
        verdict = "pass" if (overall is not None and overall >= J.pass_threshold(rubric)) else "fail"
    issues = obj.get("issues")
    issues = [str(i) for i in issues if str(i).strip()] if isinstance(issues, list) else (
        [str(issues)] if issues else [])
    return {"scores": scores, "overall": overall, "verdict": verdict,
            "issues": issues, "reason": str(obj.get("reason", "")).strip(),
            "error": "" if scores or overall is not None else "NO_SCORES"}


def parse_pairwise(text, rubric, swapped=False):
    obj = J.parse_json(text)
    lo, hi = rubric["scale"]["min"], rubric["scale"]["max"]
    if not isinstance(obj, dict):
        return {"error": "PARSE_FAILED"}
    raw = obj.get("scores") if isinstance(obj.get("scores"), dict) else {}
    scores = {}
    for name in [c["name"] for c in rubric["criteria"]] or ["overall"]:
        entry = raw.get(name)
        if isinstance(entry, dict):
            pair = {k: clamp(entry.get(k), lo, hi) for k in ("a", "b")}
            if pair["a"] is not None or pair["b"] is not None:
                scores[name] = pair
    winner = str(obj.get("winner", "")).strip().lower()
    if winner in ("tie", "draw", "equal", "same"):
        winner = "tie"
    elif winner not in ("a", "b"):
        winner = ""
    if swapped:                                            # 位置交换：槽位 a/b 映射回原始 A/B
        winner = {"a": "b", "b": "a", "tie": "tie", "": ""}[winner]
        scores = {k: {"a": v.get("b"), "b": v.get("a")} for k, v in scores.items()}
    return {"scores": scores, "winner": winner, "reason": str(obj.get("reason", "")).strip(),
            "error": "" if winner else "NO_WINNER"}


def parse_reference(text, rubric):
    obj = J.parse_json(text)
    if not isinstance(obj, dict):
        return {"error": "PARSE_FAILED"}
    lo, hi = rubric["scale"]["min"], rubric["scale"]["max"]
    error_type = str(obj.get("error_type", "")).strip().lower()
    if error_type not in ("none", "partial", "missing", "wrong", "extra", "format"):
        error_type = "none" if obj.get("correct") is True else "wrong"
    correct = obj.get("correct")
    correct = bool(correct) if isinstance(correct, bool) else (error_type == "none")
    score = clamp(obj.get("score"), lo, hi)
    return {"correct": correct, "score": score, "error_type": error_type,
            "reason": str(obj.get("reason", "")).strip(), "error": ""}


def col_of(df, args, mode):
    """按模式定位需要的列：显式参数优先，其次按常见列名猜（pairwise 认 x_a/x_b 同词干对）。"""
    id_col = J.detect_col(df, ["id", "row_id", "uid", "key"], args.id_col, what="id-col")
    b_col = ref_col = None
    if mode == "pairwise":
        text_col, b_col = J.detect_pair_cols(df, args.text_col, args.text_col_b, exclude=(id_col,))
    else:
        text_col = J.detect_col(df, J.TEXT_COL_CANDIDATES, args.text_col, required=True,
                                what="text-col", exclude=(id_col,))
        if mode == "reference":
            ref_col = J.detect_col(df, J.REF_COL_CANDIDATES, args.reference_col, required=True,
                                   what="reference-col", exclude=(id_col, text_col))
    if ref_col == text_col or b_col == text_col:
        sys.exit("待判列与对照列不能是同一列，请用 --text-col / --reference-col 显式指定")
    context_col = J.detect_col(df, J.CONTEXT_COL_CANDIDATES, args.context_col, what="context-col",
                               exclude=(id_col, text_col, b_col, ref_col))
    return {"text": text_col, "b": b_col, "context": context_col, "reference": ref_col, "id": id_col}


def build_jobs(df, cols, rubric, mode, swap):
    """-> (jobs, index_map)；index_map[key] = (df 位置, 是否交换位置)。"""
    h = J.rubric_hash(rubric)
    jobs, index_map = [], {}
    for pos, (_, row) in enumerate(df.iterrows()):
        text = str(row[cols["text"]] if cols["text"] else "")
        text_b = str(row[cols["b"]]) if cols["b"] else None
        context = str(row[cols["context"]]) if cols["context"] else None
        reference = str(row[cols["reference"]]) if cols["reference"] else None
        rid = str(row[cols["id"]]) if cols["id"] else str(df.index[pos])
        if mode == "pairwise":
            for swapped in ([False, True] if swap else [False]):
                first, second = (text_b, text) if swapped else (text, text_b)
                key = f"{rid}::{h}::{'rev' if swapped else 'fwd'}"
                jobs.append((key, J.build_messages(rubric, first, second, context, reference)))
                index_map[key] = (pos, swapped)
        else:
            key = f"{rid}::{h}"
            jobs.append((key, J.build_messages(rubric, text, None, context, reference)))
            index_map[key] = (pos, False)
    return jobs, index_map


def apply_results(df, results, index_map, rubric, mode, keep_raw=True):
    """把判定结果摊平成 judge_* 列；pairwise 合并两个位置的结论（翻转 → tie）。"""
    n = len(df)
    cols = defaultdict(lambda: [None] * n)
    fwd, rev = {}, {}
    for key, (pos, swapped) in index_map.items():
        rec = results.get(key) or {"text": J.ERROR_PREFIX + " 未执行", "pt": 0, "ct": 0}
        text = str(rec.get("text", ""))
        if text.startswith(J.ERROR_PREFIX):
            cols["judge_error"][pos] = text[len(J.ERROR_PREFIX):].strip()[:200]
            continue
        if mode == "pointwise":
            parsed = parse_pointwise(text, rubric)
            for name, val in (parsed.get("scores") or {}).items():
                cols[f"judge_score_{slug(name)}"][pos] = val
            for field in ("overall", "verdict", "reason", "error"):
                if parsed.get(field) not in (None, ""):
                    cols[f"judge_{field}" if field != "overall" else "judge_overall"][pos] = parsed[field]
            if parsed.get("issues"):
                cols["judge_issues"][pos] = " | ".join(parsed["issues"])
        elif mode == "reference":
            parsed = parse_reference(text, rubric)
            for field in ("correct", "score", "error_type", "reason", "error"):
                if parsed.get(field) not in (None, ""):
                    cols[f"judge_{field}"][pos] = parsed[field]
        else:
            parsed = parse_pairwise(text, rubric, swapped=swapped)
            (rev if swapped else fwd)[pos] = parsed
        if parsed.get("error"):
            cols["judge_error"][pos] = parsed["error"]
        cols["judge_tokens"][pos] = (cols["judge_tokens"][pos] or 0) + rec.get("pt", 0) + rec.get("ct", 0)
        if keep_raw:
            slot = "judge_raw_rev" if (mode == "pairwise" and swapped) else "judge_raw"
            cols[slot][pos] = text if not cols[slot][pos] else f"{cols[slot][pos]}\n---\n{text}"

    if mode == "pairwise":
        for pos in range(n):
            a, b = fwd.get(pos), rev.get(pos)
            chosen = a or b or {}
            names = sorted({k for x in (a, b) if x for k in (x.get("scores") or {})})
            for name in names:                       # 两个位置都判过 → 取均值，抵消单侧抖动
                for side in ("a", "b"):
                    vals = [x["scores"][name][side] for x in (a, b)
                            if x and name in (x.get("scores") or {}) and x["scores"][name].get(side) is not None]
                    cols[f"judge_score_{slug(name)}_{side}"][pos] = round(sum(vals) / len(vals), 2) if vals else None
            winners = [x.get("winner") for x in (a, b) if x and x.get("winner")]
            if len(winners) == 2 and winners[0] != winners[1]:
                cols["judge_winner"][pos], cols["judge_flip"][pos] = "tie", True
                cols["judge_reason"][pos] = snippet(
                    f"[位置翻转，判为 tie] 正序: {a.get('reason','')} ‖ 逆序: {b.get('reason','')}", 400)
            elif winners:
                cols["judge_winner"][pos] = winners[0]
                cols["judge_flip"][pos] = False
                if chosen.get("reason"):
                    cols["judge_reason"][pos] = chosen["reason"]
            elif chosen.get("reason"):
                cols["judge_reason"][pos] = chosen["reason"]
            if chosen.get("error") and not cols["judge_error"][pos]:
                cols["judge_error"][pos] = chosen["error"]

    out = df.copy()
    for name, values in cols.items():
        out[name] = values
    return out


def pct(part, whole):
    return f"{100.0 * part / whole:.1f}%" if whole else "0.0%"


def dist_line(values, lo, hi):
    counts = Counter(int(round(v)) for v in values if v is not None)
    return " ".join(f"{k}:{counts.get(k, 0)}" for k in range(int(lo), int(hi) + 1))


def quantile(values, q):
    import numpy as np
    return float(np.quantile(np.array(values, dtype=float), q)) if values else 0.0


def snippet(text, width=90):
    """表格单元格用：压掉换行、截断、转义 | 免撑破 markdown 表。"""
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(text) > width:
        text = text[:width] + "…"
    return text.replace("|", "\\|")


def summarize(judged, rubric, mode, cols, meta, stats):
    """-> summary markdown（同一份数字也回显到终端）。"""
    lo, hi = rubric["scale"]["min"], rubric["scale"]["max"]
    total = len(judged)
    failed = int(judged["judge_error"].notna().sum()) if "judge_error" in judged else 0
    ok = total - failed
    lines = [f"# LLM-as-judge 汇总：{meta['tag']}", ""]
    lines += [f"- 模式：`{mode}` ｜ rubric：`{rubric['name']}`（hash `{meta['rubric_hash']}`，来源 `{rubric['source']}`）",
              f"- judge：`{meta['model']}` @ `{meta['base']}` ｜ temperature {meta['temperature']} ｜ 并发 {meta['concurrency']}",
              f"- 样本：{total} 条（判定成功 {ok}，失败 {failed}）｜ 调用 {stats['calls']} 次 + 缓存 {stats['cached']}"
              f" ｜ {stats['seconds']}s ｜ tokens {stats['prompt_tokens']}+{stats['completion_tokens']}",
              f"- 输入：`{meta['input']}` ｜ 列：{json.dumps({k: v for k, v in cols.items() if v}, ensure_ascii=False)}",
              f"- 产物：`{meta['judged_csv']}`"]
    if meta.get("sample_note"):
        lines.append(f"- 抽样：{meta['sample_note']}")
    console = []

    if mode == "pointwise":
        lines += ["", "## 分数", "", f"| criterion | mean | p10 | median | p90 | n |", "|---|---|---|---|---|---|"]
        names = [c["name"] for c in rubric["criteria"]] or ["overall"]
        for name in names:
            col = f"judge_score_{slug(name)}"
            vals = [v for v in judged.get(col, []) if v is not None and not _isnan(v)]
            if vals:
                lines.append(f"| {name} | {sum(vals)/len(vals):.2f} | {quantile(vals,0.1):.1f} "
                             f"| {quantile(vals,0.5):.1f} | {quantile(vals,0.9):.1f} | {len(vals)} |")
        overall = [v for v in judged.get("judge_overall", []) if v is not None and not _isnan(v)]
        verdicts = Counter(str(v) for v in judged.get("judge_verdict", []) if v)
        if overall:
            lines += ["", f"- overall：均值 **{sum(overall)/len(overall):.2f}**，"
                          f"分布（{lo}-{hi}）`{dist_line(overall, lo, hi)}`",
                      f"- verdict：pass **{verdicts.get('pass',0)}**（{pct(verdicts.get('pass',0), sum(verdicts.values()))}）"
                      f" / fail {verdicts.get('fail',0)}（阈值 overall ≥ {J.pass_threshold(rubric)}）"]
            console.append(f"overall {sum(overall)/len(overall):.2f} ｜ pass {pct(verdicts.get('pass',0), sum(verdicts.values()))}")
        issues, by_crit = Counter(), Counter()
        known = {c["name"].lower() for c in rubric["criteria"]}
        for cell in judged.get("judge_issues", []):
            for item in str(cell or "").split(" | "):
                item = item.strip()
                if not item:
                    continue
                issues[item] += 1
                head = item.split(":", 1)[0].strip().lower()
                by_crit[head if head in known else "其他/自由文本"] += 1
        if by_crit:
            lines += ["", "## 问题落在哪个 criterion", "", "| criterion | 提及次数 |", "|---|---|"]
            lines += [f"| {k} | {v} |" for k, v in by_crit.most_common()]
        if issues:
            lines += ["", "## 高频问题原文（top 15）", "", "| issue | n |", "|---|---|"]
            lines += [f"| {snippet(k, 120)} | {v} |" for k, v in issues.most_common(15)]
        worst = _rows(judged, "judge_overall", order="asc", k=5, id_col=cols["id"])
        if worst:
            lines += ["", f"## 最低分样例（{len(worst)} 条）", "",
                      "| row_id | overall | verdict | text | reason |", "|---|---|---|---|---|"]
            for rid, row in worst:
                lines.append(f"| {rid} | {row.get('judge_overall')} | {row.get('judge_verdict','')} "
                             f"| {snippet(row.get(cols['text']), 70)} | {snippet(row.get('judge_reason'), 110)} |")
    elif mode == "reference":
        correct = [bool(v) for v in judged.get("judge_correct", []) if v is not None and not _isnan(v)]
        types = Counter(str(v) for v in judged.get("judge_error_type", []) if v)
        scores = [v for v in judged.get("judge_score", []) if v is not None and not _isnan(v)]
        if correct:
            lines += ["", f"- 判对率：**{pct(sum(correct), len(correct))}**（{sum(correct)}/{len(correct)}）",
                      f"- error_type：{json.dumps(dict(types.most_common()), ensure_ascii=False)}"]
            console.append(f"correct {pct(sum(correct), len(correct))} ｜ {dict(types.most_common(4))}")
        if scores:
            lines.append(f"- score：均值 {sum(scores)/len(scores):.2f}，分布 `{dist_line(scores, lo, hi)}`")
        bad = _rows(judged, "judge_score", order="asc", k=8, filter_col="judge_correct",
                    filter_val=False, id_col=cols["id"])
        if bad:
            lines += ["", "## 判错样例", "",
                      "| row_id | error_type | text | reference | reason |", "|---|---|---|---|---|"]
            for rid, row in bad:
                lines.append(f"| {rid} | {row.get('judge_error_type','')} | {snippet(row.get(cols['text']), 60)} "
                             f"| {snippet(row.get(cols['reference']), 50)} | {snippet(row.get('judge_reason'), 100)} |")
    else:
        winners = Counter(str(v) for v in judged.get("judge_winner", []) if v)
        flips = [bool(v) for v in judged.get("judge_flip", []) if v is not None and not _isnan(v)]
        decided = sum(winners.values())
        lines += ["", "## 胜负", "",
                  f"- A 胜 **{winners.get('a',0)}**（{pct(winners.get('a',0), decided)}）｜ "
                  f"B 胜 {winners.get('b',0)}（{pct(winners.get('b',0), decided)}）｜ "
                  f"tie {winners.get('tie',0)}（{pct(winners.get('tie',0), decided)}）"]
        console.append(f"A {winners.get('a',0)} / B {winners.get('b',0)} / tie {winners.get('tie',0)}")
        if not meta.get("swap_positions"):
            lines.append("- ⚠️ 本次用了 `--no-swap`：没测位置偏置，胜负结论可能虚高，重要对比去掉 `--no-swap` 重跑")
        elif flips:
            lines.append(f"- 位置翻转（交换 A/B 后结论变）：{sum(flips)}/{len(flips)}"
                         f"（{pct(sum(flips), len(flips))}）→ 已按 tie 计；> 20% 说明 rubric 判不动，"
                         "先补 criteria 定义再看结论")
        lines += ["", "| criterion | A 均分 | B 均分 | 差值 |", "|---|---|---|---|"]
        for name in [c["name"] for c in rubric["criteria"]] or ["overall"]:
            av = [v for v in judged.get(f"judge_score_{slug(name)}_a", []) if v is not None and not _isnan(v)]
            bv = [v for v in judged.get(f"judge_score_{slug(name)}_b", []) if v is not None and not _isnan(v)]
            if av and bv:
                ma, mb = sum(av) / len(av), sum(bv) / len(bv)
                lines.append(f"| {name} | {ma:.2f} | {mb:.2f} | {mb - ma:+.2f} |")
        interesting = _rows(judged, "judge_flip", order="desc", k=0, equals=True, id_col=cols["id"])
        picks = interesting[:5] or _rows(judged, None, k=5, id_col=cols["id"])
        if picks:
            pick_note = "翻转优先" if meta.get("swap_positions") else "前几条"
            lines += ["", f"## 样例（{pick_note}）", "", "| row_id | winner | A | B | reason |", "|---|---|---|---|---|"]
            for rid, row in picks:
                lines.append(f"| {rid} | {row.get('judge_winner','')} | {snippet(row.get(cols['text']), 55)} "
                             f"| {snippet(row.get(cols['b']), 55)} | {snippet(row.get('judge_reason'), 110)} |")

    if failed:
        lines += ["", f"> {failed} 条判定失败（`judge_error` 列有值）：重跑同一命令只会补这些行。"]
    lines += ["", f"_生成于 {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC_"]
    return "\n".join(lines), console


def _isnan(value):
    return isinstance(value, float) and value != value


def _rows(judged, sort_col, order="desc", k=5, filter_col=None, filter_val=None, equals=False, id_col=None):
    """挑样例：按某列排序（或按布尔列过滤），返回 [(row_id, row_dict)]。"""
    rows = []
    for idx, row in judged.iterrows():
        if filter_col is not None and filter_val is not None and bool(row.get(filter_col)) != bool(filter_val):
            continue
        if equals and not (sort_col in judged and bool(row.get(sort_col))):
            continue
        rows.append((str(row[id_col]) if id_col and id_col in judged.columns else str(idx), row))
    if sort_col and not equals and sort_col in judged:
        rows = [r for r in rows if r[1].get(sort_col) is not None and not _isnan(r[1].get(sort_col))]
        rows.sort(key=lambda r: r[1][sort_col], reverse=(order == "desc"))
    if k:
        rows = rows[:k]
    return rows


def run_once(args, rubric):
    """--text 单条即席判定：不写产物，结果打 stdout。"""
    messages = J.build_messages(rubric, args.text, args.text_b, args.context, args.reference)
    if args.print_prompt:
        print_prompt(messages)
        return
    results, stats = J.run_llm([("adhoc", messages)], model=args.model, concurrency=1,
                               temperature=args.temperature, max_tokens=args.max_tokens or
                               J.DEF_MAX_TOKENS[rubric["mode"]], timeout=args.timeout, label="judge")
    text = results["adhoc"]["text"]
    if text.startswith(J.ERROR_PREFIX):
        sys.exit(f"judge 调用失败：{text}")
    parsed = {"pointwise": parse_pointwise, "pairwise": parse_pairwise, "reference": parse_reference}[
        rubric["mode"]](text, rubric)
    print(json.dumps({"parsed": parsed, "raw": text, "tokens": stats["prompt_tokens"] + stats["completion_tokens"]},
                     ensure_ascii=False, indent=2))


def print_prompt(messages):
    for msg in messages:
        print(f"===== {msg['role'].upper()} =====\n{msg['content']}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="CSV / TSV / JSONL / JSON 数组")
    ap.add_argument("--text-col", help="待判文本列（pointwise/reference=候选答案，pairwise=A）")
    ap.add_argument("--text-col-b", help="pairwise 的 B 列")
    ap.add_argument("--context-col", help="任务/问题/上下文列（可选，进 [TASK / CONTEXT]）")
    ap.add_argument("--reference-col", help="reference 模式的 gold 列")
    ap.add_argument("--id-col", help="行标识列（默认用行号/索引）")
    ap.add_argument("--rubric", help="rubric 文件：.json/.yaml（结构化）或 .md/.txt（散文标准）")
    ap.add_argument("--criteria", help='内联 rubric："name: definition | name2: definition2"')
    ap.add_argument("--mode", choices=J.MODES, help="判定模式；与 --rubric 同时给时以 --mode 为准（覆盖 rubric 里的 mode）")
    ap.add_argument("--tag", help="产物目录名（默认取输入文件名）")
    ap.add_argument("--out-dir", help=f"覆盖产物目录（默认 {J.DEF_OUT}/<tag>）")
    ap.add_argument("--sample", type=int, help="随机抽 N 条")
    ap.add_argument("--sample-per-group", type=int, help="配合 --group-col：每组抽 N 条")
    ap.add_argument("--group-col", help="分层抽样列")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, help="默认按模式取 400-800")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--model", help=f"默认 {J.MODEL}")
    ap.add_argument("--no-swap", action="store_true", help="pairwise 只判一个位置（省一半调用，但测不出位置偏置）")
    ap.add_argument("--no-raw", action="store_true", help="产物里不写 judge_raw 原始回复")
    ap.add_argument("--print-prompt", action="store_true", help="只打印组装好的 prompt 后退出，不调 API")
    ap.add_argument("--text", help="单条即席判定：直接给文本，结果打 stdout")
    ap.add_argument("--text-b", help="即席 pairwise 的 B 文本")
    ap.add_argument("--context", help="即席判定的任务/上下文")
    ap.add_argument("--reference", help="即席 reference 判定的 gold")
    args = ap.parse_args()

    rubric = J.load_rubric(args.rubric, args.mode, args.criteria)
    mode = rubric["mode"]
    if args.text is not None:
        if mode == "pairwise" and not args.text_b:
            sys.exit("pairwise 即席判定需要 --text-b")
        if mode == "reference" and not args.reference:
            sys.exit("reference 即席判定需要 --reference")
        run_once(args, rubric)
        return
    if not args.input:
        ap.error("需要 --input <csv/jsonl>，或用 --text 做单条即席判定")

    df = J.read_items(args.input)
    if df.empty:
        sys.exit("输入没有数据行")
    cols = col_of(df, args, mode)
    sample_note = ""
    if args.sample_per_group and not args.group_col:
        sys.exit("--sample-per-group 需要同时给 --group-col（按哪一列分层）")
    if args.sample_per_group and args.group_col:
        df = J.sample_items(df, per_group=args.sample_per_group, group_col=args.group_col, seed=args.seed)
        sample_note = f"按 {args.group_col} 每组 ≤{args.sample_per_group} 条，seed={args.seed}"
    elif args.sample:
        df = J.sample_items(df, n=args.sample, seed=args.seed)
        sample_note = f"随机 {args.sample} 条，seed={args.seed}"

    if args.print_prompt:
        jobs, _ = build_jobs(df.head(1), cols, rubric, mode, swap=False)
        print_prompt(jobs[0][1])
        print(f"[mode] {mode} ｜ [rubric] {rubric['name']} hash={J.rubric_hash(rubric)} ｜ "
              f"[criteria] {[c['name'] for c in rubric['criteria']]}")
        return

    swap = (mode == "pairwise") and not args.no_swap
    jobs, index_map = build_jobs(df, cols, rubric, mode, swap)
    tag = args.tag or re.sub(r"[^0-9a-zA-Z_.-]+", "_", os.path.splitext(os.path.basename(args.input))[0]) or "run"
    out_dir = args.out_dir or os.path.join(J.DEF_OUT, tag)
    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(out_dir, f"ckpt_{tag}.jsonl")
    judged_csv = os.path.join(out_dir, f"judged_{tag}.csv")
    summary_md = os.path.join(out_dir, f"summary_{tag}.md")
    meta_path = os.path.join(out_dir, f"run_meta_{tag}.json")

    print(f"[judge] mode={mode} rubric={rubric['name']}(hash {J.rubric_hash(rubric)}) 行={len(df)} "
          f"调用={len(jobs)}{'（含 A/B 位置交换）' if swap else ''} → {out_dir}")
    started = time.time()
    results, stats = J.run_llm(jobs, ckpt=ckpt, model=args.model, concurrency=args.concurrency,
                               temperature=args.temperature, timeout=args.timeout,
                               max_tokens=args.max_tokens or J.DEF_MAX_TOKENS[mode], label=tag)

    judged = apply_results(df, results, index_map, rubric, mode, keep_raw=not args.no_raw)
    judged.to_csv(judged_csv, index=False)
    meta = {"tag": tag, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "input": os.path.abspath(args.input), "rows": len(df), "calls_planned": len(jobs),
            "mode": mode, "rubric": rubric, "rubric_hash": J.rubric_hash(rubric),
            "model": args.model or J.MODEL, "base": J.API_BASE, "temperature": args.temperature,
            "concurrency": args.concurrency, "max_tokens": args.max_tokens or J.DEF_MAX_TOKENS[mode],
            "swap_positions": swap, "seed": args.seed, "sample_note": sample_note,
            "columns": cols, "stats": stats, "wall_seconds": round(time.time() - started, 1),
            "judged_csv": judged_csv, "argv": sys.argv[1:]}
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    summary, console = summarize(judged, rubric, mode, cols, meta, stats)
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write(summary + "\n")

    print(f"[done] {' ｜ '.join(console)}")
    print(f"[out] {judged_csv}\n[out] {summary_md}\n[out] {meta_path}")


if __name__ == "__main__":
    main()
