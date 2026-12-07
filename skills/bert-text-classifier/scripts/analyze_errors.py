#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对某个 run 的预测做错误归因：错误分型 + 切片 + 混淆 + 置信度阈值 -> markdown 报告。

用法:
    ./analyze_errors.py --run full --split test
    ./analyze_errors.py --run full --split dev --source ""     # 只看分型/置信度，不 join 元数据

产物（默认 ../../../out/text_classify/<project>/reports/）:
    error_analysis_<run>_<split>.md   报告
    <run>_<split>_preds.csv           逐行 gold/pred/probs/confidence/margin + 归因列

分型互斥（按优先级命中即止），所以各型占比相加 = 100% 的错误：
    secondary_leak   预测恰好是 gold 的副标签 —— primary-only 训练的结构性代价，不是模型错
    rule_backed      预测等于规则标签主类 —— 规则 vs LLM 标注争议，模型站了规则一侧
    junk_swap        generic_followup <-> other 互串 —— 两个垃圾桶类语义重叠
    low_confidence   top1 < 0.6 或 margin < 0.15 —— 模型自己不确定，真实边界样本
    confident_wrong  top1 >= 0.8 仍然错 —— 最该送人工复核标签，而不是调超参
    residual         其余
注意副标签只能从 `--source` 的 `llm_labels` 拿（primary 模式产出的 `labels` 列只有主标签）。
"""
import argparse, os, re, sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DEF_INPUT, find_run, load_spec, norm_text, prf_report,
                    reports_dir_for, resolve_data_dir, to_multi_hot)
from predict_bert import predict_rows
from train_bert import HF_ENV

JUNK = {"generic_followup", "other"}
SRC_COLS = ("thread_id", "msg_idx", "role", "rule_labels", "llm_labels",
            "primary_match", "any_overlap", "jaccard")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="full", help="项目 runs/ 下的 run 名，或直接给模型目录")
    ap.add_argument("--project", default=None, help="项目名；缺省读 model/label_map.json 里的 project")
    ap.add_argument("--split", default="test", choices=["train", "dev", "test"])
    ap.add_argument("--data-dir", default=None, help="缺省按 project 推导 <out>/<project>/data")
    ap.add_argument("--source", default=DEF_INPUT, help="join 元数据用：role/msg_idx/rule_labels/llm副标签/一致率")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--compare-split", default="train", help="再评一个 split 算泛化差；留空跳过")
    ap.add_argument("--compare-limit", type=int, default=12000)
    ap.add_argument("--out-dir", default=None, help="缺省 <out>/<project>/reports")
    args = ap.parse_args()

    for key, value in HF_ENV.items():
        os.environ.setdefault(key, value)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = find_run(args.run, args.project)
    run_name = args.run if not os.path.isdir(args.run) else os.path.basename(os.path.dirname(model_dir))
    spec = load_spec(model_dir)
    labels, mode = spec["labels"], spec["mode"]
    project = args.project or spec.get("project")
    if not args.data_dir:
        args.data_dir = resolve_data_dir(project)
    args.out_dir = args.out_dir or reports_dir_for(model_dir, project)
    label2id = {l: i for i, l in enumerate(labels)}
    max_len = args.max_len or spec["max_len"]
    auto_cpu = args.device in ("auto", "cpu")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(os.path.join(args.data_dir, f"{args.split}.csv"))
    df["tn"] = df["text"].map(norm_text)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).to(device).eval()
    if auto_cpu and torch.cuda.is_available():
        device = torch.device("cuda")
    out = pd.DataFrame(predict_rows(model, tok, df["text"].tolist(), labels, mode, max_len, device,
                                    args.topk, spec.get("threshold", 0.5), args.batch_size))
    df = pd.concat([df.drop(columns=["text"]), out], axis=1)
    df["gold"] = df["primary"]
    df["ok"] = df["gold"] == df["label"]
    n_all, n_err = len(df), int((~df["ok"]).sum())
    print(f"{run_name}/{args.split}: n={n_all:,} errors={n_err:,} exact={df['ok'].mean():.4f}")

    meta_cols = attach_source(df, args.source)
    tmpl = attach_template_seen(df, args.data_dir, args.split)
    gold_hot = to_multi_hot([[g] for g in df["gold"]], label2id)
    pred_hot = to_multi_hot([[p] for p in df["label"]], label2id)
    rep = prf_report(gold_hot, pred_hot, labels)
    df["error_type"] = df.apply(lambda r: classify(r), axis=1)
    e = df[~df["ok"]].copy()

    lines = [f"# 错误分析：run `{run_name}` / split `{args.split}`", "",
             f"模型 `{model_dir}` · 标签模式 `{mode}` · `max_len={max_len}` · 设备 `{device}`", "",
             "## Headline", "",
             f"- 样本 {n_all:,}，错误 {n_err:,}（{n_err/n_all:.2%}）；exact {rep['exact_match']:.4f}、"
             f"macro-F1 {rep['macro_f1']:.4f}、weighted-F1 {rep['weighted_f1']:.4f}；"
             f"多数类基线 {rep['majority_baseline']:.4f}（`{rep['majority_label']}`）",
             f"- 校准：正确行平均置信 {df.loc[df.ok,'confidence'].mean():.3f} vs 错误行 "
             f"{df.loc[~df.ok,'confidence'].mean():.3f}；margin 正确 {df.loc[df.ok,'margin'].mean():.3f} "
             f"vs 错误 {df.loc[~df.ok,'margin'].mean():.3f}",
             f"- 元数据 join 列：`{', '.join(meta_cols) if meta_cols else '未启用（--source 无效）'}`", ""]

    lines += per_class_table(df, rep, n_err)
    lines += confusion_table(e, 15)
    lines += type_table(e, df, args.examples, n_err)
    lines += threshold_table(df, n_all)
    lines += slices_table(df, tmpl)
    gap = generalization_gap(df, args, labels, mode, max_len, model, tok, device)
    lines += conclusions(df, e, rep, n_err, n_all, gap)

    preds_path = os.path.join(args.out_dir, f"{run_name}_{args.split}_preds.csv")
    df.to_csv(preds_path, index=False)
    report_path = os.path.join(args.out_dir, f"error_analysis_{run_name}_{args.split}.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("报告:", report_path, "| 逐行:", preds_path)


def attach_source(df, source):
    if not source or not os.path.exists(source):
        return []
    src = pd.read_csv(source)
    src["tn"] = src["sentence"].map(norm_text)
    cols = [c for c in SRC_COLS if c in src.columns]
    src["sig"] = src["tn"].map(signature)
    merged = df.merge(src.drop_duplicates("tn")[["tn"] + cols], on="tn", how="left")
    for col in cols:
        df[col] = merged[col].values
    ambig = src.groupby("sig")["llm_labels"].nunique()
    bad = set(ambig[ambig > 1].index)
    df["sig"] = df["tn"].map(signature)
    df["sig_ambiguous"] = df["sig"].isin(bad).map({True: "模板标签不一致", False: "模板标签一致"})
    df["sig_n"] = df["sig"].map(src.groupby("sig").size()).fillna(0).astype(int)
    return cols


def attach_template_seen(df, data_dir, split):
    """本 split 的句子是否与 train 有相同模板前缀（数字归一 + 前 25 字符）。用来解释泛化差。"""
    path = os.path.join(data_dir, "train.csv")
    if split == "train" or not os.path.exists(path):
        return False
    seen = set(pd.read_csv(path, usecols=["text"])["text"].map(signature))
    df["tmpl_seen"] = df["text"].map(signature).map(lambda t: "train 有同模板" if t in seen else "train 无同模板")
    return True


def signature(text):
    """模板指纹：数字归一 + 取前 40 字符，用来抓「同一句话术被标成不同类」的标注不一致。"""
    return re.sub(r"\d+", "#", str(text).lower())[:40]


def classify(row):
    if row["ok"]:
        return "correct"
    gold_all = [p.strip().lower() for p in str(row.get("llm_labels") or row["labels"]).split("|") if p.strip()]
    pred = row["label"]
    if len(gold_all) > 1 and pred == gold_all[1]:
        return "secondary_leak"
    rule = str(row.get("rule_labels", "") or "").split("|")[0].strip().lower()
    if rule and rule == pred:
        return "rule_backed"
    if row["gold"] in JUNK and pred in JUNK:
        return "junk_swap"
    if row["confidence"] < 0.6 or row["margin"] < 0.15:
        return "low_confidence"
    if row["confidence"] >= 0.8:
        return "confident_wrong"
    return "residual"


def per_class_table(df, rep, n_err):
    rows = ["## 逐类表现（按错误贡献排序）", "",
            "| label | support | 错误 | 占全部错误 | P | R | F1 | 主要误判去向 |", "|---|---|---|---|---|---|---|---|"]
    e = df[~df["ok"]]
    err_by_gold = e["gold"].value_counts()
    for lab in sorted(rep["per_label"], key=lambda l: -err_by_gold.get(l, 0)):
        m = rep["per_label"][lab]
        dest = e[e["gold"] == lab]["label"].value_counts()
        n_e = int(err_by_gold.get(lab, 0))
        rows.append(f"| {lab} | {m['support']:,} | {n_e} | {n_e/max(1,n_err):.1%} | {m['precision']:.3f} | "
                    f"{m['recall']:.3f} | {m['f1']:.3f} | "
                    f"{('`'+dest.index[0]+'`×'+str(dest.iloc[0])) if len(dest) else '-'} |")
    rows.append("")
    return rows


def confusion_table(e, top):
    rows = ["## 混淆 Top-15", "", "| gold → pred | n | 占错误 | 平均置信 | 例句 |", "|---|---|---|---|---|"]
    pairs = e.groupby(["gold", "label"]).agg(n=("ok", "size"), conf=("confidence", "mean")).sort_values(
        "n", ascending=False)
    for (gold, pred), r in pairs.head(top).iterrows():
        sample = e[(e["gold"] == gold) & (e["label"] == pred)]["text"].iloc[0]
        rows.append(f"| `{gold}` → `{pred}` | {int(r['n'])} | {r['n']/len(e):.1%} | {r['conf']:.2f} | "
                    f"{str(sample)[:80]} |")
    rows.append("")
    return rows


TYPE_NOTE = {"secondary_leak": "预测是 gold 的副标签；primary-only 丢弃的信息，属标注口径而非模型错",
             "rule_backed": "预测与规则标签一致；规则 vs LLM 本就打架，模型站了规则一侧",
             "junk_swap": "generic_followup <-> other 互串；两个垃圾桶类语义重叠",
             "low_confidence": "top1<0.6 或 margin<0.15；真实边界样本，补数据/加特征有效",
             "confident_wrong": "top1>=0.8 仍错；优先怀疑标签错误或类定义重叠，别调超参",
             "residual": "其余中置信错误"}


def type_table(e, df, examples, n_err):
    rows = ["## 错误分型（互斥，按优先级）", "",
            "| 类型 | n | 占错误 | 平均置信 | 内部 Top 混淆 | 说明 |", "|---|---|---|---|---|---|"]
    for typ, sub in sorted(e.groupby("error_type"), key=lambda kv: -len(kv[1])):
        top_pair = sub.groupby(["gold", "label"]).size().sort_values(ascending=False).head(2)
        pairs = "、".join(f"`{g}`→`{p}`({n})" for (g, p), n in top_pair.items()) or "-"
        rows.append(f"| {typ} | {len(sub)} | {len(sub)/n_err:.1%} | {sub['confidence'].mean():.3f} | "
                    f"{pairs} | {TYPE_NOTE[typ]} |")
    label_only = {"secondary_leak", "rule_backed"}
    adj = int(e["error_type"].isin(label_only).sum())
    rows += ["", f"- 标注口径类（`secondary_leak` + `rule_backed`）共 {adj} 条，占错误 {adj/n_err:.1%}；"
                 f"若视为「不是模型错」，等效 exact = {(len(df)-n_err+adj)/len(df):.4f}"
                 f"（+{adj/len(df):.2%}）", ""]
    rows.append("### 各型例句")
    rows.append("")
    for typ, sub in sorted(e.groupby("error_type"), key=lambda kv: -len(kv[1])):
        rows.append(f"**{typ}**（{len(sub)} 条）")
        for _, r in sub.head(examples).iterrows():
            rows.append(f"- `{r['gold']}` → `{r['label']}` (p={r['confidence']:.2f}, margin={r['margin']:.2f}) "
                        f"{str(r['text'])[:140]}")
        rows.append("")
    return rows


def threshold_table(df, n_all):
    rows = ["## 置信度阈值：覆盖率 vs 准确率（能不能上线只接高置信）", "",
            "| top1 阈值 | 接受行数 | 覆盖率 | 接受集 exact | 拒收行数 | 拒收里本来就错的 |", "|---|---|---|---|---|---|"]
    for thr in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
        keep = df[df["confidence"] >= thr]
        drop = df[df["confidence"] < thr]
        rows.append(f"| {thr:.2f} | {len(keep):,} | {len(keep)/n_all:.1%} | {keep['ok'].mean():.4f} | "
                    f"{len(drop):,} | {int((~drop['ok']).sum()) if len(drop) else 0}"
                    f"{f' ({(~drop['ok']).mean():.0%})' if len(drop) else ''} |")
    rows.append("")
    return rows


def bucket_conf(v):
    for hi, name in ((0.4, "<0.40"), (0.6, "0.40-0.60"), (0.8, "0.60-0.80"), (0.95, "0.80-0.95"),
                     (2.0, ">=0.95")):
        if v < hi:
            return name
    return ">=0.95"


def slices_table(df, tmpl=False):
    df = df.assign(conf_bucket=df["confidence"].map(bucket_conf),
                   length_bucket=pd.cut(df["text"].str.len(), [0, 40, 80, 160, 10**7],
                                        labels=["<=40 字", "41-80 字", "81-160 字", ">160 字"]).astype(str),
                   truncated=df["truncated"].map({True: "被截断", False: "未截断"}))
    if "llm_labels" in df.columns:
        df["dual_label"] = df["llm_labels"].map(lambda v: "双标签(gold含副类)" if len(str(v).split("|")) > 1
                                                else "单标签")
    else:
        df["dual_label"] = "未知"
    slice_defs = [("模型置信度", "conf_bucket"), ("gold 是否带副标签", "dual_label"),
                  ("句子长度", "length_bucket"), ("token 截断", "truncated")]
    if tmpl:
        slice_defs.append(("与 train 的模板重叠", "tmpl_seen"))
    for title, col, transform in (("角色", "role", None), ("消息位置", "msg_idx", lambda v: "首封" if v == 0 else "后续"),
                                  ("规则/LLM 主标签一致", "primary_match", lambda v: "一致" if v is True else "不一致"),
                                  ("模板指纹标签一致性", "sig_ambiguous", None)):
        if col in df.columns:
            if transform:
                df[col + "_b"] = df[col].map(lambda v: transform(v) if pd.notna(v) else "未知")
            slice_defs.append((title, col + "_b" if transform else col))
    if "jaccard" in df.columns:
        df["jac_bucket"] = pd.cut(df["jaccard"], [-0.01, 0.34, 0.66, 1.01],
                                  labels=["0-0.34", "0.34-0.66", "0.66-1.0"]).astype(str)
        slice_defs.append(("规则/LLM Jaccard", "jac_bucket"))
    rows = ["## 切片：错误率从哪里来", "",
            f"全体 exact = {df['ok'].mean():.4f}，下表 Δ 为与该值的差（百分点）。", ""]
    for title, col in slice_defs:
        g = df.groupby(col, observed=True).agg(n=("ok", "size"), errors=("ok", lambda s: int((~s).sum())),
                                               exact=("ok", "mean"), conf=("confidence", "mean"))
        g = g.sort_values("exact")
        rows += [f"**{title}**", "", "| 分组 | n | 错误 | exact | Δ全体 | 平均置信 |", "|---|---|---|---|---|---|"]
        for idx, r in g.iterrows():
            rows.append(f"| {idx} | {int(r['n']):,} | {int(r['errors']):,} | {r['exact']:.4f} | "
                        f"{100*(r['exact']-df['ok'].mean()):+.1f}pt | {r['conf']:.3f} |")
        rows.append("")
    return rows


def generalization_gap(df, args, labels, mode, max_len, model, tok, device):
    """再跑一个 split（默认 train），看是过拟合模板句还是真泛化。"""
    if not args.compare_split or args.compare_split == args.split:
        return None
    path = os.path.join(args.data_dir, f"{args.compare_split}.csv")
    if not os.path.exists(path):
        return None
    other = pd.read_csv(path)
    if args.compare_limit and len(other) > args.compare_limit:
        other = other.sample(args.compare_limit, random_state=42)
    res = pd.DataFrame(predict_rows(model, tok, other["text"].tolist(), labels, mode, max_len, device,
                                    1, 0.5, args.batch_size))
    acc = (res["label"] == other["primary"].values).mean()
    rows = ["## 泛化差", "",
            f"- `{args.split}` exact {df['ok'].mean():.4f} vs `{args.compare_split}` exact {acc:.4f}"
            f"（差距 {100*(acc-df['ok'].mean()):+.1f}pt，{len(other):,} 行）",
            f"- 差距 <5pt 一般是正常泛化差；更大的话先看切片「与 train 的模板重叠」——"
            f"若重叠组明显更好，说明分数里含模板记忆，报给业务时应引用无重叠那一组", ""]
    return {"split": args.compare_split, "exact": round(acc, 4), "n": int(len(other)),
            "cur": round(float(df["ok"].mean()), 4), "cur_split": args.split}


def conclusions(df, e, rep, n_err, n_all, gap=None):
    share = e["error_type"].value_counts(normalize=True)
    label_side = share.get("secondary_leak", 0) + share.get("rule_backed", 0)
    hard = e[e["confidence"] >= 0.8]
    lowconf = e[e["error_type"].isin(["low_confidence", "residual"])]
    agree = df[df.get("primary_match").notna()]["primary_match"] == True if "primary_match" in df else None
    rows = ["## 结论与下一步", "",
            f"- **{label_side:.0%} 的错误是标注口径问题**（`secondary_leak` + `rule_backed`），不是模型能力问题；"
            "先修标签/改评测口径，再谈训练。",
            f"- **top1≥0.8 仍错的有 {len(hard)} 条**（平均置信 {hard['confidence'].mean() if len(hard) else 0:.2f}，"
            f"占错误 {len(hard)/max(1,n_err):.1%}），其中 {len(e[e.error_type=='confident_wrong'])} 条不属于"
            "标注口径问题：这批优先人工看标签是否站得住，调 LR/epoch 不会有效果。",
            f"- **{len(lowconf)} 条中低置信错误**才是真实类边界：按混淆表补 hard-negative，"
            "或合并语义重叠类（`generic_followup`/`other`、`rate_quote`/`counter_offer`、`route_port`/`cargo_spec`）。",
            "- 想要副标签：`prepare_data.py --label-mode multilabel` 重训一版，"
            "`exact` 变成 subset accuracy，用 macro-F1 与本版横向比。"]
    if "primary_match" in df.columns:
        g = df.groupby(df["primary_match"])["ok"].mean()
        rows.append(f"- 规则与 LLM 主标签一致时 exact {g.get(True, float('nan')):.3f}，"
                    f"不一致时 {g.get(False, float('nan')):.3f}：标签越争议，模型越不像任何一边，"
                    "这类行的「错误」要打折看。")
    if gap:
        rows.append(f"- 泛化差：`{gap['cur_split']}` {gap['cur']:.3f} vs `{gap['split']}` {gap['exact']:.3f}"
                    f"（后者抽样 {gap['n']:,} 行，差 {100*(gap['exact']-gap['cur']):+.1f}pt）。" +
                    ("属正常范围，瓶颈在标签与类边界。" if abs(gap["exact"] - gap["cur"]) < 0.05
                     else "偏大，按切片「与 train 的模板重叠」看模板记忆占多少。"))
    if "truncated" in df.columns:
        tr = df[df["truncated"]]
        if len(tr):
            rows.append(f"- 被 `max_len` 截断的 {len(tr)} 行 exact {tr['ok'].mean():.3f}"
                        f"（全体 {df['ok'].mean():.3f}）：长句需求明确时把 `--max-len` 提到 96 再训一版。")
    rows.append("")
    return rows


if __name__ == "__main__":
    main()
