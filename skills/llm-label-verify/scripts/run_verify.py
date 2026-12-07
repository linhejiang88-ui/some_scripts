#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用本地 vLLM 模型复核规则标签：抽样 → 并发推理（断点续跑）→ 合并 → 一致率统计。

用法:
    ./start_vllm.sh                                   # 先起服务
    python3 run_verify.py --n 3000                    # 分层抽样
    python3 run_verify.py --full                      # 全量
    python3 run_verify.py --full --tag v3             # 产物写成 checkpoint_v3.jsonl / verified_v3.csv
prompt 版本从 prompts.py 读取（--tag 不给时自动用 PROMPT_VERSION）。
"""
import argparse, asyncio, json, os, random, sys, time
from collections import Counter, defaultdict

import pandas as pd
from openai import AsyncOpenAI
from tqdm.auto import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEF_IN   = os.path.join(REPO, "out", "sentences_labeled.csv")
DEF_OUT  = os.path.join(REPO, "out", "llm_verify")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=os.environ.get("LABEL_CSV", DEF_IN), help="含 sentence/labels 列的 CSV")
    ap.add_argument("--sentence-col", default="sentence")
    ap.add_argument("--labels-col", default=os.environ.get("LABEL_COL", "labels"))
    ap.add_argument("--out-dir", default=os.environ.get("VERIFY_OUT", DEF_OUT))
    ap.add_argument("--tag", default=None, help="产物后缀（checkpoint_<tag>.jsonl / verified_<tag>.csv）")
    ap.add_argument("--prompt-module", default=os.environ.get("PROMPT_MODULE", "prompts"))
    ap.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--model", default=os.environ.get("VLLM_MODEL", "Qwen3-4B-Instruct-2507"))
    ap.add_argument("--n", type=int, default=3000, help="抽样句数（--full 时忽略）")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--row-id-col", default=os.environ.get("ROW_ID_COL", "row_id"),
                    help="输入 CSV 的行号列；存在即用，保证子集与全量落在同一 row_id 上")
    args = ap.parse_args()

    prompts = __import__(args.prompt_module)
    tag = args.tag or getattr(prompts, "PROMPT_VERSION", "run")
    ckpt = os.path.join(args.out_dir, f"checkpoint_{tag}.jsonl")
    out_csv = os.path.join(args.out_dir, f"verified_{tag}.csv")
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.input)
    if args.row_id_col and args.row_id_col in df.columns:
        df["row_id"] = df[args.row_id_col].astype(int)   # 子集也能对齐全量 checkpoint
    else:
        df["row_id"] = range(len(df))
    labels_col = args.labels_col if args.labels_col in df.columns else (
        "rule_labels" if "rule_labels" in df.columns else sys.exit(f"找不到标签列：{args.labels_col}"))
    print(f"{len(df)} sentences loaded | labels col = {labels_col} | prompt = {getattr(prompts, 'PROMPT_VERSION', '?')} | tag = {tag}")

    def primary(labels):
        return str(labels).split("|")[0]

    # ---------- 分层抽样（按规则主标签，小类保底 30 句） ----------
    def stratified_sample(df, n, seed):
        rng = random.Random(seed)
        groups = defaultdict(list)
        for rid, lab in zip(df["row_id"], df[labels_col].map(primary)):
            groups[lab].append(rid)
        total, picked = len(df), []
        for lab, ids in groups.items():
            k = max(30, round(n * len(ids) / total))
            picked.extend(rng.sample(ids, min(k, len(ids))))
        rng.shuffle(picked)
        return picked[:n] if len(picked) > n else picked

    ids = df["row_id"].tolist() if args.full else stratified_sample(df, args.n, args.seed)
    sample = df[df["row_id"].isin(set(ids))].reset_index(drop=True)
    print("sample size:", len(sample))
    print(sample[labels_col].map(primary).value_counts().to_string())

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=120, max_retries=0)

    async def call_once(sentence):
        resp = await client.chat.completions.create(
            model=args.model,
            messages=[{"role": "system", "content": prompts.SYSTEM_PROMPT},
                      {"role": "user", "content": str(sentence)}],
            temperature=0, max_tokens=args.max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return resp.choices[0].message.content or ""

    async def classify_row(sem, row, ckpt_f, pbar):
        async with sem:
            for attempt in range(3):
                try:
                    raw = await call_once(row[args.sentence_col])
                    rec = {"row_id": int(row["row_id"]),
                           "llm_labels": "|".join(prompts.parse_labels(raw)), "llm_raw": raw.strip()}
                    break
                except Exception as e:
                    if attempt == 2:
                        rec = {"row_id": int(row["row_id"]), "llm_labels": "ERROR", "llm_raw": str(e)[:200]}
                        break
                    await asyncio.sleep(2 * (attempt + 1))
            ckpt_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ckpt_f.flush()
            pbar.update(1)

    async def preflight():
        """服务不可用 / 模型名不对时立刻退出，避免写一堆 ERROR 断点。"""
        try:
            served = [m.id for m in (await client.models.list()).data]
        except Exception as e:
            sys.exit(f"vLLM 服务不可用（{args.base_url}）：先 ./start_vllm.sh，再 ./start_vllm.sh --status。\n原始错误：{e}")
        if args.model not in served:
            sys.exit(f"服务中没有模型 {args.model}，可用：{served}（改 --model 或 SERVED_NAME）")
        print(f"server ok: {args.base_url} | {served}")

    async def run_all():
        done = set()
        if os.path.exists(ckpt):
            for line in open(ckpt):
                try:
                    r = json.loads(line)
                    if str(r.get("llm_labels")) != "ERROR":   # 失败行不进入断点，重跑会重试
                        done.add(int(r["row_id"]))
                except Exception:
                    pass
        todo = [r for _, r in sample.iterrows() if int(r["row_id"]) not in done]
        if todo:
            await preflight()
        print(f"total={len(sample)}  already done={len(done)}  to run={len(todo)}")
        sem = asyncio.Semaphore(args.concurrency)
        with open(ckpt, "a") as f, tqdm(total=len(todo)) as pbar:
            await asyncio.gather(*[classify_row(sem, r, f, pbar) for r in todo])

    t0 = time.time()
    asyncio.run(run_all())
    print(f"elapsed: {(time.time() - t0) / 60:.1f} min")

    # ---------- 合并 & 统计 ----------
    pred = pd.read_json(ckpt, lines=True)
    pred["row_id"] = pred["row_id"].astype(int)
    pred = pred.drop_duplicates("row_id", keep="last")
    res = df.merge(pred, on="row_id", how="inner")
    res["rule_labels"] = res[labels_col]
    res["rule_primary"] = res["rule_labels"].map(primary)
    res["llm_primary"] = res["llm_labels"].map(primary)
    rs = res["rule_labels"].map(lambda x: set(str(x).split("|")))
    ls = res["llm_labels"].map(lambda x: set(str(x).split("|")))
    res["primary_match"] = res["rule_primary"] == res["llm_primary"]
    res["exact_match"] = rs == ls
    res["any_overlap"] = [len(a & b) > 0 for a, b in zip(rs, ls)]
    res["jaccard"] = [len(a & b) / max(1, len(a | b)) for a, b in zip(rs, ls)]

    valid = res[res["llm_labels"] != "ERROR"]
    cols = ["row_id", "thread_id", "msg_idx", "role", "rule_labels", "llm_labels", args.sentence_col,
            "primary_match", "exact_match", "any_overlap", "jaccard"]
    cols = [c for c in cols if c in valid.columns]
    if args.sentence_col != "sentence":
        valid = valid.rename(columns={args.sentence_col: "sentence"})
    valid[cols].to_csv(out_csv, index=False)
    n_err = int((res["llm_labels"] == "ERROR").sum())
    print(f"saved {len(valid)} rows -> {out_csv}  (errors: {n_err})")

    if valid.empty:
        print("\n没有任何成功推理的行，跳过统计（检查服务健康与 --model 名称）")
        print("PIPELINE_DONE")
        return

    print("\n== overall ==")
    print(pd.Series({"n": len(valid), "primary_match": valid["primary_match"].mean(),
                     "exact_match": valid["exact_match"].mean(), "any_overlap": valid["any_overlap"].mean(),
                     "avg_jaccard": valid["jaccard"].mean()}).to_string())
    sub = valid[~valid["rule_primary"].isin(["other", "generic_followup", "noise"])]
    print(f"\n剔除兜底类（n={len(sub):,}）: primary {sub['primary_match'].mean():.1%}, "
          f"overlap {sub['any_overlap'].mean():.1%}")

    per = []
    for lab in sorted(prompts.ALLOWED):
        in_r = valid["rule_labels"].astype(str).map(lambda x: lab in x.split("|"))
        in_l = valid["llm_labels"].astype(str).map(lambda x: lab in x.split("|"))
        nr, nl, ag = int(in_r.sum()), int(in_l.sum()), int((in_r & in_l).sum())
        per.append({"label": lab, "rule_n": nr, "llm_n": nl, "agree_n": ag,
                    "rule_recall": ag / nr if nr else float("nan"),
                    "llm_precision": ag / nl if nl else float("nan")})
    print("\n== per label ==")
    print(pd.DataFrame(per).sort_values("rule_n", ascending=False).to_string(index=False))
    mis = valid[~valid["primary_match"]]
    pairs = Counter(zip(mis["rule_primary"], mis["llm_primary"]))
    print("\n== top 10 primary confusion (rule -> llm) ==")
    print(pd.DataFrame([{"rule": a, "llm": b, "count": c} for (a, b), c in pairs.most_common(10)]).to_string(index=False))
    print("\nPIPELINE_DONE")


if __name__ == "__main__":
    main()
