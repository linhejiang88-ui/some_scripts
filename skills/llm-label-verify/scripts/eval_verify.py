#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""严格校验 eval：用远程 API（qwen3.8-flash）依据标签定义同时审查 rule_labels 与 llm_labels。

每行任务：审查模型逐标签判定“是否被句子+定义严格支持”，并独立给出 gold 标签（1-2 个），
程序据此计算：规则/LLM 标签集的严格通过率、与 gold 的一致度、head-to-head 胜负。

用法:
    python3 eval_verify.py                       # 随机抽 200 条（seed=42）
    python3 eval_verify.py --n 50 --seed 7       # 自定义抽样
    python3 eval_verify.py --input /path/to/other.csv

环境变量:
    LLM_API_KEY  优先使用；未设置时用脚本内置默认 key
输出:
    out/llm_verify/eval_200.csv          逐条审查明细（含 gold、判定理由）
    out/llm_verify/eval_checkpoint.jsonl 断点（重跑自动续）
    out/llm_verify/eval_summary.md       汇总报告
"""
import argparse, asyncio, base64, glob, json, os, random, re, sys, time
from collections import Counter, defaultdict

import pandas as pd
from openai import AsyncOpenAI

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OUT_DIR = os.environ.get("VERIFY_OUT", os.path.join(REPO, "out", "llm_verify"))


def latest(prefix, ext=".csv"):
    """取 out/llm_verify 下该前缀最新的产物（按 mtime），避免误用上一轮存档。"""
    cands = [p for p in glob.glob(os.path.join(OUT_DIR, prefix + "*" + ext))
             if not os.path.basename(p).startswith("ab_")]
    if not cands:
        sys.exit(f"找不到 {OUT_DIR}/{prefix}*{ext}")
    return max(cands, key=os.path.getmtime)

API_BASE = os.environ.get("LLM_EVAL_BASE",
                          "https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1")
MODEL    = os.environ.get("LLM_EVAL_MODEL", "qwen3.8-flash")


def api_key():
    """优先环境变量 LLM_API_KEY；否则从 repo 根 AGENTS.md 解析，避免把密钥复制进 skill。"""
    key = os.environ.get("LLM_API_KEY")
    if key:
        return key
    agents = os.path.join(REPO, "AGENTS.md")
    if os.path.exists(agents):
        m = re.search(r'api_key:\s*"([^"]+)"', open(agents).read())
        if m:
            return m.group(1)
    sys.exit('缺少 API key：export LLM_API_KEY=... 或在 AGENTS.md 写 api_key: "..."')
EXTRA_BODY = {"thinking": {"type": "disabled"}}

# ---- 标签定义：与 classifier 共用 prompts.py（唯一来源，杜绝 judge / classifier 漂移） ----
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import ALLOWED, LABEL_DEFS, PROMPT_VERSION  # noqa: E402

DEF_TEXT = "\n".join(f"- {n}: {d}" for n, d in LABEL_DEFS)

JUDGE_SYSTEM = f"""You are a STRICT auditor for a maritime dry-bulk shipping sentence-labeling project.
Label definitions (1-2 labels per sentence, most specific first):
{DEF_TEXT}

You will see one sentence and TWO candidate label sets: RULE (regex-produced) and LLM (model-produced).
For EACH candidate set, audit every label:
- "supported": true ONLY if the sentence clearly falls under that label's definition above
  (topic actually discussed; do NOT accept a label just because a trigger word appears out of context;
  definitions include explicit "NOT for / does NOT count" exclusions — enforce them strictly).
- "missing": labels a careful annotator would assign that the candidate set omits (empty list if none).
Then independently give "gold": the 1-2 correct labels for the sentence under these definitions
(generic_followup only if there is no topic at all; other only for real business content matching no topic;
noise only for marketing/tracking junk).
Reply with ONLY a JSON object, no markdown fences:
{{"rule": {{"verdicts": [{{"label": "...", "supported": true, "issue": "short reason or empty"}}], "missing": []}},
 "llm":  {{"verdicts": [{{"label": "...", "supported": false, "issue": "..."}}], "missing": ["..."]}},
 "gold": ["...", "..."]}}"""

def judge_user(sentence, rule_labels, llm_labels):
    return (f"Sentence: {sentence}\n\n"
            f"RULE labels: {'|'.join(rule_labels)}\n"
            f"LLM labels: {'|'.join(llm_labels)}")

def parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", text).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None

def norm_labels(lst):
    out, seen = [], set()
    for x in (lst or []):
        x = str(x).strip().lower()
        if x in ALLOWED and x not in seen:
            seen.add(x); out.append(x)
    return out or ["other"]

def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))

async def judge_row(client, sem, row, ckpt_f):
    async with sem:
        rec = {"row_id": int(row["row_id"])}
        for attempt in range(4):
            try:
                resp = await client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "system", "content": JUDGE_SYSTEM},
                              {"role": "user", "content": judge_user(
                                  row["sentence"], str(row["rule_labels"]).split("|"),
                                  str(row["llm_labels"]).split("|"))}],
                    temperature=0, max_tokens=900, extra_body=EXTRA_BODY)
                raw = resp.choices[0].message.content or ""
                obj = parse_json(raw)
                if obj is None:
                    raise ValueError("unparseable JSON")
                rec.update({"ok": True, "raw": obj, "model": MODEL})
                break
            except Exception as e:
                if attempt == 3:
                    rec.update({"ok": False, "error": str(e)[:300]})
                else:
                    await asyncio.sleep(3 * (attempt + 1))
        ckpt_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        ckpt_f.flush()

async def run_eval(rows, ckpt_path, concurrency):
    done = {}
    if os.path.exists(ckpt_path):
        for line in open(ckpt_path):
            try:
                r = json.loads(line)
                done[r["row_id"]] = r
            except Exception:
                pass
    todo = [r for _, r in rows.iterrows() if int(r["row_id"]) not in done or not done[int(r["row_id"])].get("ok")]
    print(f"total={len(rows)}  already done={len(rows)-len(todo)}  to run={len(todo)}")
    client = AsyncOpenAI(base_url=API_BASE, api_key=api_key(), timeout=120, max_retries=0)
    sem = asyncio.Semaphore(concurrency)
    t0 = time.time()
    with open(ckpt_path, "a") as f:
        await asyncio.gather(*[judge_row(client, sem, r, f) for r in todo])
    print(f"elapsed {(time.time()-t0)/60:.1f} min")
    return done

def aggregate(df, done, out_csv, out_md):
    recs = []
    for _, row in df.iterrows():
        r = done.get(int(row["row_id"]))
        if not r or not r.get("ok"):
            continue
        obj = r["raw"]
        rule_v = obj.get("rule", {}) or {}
        llm_v  = obj.get("llm", {}) or {}
        gold   = norm_labels(obj.get("gold"))
        def pack(cand):
            verdicts = cand.get("verdicts") or []
            sup = {v.get("label", "").strip().lower() for v in verdicts if v.get("supported")}
            bad = [f"{v.get('label')}: {v.get('issue','')}".strip(": ")
                   for v in verdicts if not v.get("supported")]
            missing = sorted({str(x).strip().lower() for x in (cand.get("missing") or [])
                              if str(x).strip().lower() in ALLOWED})
            return {"supported": sup, "bad": bad, "missing": missing,
                    "all_ok": bool(verdicts) and not bad and not missing}
        rp, lp = pack(rule_v), pack(llm_v)
        rl, ll = str(row["rule_labels"]).split("|"), str(row["llm_labels"]).split("|")
        jr, jl = jaccard(gold, rl), jaccard(gold, ll)
        winner = "rule" if jr > jl else ("llm" if jl > jr else ("both" if jr > 0 else "neither"))
        recs.append({
            "row_id": int(row["row_id"]), "thread_id": row["thread_id"], "msg_idx": row["msg_idx"],
            "role": row["role"], "sentence": row["sentence"],
            "rule_labels": row["rule_labels"], "llm_labels": row["llm_labels"],
            "gold_labels": "|".join(gold),
            "rule_all_ok": rp["all_ok"], "llm_all_ok": lp["all_ok"],
            "rule_bad_labels": "; ".join(rp["bad"]), "rule_missing": "|".join(rp["missing"]),
            "llm_bad_labels": "; ".join(lp["bad"]), "llm_missing": "|".join(lp["missing"]),
            "rule_vs_gold_jaccard": round(jr, 3), "llm_vs_gold_jaccard": round(jl, 3),
            "winner": winner,
        })
    res = pd.DataFrame(recs)
    res.to_csv(out_csv, index=False)

    n = len(res)
    L = []
    L.append(f"# 严格校验 eval 报告（qwen3.8-flash 审查，n={n}，seed 抽样）\n")
    L.append(f"- 审查模型：`{MODEL}`（thinking=disabled，temperature=0）")
    L.append(f"- 明细：`{out_csv}`\n")
    L.append("## Headline\n")
    L.append(f"| 指标 | rule_labels | llm_labels |\n|---|---|---|")
    L.append(f"| 严格通过率（所有标签被定义支持且无遗漏） | {res['rule_all_ok'].mean():.1%} | {res['llm_all_ok'].mean():.1%} |")
    L.append(f"| 与 gold 平均 Jaccard | {res['rule_vs_gold_jaccard'].mean():.3f} | {res['llm_vs_gold_jaccard'].mean():.3f} |")
    L.append(f"| 主标签=gold 主标签 | {(res.apply(lambda r: r['rule_labels'].split('|')[0]==r['gold_labels'].split('|')[0], axis=1)).mean():.1%} | {(res.apply(lambda r: r['llm_labels'].split('|')[0]==r['gold_labels'].split('|')[0], axis=1)).mean():.1%} |")
    wc = Counter(res["winner"])
    L.append(f"\n## Head-to-head（谁更贴近 gold）\n")
    for k in ["rule", "llm", "both", "neither"]:
        L.append(f"- {k}: {wc.get(k,0)} ({wc.get(k,0)/n:.1%})")
    L.append("\n## 逐标签严格通过率（该标签出现时被判 supported 的比例）\n")
    stat = defaultdict(lambda: [0, 0, 0, 0])  # rule_seen, rule_ok, llm_seen, llm_ok
    def ok_map(bad_str):
        return {b.split(":", 1)[0].strip().lower() for b in str(bad_str).split("; ") if b.strip()}
    for _, r in res.iterrows():
        bad_r, bad_l = ok_map(r["rule_bad_labels"]), ok_map(r["llm_bad_labels"])
        for lab in str(r["rule_labels"]).split("|"):
            stat[lab][0] += 1
            stat[lab][1] += int(lab not in bad_r)
        for lab in str(r["llm_labels"]).split("|"):
            stat[lab][2] += 1
            stat[lab][3] += int(lab not in bad_l)
    L.append("| label | rule 出现 | rule 通过 | llm 出现 | llm 通过 |")
    L.append("|---|---|---|---|---|")
    for lab, (rs, ro, ls, lo) in sorted(stat.items(), key=lambda kv: -(kv[1][0]+kv[1][2])):
        L.append(f"| {lab} | {rs} | {ro/max(1,rs):.0%} | {ls} | {lo/max(1,ls):.0%} |")
    L.append("\n## 典型失败样例（各 winner 前 5，按 gold 修正）\n")
    for w in ["rule", "llm", "neither"]:
        sub = res[res["winner"] == w].head(5)
        if len(sub) == 0:
            continue
        L.append(f"### winner={w}")
        for _, r in sub.iterrows():
            L.append(f"- `{r['rule_labels']}` / `{r['llm_labels']}` → gold `{r['gold_labels']}`: "
                     f"{str(r['sentence'])[:110]}…")
        L.append("")
    with open(out_md, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    return res

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="默认取 out/llm_verify 最新的 verified_*.csv")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--tag", default=PROMPT_VERSION, help="轮次标记（产物文件名带此前缀）")
    ap.add_argument("--ckpt", default=None, help="默认 out/llm_verify/eval_checkpoint_<tag>.jsonl")
    args = ap.parse_args()

    src = args.input or latest("verified_")
    print("input:", src)
    df = pd.read_csv(src)
    if "row_id" not in df:
        df["row_id"] = range(len(df))
    random.seed(args.seed)
    sample = df.sample(min(args.n, len(df)), random_state=args.seed)
    os.makedirs(OUT_DIR, exist_ok=True)
    ckpt = args.ckpt or os.path.join(OUT_DIR, f"eval_checkpoint_{args.tag}.jsonl")

    done = await run_eval(sample, ckpt, args.concurrency)
    # 重新读入完整 checkpoint（含本次新增）
    allrec = {}
    for line in open(ckpt):
        try:
            r = json.loads(line); allrec[r["row_id"]] = r
        except Exception:
            pass
    aggregate(sample, allrec,
              os.path.join(OUT_DIR, f"eval_{args.tag}_{args.n}.csv"),
              os.path.join(OUT_DIR, f"eval_summary_{args.tag}.md"))

if __name__ == "__main__":
    asyncio.run(main())
