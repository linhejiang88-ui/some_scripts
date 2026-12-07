#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""文本分类数据分析流水线的共用工具。

check_fields / analyze_labels / fewshot_check / split_dataset 四个脚本都从这里取路径、
字段口径和 LLM 调用。字段口径唯一来源是 <out>/fields.json，且必须经人工
`check_fields.py --confirm` 确认过，后续脚本才会放行——这是本 skill 唯一的"人在环"门禁。
"""
import asyncio, json, os, random, re, sys, unicodedata
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.dirname(HERE)
REPO_DIR = os.path.dirname(os.path.dirname(SKILL_DIR))          # .../work_dir/my_scripts

DEF_INPUT = os.path.join(REPO_DIR, "out", "llm_verify", "verified_v3.csv")
DEF_OUT = os.path.join(REPO_DIR, "out", "text_classify", "analysis")

DEF_TEXT_COL = os.environ.get("TEXT_COL", "sentence")
DEF_LABEL_COL = os.environ.get("LABEL_COL", "llm_labels")
DEF_GROUP_COL = os.environ.get("GROUP_COL", "thread_id")
TEXT_COL_CANDIDATES = ["sentence", "text", "content", "message", "body", "comment", "headline", "title"]
LABEL_COL_FALLBACKS = ["llm_labels", "labels", "rule_labels", "label", "category", "class"]
GROUP_COL_HINTS = ["thread", "group", "conversation", "doc", "ticket", "order", "session", "email", "case"]
SEP_RE = re.compile(r"[|,;/]+")

API_BASE = os.environ.get("LLM_EVAL_BASE",
                          "https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1")
MODEL = os.environ.get("LLM_EVAL_MODEL", "qwen3.8-flash")
EXTRA_BODY = {"thinking": {"type": "disabled"}}


def norm_text(value) -> str:
    """文本归一化：NFKC + 折叠空白。去重、示例池、泄漏检查都基于它。"""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value or ""))).strip()


def split_labels(value):
    """`rate_quote|cargo_spec` -> ['rate_quote', 'cargo_spec']，第一段是主标签（与其余 skill 同口径）。"""
    return [l.strip().lower() for l in SEP_RE.split(str(value or "")) if l.strip()]


def set_seed(seed):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass


def read_json(path, default=None):
    if not os.path.exists(path):
        if default is None:
            raise SystemExit(f"缺少文件：{path}")
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return path


def resolve_out_dir(args, input_hint=None):
    """--out-dir > --tag > 输入文件名 > DEF_OUT 下最近更新过 fields.json 的目录。"""
    if getattr(args, "out_dir", None):
        os.makedirs(args.out_dir, exist_ok=True)
        return args.out_dir
    if getattr(args, "tag", None):
        d = os.path.join(DEF_OUT, args.tag)
        os.makedirs(d, exist_ok=True)
        return d
    if input_hint:
        d = os.path.join(DEF_OUT, os.path.splitext(os.path.basename(input_hint))[0])
        os.makedirs(d, exist_ok=True)
        return d
    if os.path.isdir(DEF_OUT):
        found = [os.path.join(DEF_OUT, x) for x in os.listdir(DEF_OUT)
                 if os.path.exists(os.path.join(DEF_OUT, x, "fields.json"))]
        if found:
            found.sort(key=lambda p: os.path.getmtime(os.path.join(p, "fields.json")), reverse=True)
            if len(found) > 1:
                print(f"[out] 多个分析目录，默认取最新：{found[0]}（分析别的数据集用 --tag）")
            return found[0]
    raise SystemExit("还没有任何分析目录：先运行 check_fields.py --input <csv>")


def require_fields(out_dir):
    path = os.path.join(out_dir, "fields.json")
    if not os.path.exists(path):
        raise SystemExit(f"缺少 {path}：先运行 check_fields.py 体检，并经人工 --confirm")
    fields = read_json(path)
    if not fields.get("confirmed"):
        raise SystemExit("fields.json 仍是初判状态：把 field_report.md 的候选给用户确认，"
                         "再运行 check_fields.py --confirm")
    return fields


def load_dataset(out_dir, drop_labels="", min_chars=3):
    """按确认过的字段读 CSV，统一产出 text/_labels/primary/labels/group/row_id 列。"""
    import pandas as pd
    fields = require_fields(out_dir)
    df = pd.read_csv(fields["input"])
    for col in (fields["text_col"], fields["label_col"]):
        if col not in df.columns:
            raise SystemExit(f"{fields['input']} 已没有列 {col}：fields.json 过期，重跑 check_fields.py")
    df["text"] = df[fields["text_col"]].map(norm_text)
    df["_labels"] = df[fields["label_col"]].map(split_labels)
    df = df[df["_labels"].map(len) > 0]
    drop = [d.strip().lower() for d in str(drop_labels or "").split(",") if d.strip()]
    if drop:
        df = df[~df["_labels"].map(lambda l: l[0] in drop)]
    df = df[df["text"].str.len() >= min_chars]
    df = df.reset_index(drop=True)
    df["row_id"] = df.index.astype(str)
    df["primary"] = df["_labels"].map(lambda l: l[0])
    df["labels"] = df["_labels"].str.join("|")
    gcol = fields.get("group_col")
    df["group"] = df[gcol].astype(str) if gcol and gcol in df.columns else df["row_id"]
    return df, fields


def api_key():
    """优先环境变量 LLM_API_KEY；否则解析 repo 根 AGENTS.md，skill 内不落明文密钥。"""
    key = os.environ.get("LLM_API_KEY")
    if key:
        return key
    agents = os.path.join(REPO_DIR, "AGENTS.md")
    if os.path.exists(agents):
        m = re.search(r'api_key:\s*"([^"]+)"', open(agents, encoding="utf-8").read())
        if m:
            return m.group(1)
    sys.exit('缺少 API key：export LLM_API_KEY=... 或在 repo 根 AGENTS.md 写 api_key: "..."')


def parse_json(text):
    """取回复里第一个 JSON 对象；语法坏了就退化为逐字段正则抽取（模型常在数组元素后加注释）。"""
    text = str(text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", text).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        frag, out = m.group(0), {}
        for km in re.finditer(r'"(\w+)"\s*:\s*(\[[^\]]*\]|"(?:[^"\\]|\\.)*")', frag, re.S):
            k, v = km.group(1), km.group(2)
            if v.startswith("["):
                out[k] = re.findall(r'"((?:[^"\\]|\\.)*)"', v)
            else:
                out[k] = json.loads(v)
        return out or None


async def _chat(client, sem, messages, model, temperature, max_tokens):
    async with sem:
        for attempt in range(5):
            try:
                resp = await client.chat.completions.create(
                    model=model, messages=messages, temperature=temperature,
                    max_tokens=max_tokens, extra_body=EXTRA_BODY)
                return resp.choices[0].message.content or ""
            except Exception as exc:
                if attempt == 4:
                    return f"__ERROR__ {type(exc).__name__}: {exc}"
                await asyncio.sleep(2 * (attempt + 1))


def run_llm(jobs, ckpt=None, model=None, concurrency=16, temperature=0.0, max_tokens=900):
    """jobs=[(key, messages)] -> {key: 原始回复}。ckpt jsonl 支持断点续跑（__ERROR__ 自动重试）。"""
    from openai import AsyncOpenAI
    done = {}
    if ckpt and os.path.exists(ckpt):
        with open(ckpt, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not str(rec.get("text", "")).startswith("__ERROR__"):
                    done[rec["key"]] = rec["text"]
    todo = [(k, m) for k, m in jobs if k not in done]
    out = dict(done)
    if todo:
        client = AsyncOpenAI(api_key=api_key(), base_url=API_BASE)
        sem = asyncio.Semaphore(concurrency)
        sink = open(ckpt, "a", encoding="utf-8") if ckpt else None

        async def worker(key, messages):
            text = await _chat(client, sem, messages, model or MODEL, temperature, max_tokens)
            out[key] = text
            if sink:
                sink.write(json.dumps({"key": key, "text": text}, ensure_ascii=False) + "\n")
                sink.flush()

        async def run_all():
            await asyncio.gather(*[worker(k, m) for k, m in todo])

        asyncio.run(run_all())
        if sink:
            sink.close()
    bad = sum(1 for v in out.values() if str(v).startswith("__ERROR__"))
    if bad:
        print(f"[warn] {bad} 个 LLM 调用失败（重跑本脚本会自动续）")
    return out


def primary_metrics(golds, preds, labels):
    """单标签（primary）指标：逐类 P/R/F1 + accuracy + majority 基线。"""
    st = {l: {"support": 0, "pred_n": 0, "tp": 0} for l in labels}
    correct = 0
    for g, p in zip(golds, preds):
        if g in st:
            st[g]["support"] += 1
        if p in st:
            st[p]["pred_n"] += 1
        if g == p:
            correct += 1
            if g in st:
                st[g]["tp"] += 1
    per = {}
    for l, m in st.items():
        prec = m["tp"] / m["pred_n"] if m["pred_n"] else 0.0
        rec = m["tp"] / m["support"] if m["support"] else 0.0
        per[l] = {"support": m["support"], "pred_n": m["pred_n"], "precision": round(prec, 4),
                  "recall": round(rec, 4),
                  "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0}
    n = len(golds)
    macro = [per[l]["f1"] for l in labels if per[l]["support"]]
    top = Counter(golds).most_common(1)
    return {"n": n, "accuracy": round(correct / n, 4) if n else 0.0,
            "macro_f1": round(sum(macro) / len(macro), 4) if macro else 0.0,
            "majority_baseline": round(top[0][1] / n, 4) if n else 0.0,
            "invalid": sum(1 for p in preds if p not in st),
            "per_label": per}


def top_confusions(pairs, k=15):
    cnt = Counter()
    for g, p in pairs:
        if g != p:
            cnt[(g, p)] += 1
    return [{"gold": a, "pred": b, "n": c} for (a, b), c in cnt.most_common(k)]


def definitions_text(label_defs, labels=None, source="auto"):
    """label_definitions.json -> prompt 用的 '- label: 定义' 块。

    source=given 用现有定义，induced 用 LLM 归纳的；auto 时 agreement=same 优先现有定义，
    否则用归纳定义并附上 exclude（few-shot 复现检验的正是这些边界是否可操作）。
    """
    lines = []
    for lab in (labels or sorted(label_defs)):
        d = label_defs.get(lab) or {}
        ind = d.get("induced") or {}
        if source == "given":
            txt = d.get("given") or ind.get("definition") or "(no definition)"
        elif source == "induced":
            txt = ind.get("definition") or d.get("given") or "(no definition)"
        else:
            if d.get("given") and ind.get("agreement") == "same":
                txt = d["given"]
            else:
                txt = ind.get("definition") or d.get("given") or "(no definition)"
                ex = ind.get("exclude") or []
                if ex:
                    txt += " NOT for: " + "; ".join(str(x) for x in ex[:4])
        lines.append(f"- {lab}: {txt}")
    return "\n".join(lines)
