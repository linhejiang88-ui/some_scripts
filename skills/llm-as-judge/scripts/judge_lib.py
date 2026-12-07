#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""llm-as-judge 共用库：远程 judge API、rubric 加载、prompt 组装、并发+断点续跑。

judge.py 是本 skill 唯一 CLI；别的脚本也可以
`sys.path.insert(0, ".../skills/llm-as-judge/scripts"); import judge_lib` 直接复用
`load_rubric` / `build_messages` / `run_llm`。

三种判定模式（schema 固定，见 references/rubrics.md）：
    pointwise  单条打分：逐 criterion 打分 + overall + verdict(pass/fail) + issues + reason
    pairwise   A/B 对比：逐 criterion 给 A、B 打分 + winner(a/b/tie) + reason
    reference  对照 gold：correct + score + error_type + reason
"""
import asyncio, hashlib, json, os, re, sys, time

HERE = os.path.dirname(os.path.realpath(__file__))          # realpath：从 ~/.codex 软链调用也能定位 repo
SKILL_DIR = os.path.dirname(HERE)
REPO_DIR = os.path.dirname(os.path.dirname(SKILL_DIR))      # .../work_dir/my_scripts
DEF_OUT = os.environ.get("JUDGE_OUT") or os.path.join(REPO_DIR, "out", "llm_judge")

API_BASE = (os.environ.get("LLM_JUDGE_BASE") or os.environ.get("LLM_EVAL_BASE")
            or "https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1")
MODEL = (os.environ.get("LLM_JUDGE_MODEL") or os.environ.get("LLM_EVAL_MODEL") or "qwen3.8-flash")
EXTRA_BODY = {"thinking": {"type": "disabled"}}             # qwen3.8-flash：不关思考，输出会夹推理文本
MODES = ("pointwise", "pairwise", "reference")
DEF_SCALE = {"min": 1, "max": 5}
DEF_MAX_TOKENS = {"pointwise": 700, "pairwise": 800, "reference": 400}
ERROR_PREFIX = "__ERROR__"

DEF_CRITERIA = [
    {"name": "relevance", "definition": "Does the text actually address the task it was given?"},
    {"name": "correctness", "definition": "Are its claims, numbers and conclusions accurate and self-consistent?"},
    {"name": "clarity", "definition": "Is it unambiguous, self-contained and free of filler?"},
]
TEXT_COL_CANDIDATES = ["output", "response", "answer", "prediction", "completion", "text",
                       "sentence", "content", "message", "body", "review"]
B_COL_CANDIDATES = ["output_b", "response_b", "answer_b", "candidate_b", "completion_b", "text_b", "b"]
A_COL_CANDIDATES = ["output_a", "response_a", "answer_a", "candidate_a", "completion_a", "text_a", "a"]
CONTEXT_COL_CANDIDATES = ["input", "prompt", "question", "context", "instruction", "query"]
REF_COL_CANDIDATES = ["reference", "gold", "expected", "label", "labels", "llm_labels", "ground_truth"]


def api_key():
    """优先环境变量（LLM_API_KEY / LLM_JUDGE_API_KEY），否则解析 repo 根 AGENTS.md：skill 内不落明文密钥。"""
    for var in ("LLM_API_KEY", "LLM_JUDGE_API_KEY"):
        if os.environ.get(var):
            return os.environ[var]
    for cand in (os.path.join(REPO_DIR, "AGENTS.md"), os.path.join(os.getcwd(), "AGENTS.md")):
        if os.path.exists(cand):
            m = re.search(r'api_key:\s*"([^"]+)"', open(cand, encoding="utf-8").read())
            if m:
                return m.group(1)
    sys.exit('缺少 API key：export LLM_API_KEY=... 或在 repo 根 AGENTS.md 写 api_key: "..."')


def parse_json(text):
    """取回复里第一个 JSON 对象；语法坏了退化为逐字段正则抽取（模型常在数组元素后加注释）。"""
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
        for km in re.finditer(r'"(\w+)"\s*:\s*(\[[^\]]*\]|"(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?|true|false)', frag, re.S):
            key, val = km.group(1), km.group(2)
            try:
                out[key] = json.loads(val) if not val.startswith("[") else re.findall(r'"((?:[^"\\]|\\.)*)"', val)
            except json.JSONDecodeError:
                out[key] = val
        return out or None


def _criteria(rubric, mode):
    """rubric 自带 criteria 就用它；散文式（freeform）rubric 不塞默认标准；reference 模式可以没有。"""
    fallback = DEF_CRITERIA if (mode != "reference" and not rubric.get("freeform")) else []
    crit = rubric.get("criteria") or fallback
    out = []
    for c in crit:
        if isinstance(c, str):
            out.append({"name": c, "definition": ""})
        else:
            out.append({"name": str(c.get("name", "")).strip(), "definition": str(c.get("definition", "")).strip(),
                        "weight": float(c.get("weight", 1) or 1), "fail_if": str(c.get("fail_if", "") or "").strip()})
    return [c for c in out if c["name"]]


def _lang_clause(rubric):
    lang = str(rubric.get("language", "") or "").lower()
    if lang in ("zh", "cn", "chinese", "中文"):
        return '\n- Write "reason" and "issues" in Chinese; keep criterion names as given.'
    if lang in ("en", "english"):
        return '\n- Write "reason" and "issues" in English.'
    return '\n- Write "reason" and "issues" in the same language as [TEXT].' 


def load_rubric(path=None, mode=None, criteria_inline=None):
    """rubric 来源：--rubric 文件（.json/.yaml/.yml/.md/.txt）> --criteria 内联 > 内置默认。

    返回统一结构 {name, mode, scale, criteria, instructions, language, verdict, few_shot, freeform, source}。
    .md/.txt 视为散文式评分标准，原文进 prompt（freeform），schema 仍按 mode 固定。
    """
    raw, source = {}, (path or "builtin-default")
    if path:
        if not os.path.exists(path):
            sys.exit(f"找不到 rubric：{path}")
        body = open(path, encoding="utf-8").read()
        if path.lower().endswith((".md", ".txt")):
            raw = {"freeform": body.strip()}
        elif path.lower().endswith((".yaml", ".yml")):
            import yaml
            raw = yaml.safe_load(body) or {}
        else:
            raw = json.loads(body)
        if not isinstance(raw, dict):
            sys.exit(f"rubric 必须是对象/字典：{path}")
    rub = {
        "name": raw.get("name") or (os.path.splitext(os.path.basename(path))[0] if path else "default"),
        "mode": (mode or raw.get("mode") or "pointwise"),
        "task": raw.get("task", ""),
        "scale": raw.get("scale") or dict(DEF_SCALE),
        "instructions": raw.get("instructions", ""),
        "language": raw.get("language", ""),
        "verdict": raw.get("verdict") or {},
        "few_shot": raw.get("few_shot") or [],
        "freeform": raw.get("freeform", ""),
        "criteria": raw.get("criteria") or [],
        "source": source,
    }
    if rub["mode"] not in MODES:
        sys.exit(f"未知 mode {rub['mode']}，可选 {MODES}")
    if criteria_inline:
        pairs = []
        for chunk in str(criteria_inline).split("|"):
            if not chunk.strip():
                continue
            name, _, definition = chunk.partition(":")
            pairs.append({"name": name.strip(), "definition": definition.strip()})
        if not pairs:
            sys.exit('--criteria 格式："name: definition | name2: definition2"')
        rub["criteria"] = pairs
    rub["criteria"] = _criteria(rub, rub["mode"])
    rub["scale"] = {"min": int(rub["scale"].get("min", 1)), "max": int(rub["scale"].get("max", 5)),
                    "anchors": rub["scale"].get("anchors") or {}}
    return rub


def pass_threshold(rubric):
    v = float(rubric["verdict"].get("pass_threshold", 0) or 0)
    if v:
        return v
    return round((rubric["scale"]["min"] + rubric["scale"]["max"]) / 2, 2)


def rubric_hash(rubric):
    """rubric + mode 的指纹：写进 checkpoint key，改标准后旧判定自动失效（不会拿旧结论糊弄对比）。"""
    payload = json.dumps({k: rubric.get(k) for k in
                          ("mode", "task", "scale", "instructions", "language", "verdict", "few_shot",
                           "freeform", "criteria")}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]


def _scale_text(rubric):
    sc = rubric["scale"]
    line = f"integer scale {sc['min']}-{sc['max']} ({sc['min']} = worst, {sc['max']} = best)"
    anchors = sc.get("anchors") or {}
    if anchors:
        line += "; anchors: " + "; ".join(f"{k} = {v}" for k, v in sorted(anchors.items(), key=lambda x: str(x[0])))
    return line


def _criteria_block(rubric, mode):
    crit = _criteria(rubric, mode)
    if not crit:
        return ""
    lines = []
    for c in crit:
        weight = "" if mode == "reference" or c.get("weight", 1) in (1, 1.0) else f" (weight {c['weight']:g})"
        lines.append(f"- {c['name']}{weight}: {c['definition']}")
        if c.get("fail_if"):
            lines.append(f"    HARD FAIL: {c['fail_if']}")
    return "\n".join(lines)


def _few_shot_messages(rubric, mode):
    msgs = []
    for ex in rubric["few_shot"][:4]:
        if not isinstance(ex, dict) or "verdict" not in ex:
            continue
        inp = ex.get("input") or {}
        msgs.append({"role": "user", "content": _user_block(mode, inp.get("text", ""), inp.get("text_b"),
                                                             inp.get("context"), inp.get("reference"))})
        msgs.append({"role": "assistant", "content": json.dumps(ex["verdict"], ensure_ascii=False)})
    return msgs


def _user_block(mode, text, text_b=None, context=None, reference=None):
    parts = []
    if context:
        parts.append(f"[TASK / CONTEXT]\n{str(context).strip()}")
    if mode == "pairwise":
        parts.append(f"[ANSWER A]\n{str(text or '').strip()}\n\n[ANSWER B]\n{str(text_b or '').strip()}")
    else:
        parts.append(f"[TEXT]\n{str(text or '').strip()}")
    if reference:
        parts.append(f"[REFERENCE / GOLD]\n{str(reference).strip()}")
    return "\n\n".join(parts)


def build_messages(rubric, text, text_b=None, context=None, reference=None):
    """组装 (system, user) 两条消息；pairwise 的 A/B 顺序由调用方决定（交换位置测 position bias）。"""
    mode = rubric["mode"]
    sc, crit = rubric["scale"], _criteria(rubric, mode)
    names = [c["name"] for c in crit]
    lang = _lang_clause(rubric)
    extra = f"\nAdditional judging rules:\n{rubric['instructions'].strip()}" if rubric.get("instructions") else ""
    free = f"\n\nSCORING GUIDE (authoritative):\n{rubric['freeform'].strip()}" if rubric.get("freeform") else ""
    task = f"\nTask under evaluation: {rubric['task']}" if rubric.get("task") else ""

    crit_block = _criteria_block(rubric, mode)
    scale_text = _scale_text(rubric)

    if mode == "pointwise":
        schema = json.dumps({"scores": {n: sc["max"] for n in (names or ["overall"])},
                             "overall": float(sc["max"]), "verdict": "pass",
                             "issues": ["criterion: concrete problem"], "reason": "one or two sentences"},
                            ensure_ascii=False)
        if crit:
            head = (f"Score each criterion independently on an {scale_text}.\nCriteria:\n{crit_block}")
            overall_rule = "- overall = weighted mean of the criterion scores, rounded to 1 decimal.\n"
            missing_rule = "- If the text cannot be judged on a criterion, give it the low end and record that in issues.\n"
        else:
            head = f"Score the text on an {scale_text}, exactly as the SCORING GUIDE below defines."
            overall_rule = '- Report your score twice: as scores.overall and as overall.\n'
            missing_rule = ""
        system = (
            "You are a strict, impartial evaluator. Judge ONE text at a time and never infer intent beyond it."
            f"{task}\n{head}{free}{extra}\n"
            "Rules:\n"
            "- Use only [TEXT] plus [TASK / CONTEXT] and [REFERENCE / GOLD] when present.\n"
            "- Do not reward length, confident tone, politeness or fancy formatting.\n"
            f"{missing_rule}{overall_rule}"
            f"- verdict = \"pass\" only if overall >= {pass_threshold(rubric)}"
            + (" and no HARD FAIL condition applies" if any(c.get("fail_if") for c in crit) else "")
            + "; otherwise \"fail\".\n"
            f"- issues = concrete defects as \"<criterion>: <problem>\"; empty list when there are none.{lang}\n"
            f"Reply with ONLY a JSON object, no markdown fences, matching:\n{schema}")
    elif mode == "pairwise":
        schema = json.dumps({"scores": {n: {"a": sc["max"], "b": sc["max"]} for n in (names or ["overall"])},
                             "winner": "a", "reason": "one or two sentences"}, ensure_ascii=False)
        head = (f"Score each criterion for both candidates on an {scale_text}, then pick a winner.\n"
                f"Criteria:\n{crit_block}") if crit else (
                f"Compare the two candidates on an {scale_text}, exactly as the SCORING GUIDE below defines, "
                "then pick a winner. Report the score for each side as scores.overall.")
        system = (
            "You are a strict, impartial evaluator comparing TWO candidate answers (A and B) to the same task."
            f"{task}\n{head}{free}{extra}\n"
            "Rules:\n"
            "- Position is meaningless: A is not better for being first. Judge content only.\n"
            "- Do not reward length, confident tone or formatting unless a criterion asks for it.\n"
            "- Score both candidates before deciding; winner must follow from the scores.\n"
            "- winner = \"tie\" when neither is meaningfully better (or both are equally bad).\n"
            f"- reason states the decisive difference in one or two sentences.{lang}\n"
            f"Reply with ONLY a JSON object, no markdown fences, matching:\n{schema}")
    else:
        schema = json.dumps({"correct": True, "score": sc["max"], "error_type": "none",
                             "reason": "one sentence"}, ensure_ascii=False)
        system = (
            "You are a strict grader comparing a candidate [TEXT] against a [REFERENCE / GOLD] answer."
            f"{task}\nJudge semantic agreement, not wording.{free}{extra}\n"
            f"Score on an {scale_text}: {sc['max']} = fully equivalent, {sc['min']} = opposite or unusable.\n"
            "error_type is exactly one of:\n"
            "- none: same answer/label(s) as the reference (wording, order, case, units may differ)\n"
            "- partial: matches some but not all of the reference\n"
            "- missing: omits the reference's key content\n"
            "- wrong: contradicts the reference\n"
            "- extra: adds unsupported content that changes the meaning\n"
            "- format: same content but unusable format (e.g. prose where a label was required)\n"
            + ("Also weigh these aspects when choosing error_type:\n" + crit_block + "\n" if crit else "") +
            "- correct = true only for error_type \"none\" (or \"format\" when the content is identical)."
            f"{lang}\nReply with ONLY a JSON object, no markdown fences, matching:\n{schema}")

    messages = [{"role": "system", "content": system}]
    messages += _few_shot_messages(rubric, mode)
    messages.append({"role": "user", "content": _user_block(mode, text, text_b, context, reference)})
    return messages


async def _chat(client, sem, messages, model, temperature, max_tokens, timeout, attempts=5):
    async with sem:
        for attempt in range(attempts):
            try:
                resp = await client.chat.completions.create(
                    model=model, messages=messages, temperature=temperature,
                    max_tokens=max_tokens, extra_body=EXTRA_BODY, timeout=timeout)
                usage = getattr(resp, "usage", None)
                return {"text": resp.choices[0].message.content or "",
                        "pt": getattr(usage, "prompt_tokens", 0) or 0,
                        "ct": getattr(usage, "completion_tokens", 0) or 0}
            except Exception as exc:                                   # 限流/超时/5xx 一律退避重试
                if attempt == attempts - 1:
                    return {"text": f"{ERROR_PREFIX} {type(exc).__name__}: {exc}"[:500], "pt": 0, "ct": 0}
                await asyncio.sleep(2 * (attempt + 1))


def run_llm(jobs, ckpt=None, model=None, concurrency=16, temperature=0.0,
            max_tokens=800, timeout=120, label="judge"):
    """jobs=[(key, messages)] -> ({key: {"text","pt","ct"}}, stats)。

    ckpt jsonl 断点续跑：只跳过成功记录，失败行不写 ckpt（下次自动重试）。
    key 建议带 rubric_hash，改评分标准即自动失效。
    """
    from openai import AsyncOpenAI
    done, cached = {}, 0
    if ckpt and os.path.exists(ckpt):
        with open(ckpt, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("key") and not str(rec.get("text", "")).startswith(ERROR_PREFIX):
                    done[rec["key"]] = {"text": rec["text"], "pt": rec.get("pt", 0), "ct": rec.get("ct", 0)}
    todo = [(k, m) for k, m in jobs if k not in done]
    cached = len(done)
    stats = {"total": len(jobs), "cached": cached, "calls": 0, "errors": 0,
             "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}
    for rec in done.values():
        stats["prompt_tokens"] += rec["pt"]
        stats["completion_tokens"] += rec["ct"]
    if not todo:
        print(f"[{label}] {len(jobs)} 条全部命中缓存（{os.path.basename(ckpt or 'ckpt')}），未调用 API")
        return done, stats

    client = AsyncOpenAI(api_key=api_key(), base_url=API_BASE, max_retries=1)
    sem = asyncio.Semaphore(concurrency)
    sink = open(ckpt, "a", encoding="utf-8") if ckpt else None
    started, finished = time.time(), 0

    async def worker(key, messages):
        nonlocal finished
        rec = await _chat(client, sem, messages, model or MODEL, temperature, max_tokens, timeout)
        done[key] = rec
        finished += 1
        stats["calls"] += 1
        stats["prompt_tokens"] += rec["pt"]
        stats["completion_tokens"] += rec["ct"]
        if rec["text"].startswith(ERROR_PREFIX):
            stats["errors"] += 1
        elif sink:
            sink.write(json.dumps({"key": key, "text": rec["text"], "pt": rec["pt"], "ct": rec["ct"]},
                                  ensure_ascii=False) + "\n")
            sink.flush()
        if finished % 50 == 0 or finished == len(todo):
            print(f"[{label}] {finished}/{len(todo)}（失败 {stats['errors']}）"
                  f"{time.time() - started:.0f}s", flush=True)

    async def run_all():
        await asyncio.gather(*(worker(k, m) for k, m in todo))

    try:
        asyncio.run(run_all())
    finally:
        if sink:
            sink.close()
    stats["seconds"] = round(time.time() - started, 1)
    rate = stats["calls"] / stats["seconds"] if stats["seconds"] else 0
    print(f"[{label}] 完成 {stats['calls']} 次调用 / {stats['seconds']}s（{rate:.1f} 条/秒，"
          f"失败 {stats['errors']}，tokens {stats['prompt_tokens']}+{stats['completion_tokens']}）")
    if stats["errors"]:
        print(f"[warn] {stats['errors']} 条判定失败：重跑同一命令会自动只补这些行")
    return done, stats


def detect_col(df, candidates, explicit=None, required=False, what="列", exclude=()):
    """显式指定优先；否则按候选名猜（跳过 exclude）；猜不到且 required 就退出并打印可用列。"""
    cols = [str(c) for c in df.columns]
    skip = {str(x) for x in exclude if x}
    if explicit:
        for name in (explicit if isinstance(explicit, (list, tuple)) else [explicit]):
            if name and name in cols:
                return name
            if name:
                sys.exit(f"--{what} 指定的列 {name} 不在输入里，可用列：{cols}")
        return None
    avail = [c for c in cols if c not in skip]
    low = {c.lower(): c for c in avail}
    for cand in candidates:
        if cand in avail:
            return cand
        if cand in low:
            return low[cand]
    if required:
        sys.exit(f"猜不到{what}，请显式指定；输入列：{cols}")
    return None


def detect_pair_cols(df, a_col=None, b_col=None, exclude=()):
    """pairwise 的 A/B 列：显式优先，其次找同词干的 `x_a`/`x_b`（也认 _1/_2、_old/_new）。"""
    cols = [str(c) for c in df.columns]
    skip = {str(x) for x in exclude if x}
    if a_col and b_col:
        return a_col, b_col
    stems = {}
    for col in cols:
        if col in skip:
            continue
        m = re.match(r"^(.*?)[_\-\s]?(a|b|1|2|old|new|base|cand)$", col, re.I)
        if m and m.group(1):
            stems.setdefault(m.group(1).lower(), {})[m.group(2).lower()] = col
    for stem, found in stems.items():
        left = found.get("a") or found.get("1") or found.get("old") or found.get("base")
        right = found.get("b") or found.get("2") or found.get("new") or found.get("cand")
        if left and right and left != right:
            return (a_col or left), (b_col or right)
    a = a_col or detect_col(df, A_COL_CANDIDATES, required=True, what="text-col", exclude=skip)
    b = b_col or detect_col(df, B_COL_CANDIDATES, required=True, what="text-col-b", exclude=skip | {a})
    return a, b


def read_items(path):
    """CSV / TSV / JSONL / JSON 数组 -> pandas.DataFrame（保留原始列，判定结果另加 judge_* 列）。"""
    import pandas as pd
    if not os.path.exists(path):
        sys.exit(f"找不到输入文件：{path}")
    low = path.lower()
    if low.endswith((".jsonl", ".ndjson")):
        return pd.read_json(path, lines=True)
    if low.endswith(".json"):
        data = json.load(open(path, encoding="utf-8"))
        return pd.DataFrame(data if isinstance(data, list) else data.get("items", data))
    sep = "\t" if low.endswith((".tsv", ".txt")) else ","
    return pd.read_csv(path, sep=sep)


def sample_items(df, n=None, group_col=None, per_group=None, seed=42):
    """--sample N 随机抽 N 条；--sample-per-group N --group-col COL 每组抽 N 条（分层抽检用）。"""
    import numpy as np, pandas as pd
    rng = np.random.default_rng(seed)
    if per_group and group_col:
        if group_col not in df.columns:
            sys.exit(f"--group-col {group_col} 不在输入列里")
        parts = []
        for _, block in df.groupby(group_col, dropna=False):
            take = min(int(per_group), len(block))
            idx = rng.choice(len(block), size=take, replace=False)
            parts.append(block.iloc[sorted(idx)])
        out = pd.concat(parts) if parts else df.iloc[:0]
        print(f"[sample] 按 {group_col} 分层抽 {len(out)} 条（{len(parts)} 组 × ≤{per_group}，seed={seed}）")
        return out
    if n:
        n = min(int(n), len(df))
        idx = rng.choice(len(df), size=n, replace=False)
        out = df.iloc[sorted(idx)]
        print(f"[sample] 随机抽 {n}/{len(df)} 条（seed={seed}）")
        return out
    return df
