#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""文本分类流水线的共用口径：路径、标签解析、设备、类别权重、指标。

`prepare_data.py` / `train_bert.py` / `eval_bert.py` / `predict_bert.py` 全部 import 这里，
避免训练与评测各写一份标签解析（多标签 `a|b` 是取主标签还是取全集，是最常见的对不上数的原因）。
"""
import glob, json, os, random, re, unicodedata
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.dirname(HERE)
REPO_DIR = os.path.dirname(os.path.dirname(SKILL_DIR))          # .../work_dir/my_scripts

DEF_INPUT = os.path.join(REPO_DIR, "out", "llm_verify", "verified_v3.csv")
DEF_OUT = os.path.join(REPO_DIR, "out", "text_classify")
DEF_DATA = os.path.join(DEF_OUT, "data")
DEF_RUNS = os.path.join(DEF_OUT, "runs")
DEF_PROJECT = os.environ.get("CLF_PROJECT", "")       # 默认项目名（空 = "default"）


def project_name(project=None):
    return project or DEF_PROJECT or "default"


def proj_dir(project=None):
    """out/text_classify/<project>/ —— 所有产物先按项目分目录。"""
    return os.path.join(DEF_OUT, project_name(project))


def data_dir_for(project=None, tag=None):
    base = os.path.join(proj_dir(project), "data")
    return f"{base}_{tag}" if tag else base


def resolve_data_dir(project=None):
    """数据目录解析：有 project 只认该项目（含带 tag 的 `data_*`），缺失即报错，避免用错数据集；
    没 project 时走 default → 旧平铺 `data/`。"""
    if not project:
        cands = [data_dir_for(project_name()), DEF_DATA]
        return next((c for c in cands if os.path.isdir(c)), cands[-1])
    path = data_dir_for(project)
    if os.path.isdir(path):
        return path
    alts = sorted(d for d in glob.glob(os.path.join(proj_dir(project), "data*"))
                  if os.path.exists(os.path.join(d, "label_map.json")))
    if alts:
        return alts[-1]
    raise SystemExit(f"项目 {project} 没有数据目录 {path}："
                     f"先跑 prepare_data.py / ingest_analysis.py --project {project}")


def runs_dir_for(project=None):
    return os.path.join(proj_dir(project), "runs")


def reports_dir_for(model_dir, project=None):
    """报告目录：有 project → `<out>/<project>/reports`；
    无 project（旧平铺 `<out>/runs/<run>`）→ 模型所在项目目录的 reports，兼容 `<out>/reports`。"""
    if project:
        return os.path.join(proj_dir(project), "reports")
    run_dir = os.path.dirname(os.path.abspath(model_dir)) if os.path.basename(model_dir) == "model" \
        else os.path.abspath(model_dir)
    return os.path.join(os.path.dirname(os.path.dirname(run_dir)), "reports")


def runs_roots(project=None):
    """找 run 的搜索根。

    显式 project → 只看 `<out>/<project>/runs`，绝不跨项目取模型（否则会用错权重出报告）；
    不指定 project → 扫全部 `<project>/runs`，最后兼容旧平铺 runs/。
    """
    if project:
        return [runs_dir_for(project)]
    roots = sorted(glob.glob(os.path.join(DEF_OUT, "*", "runs")))
    return roots + ([] if DEF_RUNS in roots else [DEF_RUNS])


def legacy_runs():
    """旧平铺 `runs/`（加项目层之前的产物）里的 run 名，只用于报错提示。"""
    if os.path.isdir(DEF_RUNS):
        return sorted(d for d in os.listdir(DEF_RUNS) if os.path.isdir(os.path.join(DEF_RUNS, d)))
    return []


def legacy_hint():
    """指定了 project 却找不到 run 时，说明平铺目录里有什么，避免静默换项目。"""
    olds = legacy_runs()
    return f"；旧平铺 runs/ 下有 {', '.join(olds)}（未归项目，需显式 --model 或去掉 --project）" if olds else ""

DEF_TEXT_COL = os.environ.get("TEXT_COL", "sentence")
DEF_LABEL_COL = os.environ.get("LABEL_COL", "llm_labels")
DEF_GROUP_COL = os.environ.get("GROUP_COL", "thread_id")
LABEL_COL_FALLBACKS = ["llm_labels", "labels", "rule_labels"]   # 指定列缺失时按此顺序回退
DROP_LABELS_DEFAULT = "noise,error"                             # 默认剔除的非任务标签
SEP_RE = re.compile(r"[|,;/]+")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# 底座模型按数据语言自动选择：label_map.base_model（prepare_data/ingest_analysis 写入）> 现场检测 > 英文默认
BASE_MODELS = {"zh": "hfl/chinese-roberta-wwm-ext", "en": "bert-base-uncased"}
BASE_MAX_LEN = {"zh": 48, "en": 64}


def detect_language(texts, sample: int = 2000):
    """按 CJK 字符占比判断语言：>25% 记 zh。返回 (lang, cjk_ratio)。"""
    chars = "".join(str(t) for t in list(texts)[:sample])
    total = sum(1 for c in chars if not c.isspace()) or 1
    frac = len(CJK_RE.findall(chars)) / total
    return ("zh" if frac > 0.25 else "en"), round(frac, 3)


def pick_base_model(meta=None, texts=None):
    """底座解析优先级：label_map.base_model → 检测文本语言推定。返回 (model, lang, source)。"""
    meta = meta or {}
    if meta.get("base_model"):
        return meta["base_model"], meta.get("language") or "auto", "label_map"
    lang, _ = detect_language(texts or [])
    return BASE_MODELS[lang], lang, "detect"


def norm_text(value) -> str:
    """文本归一化：NFKC + 折叠空白。去重与切分都基于它，同一句话才不会同时落 train/test。"""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value or ""))).strip()


def split_labels(value, mode: str = "primary"):
    """`rate_quote|cargo_spec` -> list。primary 只取第一个（主标签），multilabel 取全部。"""
    labs = [l.strip().lower() for l in SEP_RE.split(str(value or "")) if l.strip()]
    if not labs:
        return []
    return labs if mode == "multilabel" else labs[:1]


def resolve_label_col(columns, want: str) -> str:
    if want in columns:
        return want
    for cand in LABEL_COL_FALLBACKS:
        if cand in columns:
            print(f"[label] 列 {want} 不存在，回退到 {cand}")
            return cand
    raise SystemExit(f"找不到标签列 {want}；现有列：{list(columns)}")


def set_seed(seed: int):
    random.seed(seed)
    try:
        import numpy as np
        import torch
    except ImportError:
        return
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(pref: str = "auto"):
    import torch
    if pref and pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(name: str, device):
    import torch
    if name == "auto":
        return torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[name]


def class_weights(counts, n_rows: int, cap: float = 5.0, mode: str = "primary"):
    """类别权重，两种模式的公式不同，都封顶。

    - primary：逆频率 n/(K*count)，夹在 [1/cap, cap]。
    - multilabel：BCE 的 pos_weight = 负正比 (n-count)/count，夹在 [1, cap]（永远不该 <1）。
    两个坑：不封顶时稀有类权重把 loss 顶到不可训练；缺计数时 n/(K*0) 会得到天文数字，
    这里用平均类规模兜底（该权重实际也不会被用到，因为没有样本）。
    """
    present = [c for c in counts.values() if c > 0]
    avg = max(1, int(sum(present) / len(present))) if present else 1
    n_cls = max(1, len(counts))
    out = {}
    for label, cnt in counts.items():
        eff = cnt if cnt > 0 else avg
        if mode == "multilabel":
            weight = (n_rows - eff) / max(1, eff)
            out[label] = float(min(cap, max(1.0, weight)))
        else:
            weight = n_rows / (n_cls * eff)
            out[label] = float(min(cap, max(1.0 / cap, weight)))
    return out


def to_multi_hot(label_lists, label2id):
    """list[list[label]] -> list[list[int]] 多热向量（primary 模式下每行恰好一个 1）。"""
    rows = []
    for labs in label_lists:
        vec = [0] * len(label2id)
        for lab in labs:
            if lab in label2id:
                vec[label2id[lab]] = 1
        rows.append(vec)
    return rows


def calibration_metrics(golds, probs, mode: str = "primary", bins: int = 10, threshold: float = 0.5):
    """校准度量：ECE（期望校准误差）+ 多类 Brier + 平均置信度 + 可靠性分箱。

    `probs` 要和 `mode` 配套（primary 给 softmax，multilabel 给 sigmoid）。ECE 越接近 0 越可信：
    它衡量"模型说 80% 把握的那些句子，实际是不是 80% 对"。换 loss 时 accuracy 可能差不多，
    但 ECE 会明显分化，所以比较 loss 一定要带上这两列。
    """
    import numpy as np
    g, p = np.asarray(golds, dtype=float), np.asarray(probs, dtype=float)
    if g.shape != p.shape:
        raise SystemExit(f"calibration_metrics: golds{g.shape} 与 probs{p.shape} 形状不一致")
    if mode == "primary":
        conf = p.max(1)
        correct = (p.argmax(1) == g.argmax(1)).astype(float)
        brier = ((p - g) ** 2).sum(1).mean()
    else:
        # 多标签的"置信度"要取模型**预测那一侧**的概率：判负时是 1-p，否则 ECE 会把 1/8 的正类占比误读成自信不足
        pred = p >= threshold
        conf = np.where(pred, p, 1 - p).reshape(-1)
        correct = (pred == g.astype(bool)).reshape(-1).astype(float)
        brier = ((p - g) ** 2).sum(1).mean()
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip((conf * bins).astype(int), 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        gap = abs(conf[m].mean() - correct[m].mean())
        ece += gap * m.mean()
        rows.append({"lo": round(float(edges[b]), 2), "hi": round(float(edges[b + 1]), 2),
                     "n": int(m.sum()), "conf": round(float(conf[m].mean()), 4),
                     "acc": round(float(correct[m].mean()), 4)})
    return {"ece": round(float(ece), 4), "brier": round(float(brier), 4),
            "mean_confidence": round(float(conf.mean()), 4),
            "accuracy_or_posrate": round(float(correct.mean()), 4), "bins": rows}


def prf_report(gold_multi, pred_multi, labels):
    """多热指标：逐类 P/R/F1 + macro/weighted + exact-match + Hamming + 基线。

    primary 模式下 exact-match 就是 accuracy；multilabel 模式下就是 subset accuracy。
    majority_baseline = 永远预测最常见的那套标签，exact-match 打不过它就等于没学；
    top_label_share 是单类锚点，用来看稀有类 recall 是否合理。
    """
    n, k = len(gold_multi), len(labels)
    tp = [0] * k
    fp = [0] * k
    fn = [0] * k
    gold_n = [0] * k
    pred_n = [0] * k
    exact = 0
    hamming = 0.0
    for g, p in zip(gold_multi, pred_multi):
        exact += int(g == p)
        hamming += sum(1 for a, b in zip(g, p) if a != b) / max(1, k)
        for i, (a, b) in enumerate(zip(g, p)):
            gold_n[i] += a
            pred_n[i] += b
            tp[i] += int(a and b)
            fp[i] += int(b and not a)
            fn[i] += int(a and not b)
    per = {}
    f1s = []
    for i, lab in enumerate(labels):
        prec = tp[i] / pred_n[i] if pred_n[i] else 0.0
        rec = tp[i] / gold_n[i] if gold_n[i] else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        per[lab] = {"support": gold_n[i], "pred_n": pred_n[i], "precision": round(prec, 4),
                    "recall": round(rec, 4), "f1": round(f1, 4)}
    support_total = sum(gold_n) or 1
    # 基线 = "永远预测训练/评测集里最常见的那一套标签"，primary 下即多数类，multilabel 下才是可比 subset accuracy 的锚点
    combo = Counter(tuple(g) for g in gold_multi)
    top_combo, top_n = combo.most_common(1)[0] if combo else ((), 0)
    top_labels = "|".join(labels[i] for i, v in enumerate(top_combo) if v) or "none"
    return {
        "n": n,
        "exact_match": round(exact / n, 4) if n else 0.0,
        "macro_f1": round(sum(f1s) / k, 4) if k else 0.0,
        "weighted_f1": round(sum(f * gold_n[i] for i, f in enumerate(f1s)) / support_total, 4),
        "hamming_loss": round(hamming / n, 4) if n else 0.0,
        "majority_baseline": round(top_n / n, 4) if n else 0.0,
        "majority_label": top_labels,
        "top_label": labels[gold_n.index(max(gold_n))] if n and any(gold_n) else None,
        "top_label_share": round(max(gold_n) / n, 4) if n and any(gold_n) else 0.0,
        "per_label": per,
    }


def top_confusions(gold_multi, pred_multi, labels, k=15):
    """按主标签统计混淆对（primary 模式最好用；gold == pred 的行不计入）。"""
    def name(vec):
        hits = [labels[i] for i, v in enumerate(vec) if v]
        return hits[0] if hits else "<none>"
    pairs = Counter()
    for g, p in zip(gold_multi, pred_multi):
        if g == p:
            continue
        pairs[(name(g), name(p))] += 1
    return [{"gold": a, "pred": b, "n": c} for (a, b), c in pairs.most_common(k)]


def print_report(report, title=""):
    if title:
        print(f"\n== {title} ==")
    print(f"{'label':24s}{'support':>9s}{'pred':>9s}{'P':>8s}{'R':>8s}{'F1':>8s}")
    print("-" * 58)
    for lab, m in sorted(report["per_label"].items(), key=lambda kv: -kv[1]["support"]):
        print(f"{lab:24s}{m['support']:>9d}{m['pred_n']:>9d}{m['precision']:>8.3f}"
              f"{m['recall']:>8.3f}{m['f1']:>8.3f}")
    print("-" * 58)
    print(f"n={report['n']}  exact={report['exact_match']:.4f}  macro-F1={report['macro_f1']:.4f}"
          f"  weighted-F1={report['weighted_f1']:.4f}  majority基线={report['majority_baseline']:.4f}"
          f" ({report['majority_label']})")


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


def load_spec(model_dir: str):
    """读 runs/<run>/model/label_map.json；没有就从 HF config.json 的 id2label 推断（可评测任意分类 checkpoint）。"""
    path = os.path.join(model_dir, "label_map.json")
    if os.path.exists(path):
        spec = read_json(path)
    else:
        cfg = read_json(os.path.join(model_dir, "config.json"))
        id2label = cfg.get("id2label") or {}
        if not id2label:
            raise SystemExit(f"{model_dir} 既没有 label_map.json 也没有 id2label，无法确定标签表")
        spec = {"labels": [id2label[k] for k in sorted(id2label, key=lambda x: int(x))],
                "mode": "primary", "max_len": 64, "threshold": 0.5, "inferred_from": "config.json"}
    spec.setdefault("max_len", 64)
    spec.setdefault("threshold", 0.5)
    spec.setdefault("mode", "primary")
    return spec


def find_run(model_arg: str, project=None):
    """把 `runs/smoke` / `smoke` / 绝对路径 / 模型目录统一解析成含权重的目录。

    传了 project 只在该项目 runs 下找；没传则按 全部 `<project>/runs` → 旧平铺 runs/ 查找（含 /model 变体）。
    """
    cands = [model_arg, os.path.join(model_arg, "model")]
    for root in runs_roots(project):
        cands += [os.path.join(root, model_arg), os.path.join(root, model_arg, "model")]
    for path in cands:
        if path and os.path.isdir(path) and os.path.exists(os.path.join(path, "label_map.json")):
            return path
    for path in cands:
        if path and os.path.isdir(path):
            return path
    raise SystemExit(f"找不到模型目录（需含 label_map.json / config.json）：{model_arg}"
                     + (legacy_hint() if project else ""))
