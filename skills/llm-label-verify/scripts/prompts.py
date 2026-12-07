#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分类 prompt 的唯一来源：classifier（`run_verify.py`）与 judge（`eval_verify.py`）共用同一份 LABEL_DEFS。

迭代 prompt 只改这个文件 —— LABEL_DEFS（标签定义）+ SYSTEM_PROMPT（消歧规则）+ PROMPT_VERSION，
两个脚本自动同步，不会出现“改了 classifier 忘了 judge”。
"""
import re

PROMPT_VERSION = "v3"   # 迭代时同步 out/llm_verify 产物命名与 SKILL.md 的版本说明

# ---------- 标签体系（v3：按 judge 抽检结果收紧边界；judge 端 import 本文件，不再另存副本） ----------
# 顺序 = 规则优先级（越靠前越具体；主标签取最具体的命中项）
LABEL_DEFS = [
    ("demurrage",
     "Demurrage / despatch / detention: compensation for time lost beyond allowed laytime."),
    ("laytime_terms",
     "Laytime terms: laytime, SHINC/SHEx/PWWWD, loading/discharging RATE (how fast cargo moves), "
     "l/d rate, cargo readiness, free pratique. Date/availability questions belong to schedule_availability."),
    ("incoterm_boundary",
     "Cost boundary / Incoterms: CIF/FOB/CFR/DAP/DDP/EXW/FAS/DPU, all-in, inclusive vs exclusions "
     "(ex fuel/dues/taxes), lumpsum, dead freight. Usually secondary to rate_quote, not the primary label."),
    ("vessel_particulars",
     "Vessel particulars: DWT/deadweight, LOA, drafts, beam, flag, built year, holds, gear, speed, "
     "consumption, GRT, cranes, hatches, general vessel specs."),
    ("quality_compliance",
     "Cargo quality & compliance as the SUBJECT: sulphur, IMO class, UN/CAS number, certificates, "
     "fumigation, grade/moisture/temperature/cleanliness/contamination/flash point. A passing 'quality' "
     "adjective ('high-quality service') does NOT count."),
    ("payment_insurance",
     "Payment method/terms or insurance as the SUBJECT: payment terms, LC, TT, insurance, war risk, "
     "P&I, bank guarantee, deposit/prepayment arrangements, credit terms. Incidental 'pay' wording "
     "inside an offer recap does NOT count."),
    ("docs_contract",
     "Documents & contract: recap, charter party (C/P), fixture note, contract, documents, bill of "
     "lading (B/L), invoice, PO, paperwork, signing, clauses, summary of terms."),
    ("port_ops",
     "Port operations: the physical port logistics or port-side charges themselves — berth assignment, "
     "port agents, pilots, stevedores, terminal ops, port dues/charges, warehousing, lightering, "
     "transshipment. NOT for: port names in a route (route_port), loading windows (schedule_availability), "
     "fees merely included in a freight quote (rate_quote/incoterm_boundary)."),
    ("route_port",
     "Route & ports as locations: loading/discharge port, port names, 'from X to Y', via, destination. "
     "Port dues/operations -> port_ops; dates at a port -> schedule_availability."),
    ("schedule_availability",
     "Schedule & availability: vessel availability/position, open at/in, spot, laycan, ETD, schedule, "
     "delivery dates, prospective loading/discharging WINDOWS, 'when would/can', postponing dates. "
     "Very common in chartering chatter — check for it before using generic labels."),
    ("counter_offer",
     "Pushing to move an EXISTING rate: counter, meet in the middle, too high, reduce, discount, "
     "workable, cheaper, cap, negotiate, better rate, improve, come down, sharpen, revise, budget, "
     "'something closer to USD X'. Primary label whenever a stated/requested figure is framed as "
     "negotiating away from an existing rate."),
    ("rate_quote",
     "Stating or requesting a price/rate figure as such: quote/quotation, freight rate, pricing/price, "
     "currency amounts (USD 7.5, $51/MT), per MT/ton figures, freight indication, best offer, cost per. "
     "If the sentence instead pushes an existing rate up/down, make counter_offer the PRIMARY label "
     "(rate_quote secondary only when a figure is actually stated)."),
    ("cargo_spec",
     "Cargo quantity/identity as the SUBJECT: tonnage figures (95000 MT), cargo/commodity/parcel/stem, "
     "shipment size, 'how many tonnes'. 'per MT' used merely as the unit of a price -> rate_quote only; "
     "a passing mention of 'cargo' without a quantity question -> do NOT assign."),
    ("closing_confirm",
     "The speaker HIMSELF accepting/finalizing: accept, agree, proceed with the deal, go ahead, finalize, "
     "confirm the booking. Asking the other party whether THEY want to proceed ('would you like me to "
     "proceed?') is a follow-up, NOT closing_confirm."),
    ("social_admin",
     "Social/administrative exchanges that ask nothing about the business matter: greetings, thanks, "
     "sign-offs ('kind regards'), mentioning an attachment, RSVP, scheduling a call/meeting, forwarding "
     "an email. NEVER use for 'let me know / contact me / does this work for you' follow-ups "
     "(generic_followup), and NEVER as a secondary label on a sentence that has a business topic."),
    ("generic_followup",
     "Vague request or follow-up about the matter at hand with NO specific business topic: 'let me know', "
     "'let me know your thoughts', 'please advise', 'any updates?', 'don\u2019t hesitate to contact / get "
     "back to me', 'if this works for your team', 'if I can assist further', 'could you handle this?', "
     "'would you like me to proceed?'. These are follow-ups, NOT social_admin. If any concrete topic "
     "(rate, date, document, cargo, port, vessel...) is mentioned, use that topic label instead."),
    ("noise",
     "Marketing/tracking noise: 'did you know', unsubscribe links, mailtracker, click here, "
     "limited-time offers, www/http links."),
    ("other",
     "Real business sentence that fits NONE of the categories above (rare; double-check topics first)."),
]
ALLOWED = {name for name, _ in LABEL_DEFS}

SYSTEM_PROMPT = (
    "You classify single sentences from maritime dry-bulk shipping negotiation emails "
    "(chartering / cargo inquiries). Assign 1 or 2 labels from this list, most specific first:\n\n"
    + "\n".join(f"- {n}: {d}" for n, d in LABEL_DEFS)
    + "\n\nRules:\n"
    "1. Use at most 2 labels; the FIRST label is the primary topic.\n"
    "2. A specific topic ALWAYS beats generic labels. generic_followup only if the sentence contains no "
    "concrete business topic; social_admin only for non-business chatter; other is rare.\n"
    "3. Disambiguation boundaries:\n"
    "   - negotiating an existing rate (closer to / too high / do better) -> counter_offer primary;\n"
    "   - stating or requesting a figure as such -> rate_quote;\n"
    "   - port names/route -> route_port, port logistics & dues -> port_ops, cost in/out of quote -> incoterm_boundary;\n"
    "   - cargo quantity/commodity as subject -> cargo_spec (unit \u2018per MT\u2019 of a price -> rate_quote only);\n"
    "   - laycan/dates/windows/availability -> schedule_availability (laytime terms secondary if also discussed);\n"
    "   - speaker accepting/finalizing -> closing_confirm; asking whether the other side wants to proceed -> generic_followup;\n"
    "   - 'let me know / let me know your thoughts / does this work for you / don\u2019t hesitate to contact me' "
    "-> generic_followup, NOT social_admin; social_admin never co-occurs with a topic label.\n"
    "4. Marketing/tracking junk gets exactly: noise\n"
    "5. Reply with ONLY the labels joined by a pipe, e.g. rate_quote|cargo_spec. No explanation.\n"
)

def parse_labels(text):
    found = re.findall("|".join(sorted(ALLOWED, key=len, reverse=True)), text.lower())
    out, seen = [], set()
    for f in found:
        if f not in seen:
            seen.add(f); out.append(f)
        if len(out) == 2:
            break
    return out or ["other"]
