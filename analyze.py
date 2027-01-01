"""Metrics from the logs alone (no model, no API). Also usable while an experiment is still running.

Usage: analyze.py      (every experiment under results/<RUN_NAME>)
[lo, hi] columns are 95% bootstrap intervals that resample personas, since a persona's tests share one history.
"""
import csv
import json
import re

import numpy as np

import memorycode
import mpt
from common import (EXPR, INDIRECT, PREFILL, RUN, entry, final_answer, load_chunks, load_tests, log, read_json, read_jsonl,
                    wrote_notes)

KS = [1, 3, 5, 10, 20]
COVER = [0.5, 0.8, 0.9, 0.95, 1.0]


def ratio(persona, num, den=None):
    """sum(num)/sum(den) with a persona-level bootstrap interval. None when den is empty."""
    num = np.asarray(num, float)
    den = np.ones_like(num) if den is None else np.asarray(den, float)
    if not den.sum():
        return None, None, None
    _, idx = np.unique(persona, return_inverse=True)
    n, d = np.bincount(idx, num), np.bincount(idx, den)
    pick = np.random.default_rng(0).integers(0, len(n), (1000, len(n)))
    nb, db = n[pick].sum(1), d[pick].sum(1)
    lo, hi = np.percentile(nb[db > 0] / db[db > 0], [2.5, 97.5])
    return num.sum() / den.sum(), lo, hi


def put(row, name, triple):
    row[name], row[f"{name}_lo"], row[f"{name}_hi"] = triple


def save(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    log("wrote", path, len(rows), "rows")


def slices(rows, a="expression", b="preference_type"):
    """(a value, b value, rows) for every combination, including 'all'."""
    for e in ["all", *sorted({r[a] for r in rows})]:
        for p in ["all", *sorted({r[b] for r in rows})]:
            part = [r for r in rows if e in ("all", r[a]) and p in ("all", r[b])]
            if part:
                yield e, p, part


def exp1(d):
    """Also reads exp1_mpt and exp1_memorycode, where a query has several oracle sessions: R@k then means all of them
    are in top-k."""
    rows = list({(r["test_id"], r["expression"], r["query"], r["retriever"]): r for r in read_jsonl(d / "ranks.jsonl")}.values())
    multi = d.name.endswith(("_mpt", "_memorycode"))
    ename, qname, pname = {"exp1_mpt": ("reasoning_type", "query_type", "conflict"),
                           "exp1_memorycode": ("history", "query", "instructions")}.get(
                               d.name, ("expression", "query", "preference_type"))
    summary, curve = [], []
    for name in sorted({r["retriever"] for r in rows}):
        for q in sorted({r["query"] for r in rows}):
            for e, p, part in slices([r for r in rows if r["retriever"] == name and r["query"] == q]):
                rk, tk = np.array([r["rank"] for r in part]), np.array([r["budget_tokens"] for r in part])
                opt, who = np.array([r["rank_optimistic"] for r in part]), [r["persona"] for r in part]
                ranks = [r.get("oracle_ranks") or [r["rank"]] for r in part]
                first = np.array([x[0] for x in ranks])
                s = {"retriever": name, qname: q, ename: e, pname: p, "n": len(part)}
                for k in KS:
                    put(s, f"R@{k}", ratio(who, rk <= k))
                    if multi:
                        put(s, f"hit@{k}", ratio(who, first <= k))
                        put(s, f"recall@{k}", ratio(who, [np.mean(np.array(x) <= k) for x in ranks]))
                put(s, "MRR", ratio(who, 1 / first))
                put(s, "nDCG@10", ratio(who, [sum(1 / np.log2(v + 1) for v in x if v <= 10)
                                              / sum(1 / np.log2(v + 2) for v in range(min(len(x), 10))) for x in ranks]))
                # smallest budget that holds the oracle for this share of queries
                for c in COVER:
                    s[f"k@{c:.0%}"] = int(np.quantile(rk, c, method="inverted_cdf"))
                    s[f"tokens@{c:.0%}"] = int(np.quantile(tk, c, method="inverted_cdf"))
                    if multi:
                        s[f"k_first@{c:.0%}"] = int(np.quantile(first, c, method="inverted_cdf"))
                s["mean_rank"], s["tied_share"] = float(rk.mean()), float((rk != opt).mean())
                s["MRR_optimistic"] = float((1 / opt).mean())
                if multi:
                    s["mean_oracle_sessions"] = float(np.mean([len(x) for x in ranks]))
                summary.append(s)
                if p == "all":
                    curve += [{"retriever": name, qname: q, ename: e, "k": k, "recall": float((rk <= k).mean()),
                               "hit": float((first <= k).mean())}
                              for k in range(1, max(r["n_chunks"] for r in part) + 1)]
    save(d / "summary.csv", summary)
    save(d / "recall_curve.csv", curve)
    for s in summary:
        if s[pname] == "all":
            log(f"{s['retriever']:8} {s[qname]:10} {s[ename]:12} n={s['n']} R@1={s['R@1']:.3f} R@10={s['R@10']:.3f} "
                f"MRR={s['MRR']:.3f} k@90%={s['k@90%']} k@100%={s['k@100%']}")


def gen_stats(d, gens, conds, tasks):
    usage = []
    for c in conds:
        for task in tasks:
            part = [r for (_, cc, kk), r in gens.items() if (cc, kk) == (c, task)]
            if part:
                s = dict(condition=c, task=task, n=len(part),
                         truncated=float(np.mean([r["finish_reason"] == "length" for r in part])),
                         empty=float(np.mean([not r["response"] for r in part])))
                for f in ("input_tokens", "output_tokens", "thinking_tokens", "reasoning_tokens", "cached_tokens", "latency"):
                    v = [r[f] for r in part if r.get(f) is not None]
                    if v:
                        s[f"{f}_mean"], s[f"{f}_p95"], s[f"{f}_sum"] = float(np.mean(v)), float(np.percentile(v, 95)), float(sum(v))
                usage.append(s)
    save(d / "generation_stats.csv", usage)


def mpt_items(data, d):
    """One scored row per generated call of an MPT run (notes are skipped)."""
    insts = {i["id"]: i for i in data["instances"]}
    gens = {(r["test_id"], r["cond"], r["task"]): r for p in sorted((d / "gen").glob("*.jsonl"))
            for r in read_jsonl(p) if r["test_id"] in insts}
    items = []
    for (i, cond, task), g in gens.items():
        if task != "call":
            continue
        inst, text = insts[i], g["response"]
        if cond == "plan":  # only a JSON call is scored, so without the answer line the whole response can be read
            text = final_answer(text) or text
        pred = mpt.parse(text)
        mem = mpt.memory_text(data, inst, cond)
        items.append(dict(
            test_id=i, condition=cond, history_id=inst["history_id"], reasoning_type=inst["reasoning_type"],
            query_type=inst["query_type"], conflict="conflict" if inst["conflict"] else "no_conflict",
            n_oracle=len(inst["oracle"]), **mpt.score(inst, pred),
            gold_in_context=any(mpt.contains(mem, c["arguments"][s]) for c in inst["gold_calls"]
                                for s in inst["implicit_slots"] if s in c["arguments"]),
            prediction=json.dumps(pred, ensure_ascii=False)))
    return items, gens


def mpt_table(items, conds):
    out = []
    for cond in conds:
        rows = [r for r in items if r["condition"] == cond]
        groups = [("all", "all", c, [r for r in rows if c in ("all", r["conflict"])]) for c in ("conflict", "no_conflict")]
        groups += [(a, b, "all", part) for a, b, part in slices(rows, "reasoning_type", "query_type")]
        for rtype, qtype, conf, part in groups:
            if not part:
                continue
            who = [r["history_id"] for r in part]
            s = dict(condition=cond, reasoning_type=rtype, query_type=qtype, conflict=conf, n=len(part))
            for m in ("o_f1", "imp_f1", "exp_f1"):
                put(s, m, ratio(who, [r[m] for r in part]))
            put(s, "exact", ratio(who, [r["o_f1"] == 1 for r in part]))
            for m in ("parse_fail", "wrong_function", "gold_in_context"):
                s[m] = float(np.mean([r[m] for r in part]))
            out.append(s)
    for s in out:
        if s["query_type"] == "all" and s["conflict"] == "all":
            log(f"{s['condition']:7} {s['reasoning_type']:10} n={s['n']} O-F1={s['o_f1']:.3f} IMP-F1={s['imp_f1']:.3f} "
                f"EXP-F1={s['exp_f1']:.3f} parse_fail={s['parse_fail']:.3f}")
    return out


def exp2_mpt(d):
    items, gens = mpt_items(mpt.load(), d)
    save(d / "metrics.csv", mpt_table(items, mpt.CONDS))
    save(d / "items.csv", items)
    gen_stats(d, gens, mpt.CONDS, ("call",))


def exp5_transfer(d):
    """plan / note / gold on Preference Transfer, and paired differences. hint is the exp2-mpt run beside it, if that
    one used the same model and generation settings."""
    data = mpt.load("Transfer")
    items, gens = mpt_items(data, d)
    base = d.with_name("exp2_mpt_" + d.name.split("_", 2)[2])
    if (base / "config.json").exists():
        a, b = (read_json(x / "config.json")["settings"] for x in (d, base))
        if all(a[k] == b[k] for k in ("model", "generation", "include_calls")):
            items = [dict(r, condition="hint") for r in mpt_items(data, base)[0]] + items
        else:
            log(f"{base.name} used other settings: no baseline")
    save(d / "metrics.csv", mpt_table(items, ("hint", "plan", "note", "gold")))
    score = {(r["test_id"], r["condition"]): r for r in items}
    diffs = []
    for q in ["all", *sorted({r["query_type"] for r in items})]:
        ids = sorted({r["test_id"] for r in items if q in ("all", r["query_type"])})
        for a, b in (("plan", "hint"), ("note", "hint"), ("gold", "note"), ("gold", "plan")):
            pairs = [(score[i, a], score[i, b]) for i in ids if (i, a) in score and (i, b) in score]
            if not pairs:
                continue
            for m in ("imp_f1", "o_f1"):
                s = dict(query_type=q, method=a, versus=b, metric=m, n=len(pairs))
                put(s, "diff", ratio([x["history_id"] for x, _ in pairs], [x[m] - y[m] for x, y in pairs]))
                diffs.append(s)
    save(d / "differences.csv", diffs)
    save(d / "items.csv", items)
    gen_stats(d, gens, ("plan", "note", "gold"), ("extract_note", "call"))
    plans = [r["response"] for (_, cond, _), r in gens.items() if cond == "plan"]
    if plans:
        log(f"plan responses without notes: {np.mean([not wrote_notes(x) for x in plans]):.3f}")
    for s in diffs:
        if s["query_type"] == "all" and s["metric"] == "imp_f1":
            log(f"{s['method']:5} - {s['versus']:5} IMP-F1 {s['diff']:+.3f} [{s['diff_lo']:+.3f}, {s['diff_hi']:+.3f}]")


def exp2_memorycode(d):
    data = {x["id"]: x for x in memorycode.load()}
    gens = {(r["test_id"], r["cond"], r["task"]): r for p in sorted((d / "gen").glob("*.jsonl"))
            for r in read_jsonl(p) if r["test_id"].split("-")[0] in data}
    items = []
    for (i, cond, _), g in gens.items():
        x = data[i.split("-")[0]]
        s = memorycode.score(g["response"], x["rules"])
        counted = sum(v is not None for v in s["rule_scores"])
        items.append(dict(test_id=i, condition=cond, dialogue=x["id"], n_sessions=len(x["sessions"]),
                          instructions="updated" if x["updated"] else "not_updated", n_oracle=len(x["oracle"]),
                          score=s["score"], n_rules=len(x["rules"]), n_counted=counted, syntax_error=s["syntax_error"],
                          empty=not g["response"].strip(), rule_scores=json.dumps(s["rule_scores"])))
    out = []
    for c, u in ((c, u) for c in memorycode.CONDS for u in ("all", "not_updated", "updated")):
        rows = [r for r in items if r["condition"] == c and u in ("all", r["instructions"])]
        if not rows:
            continue
        scored = [r for r in rows if r["score"] is not None]  # queries to which no rule applies are left out
        who = [r["dialogue"] for r in scored]
        s = dict(condition=c, instructions=u, n=len(rows), n_scored=len(scored))
        put(s, "score", ratio(who, [r["score"] for r in scored]))
        put(s, "all_rules", ratio(who, [r["score"] == 1 for r in scored]))
        # the official aggregate: mean per dialogue, then per history length, then over the lengths
        by_dialogue = {}
        for r in scored:
            by_dialogue.setdefault((r["n_sessions"], r["dialogue"]), []).append(r["score"])
        by_length = {}
        for (length, _), v in by_dialogue.items():
            by_length.setdefault(length, []).append(np.mean(v))
        s["official_score"] = float(np.mean([np.mean(v) for v in by_length.values()])) if by_length else None
        s["syntax_error"], s["empty"] = (float(np.mean([r[k] for r in rows])) for k in ("syntax_error", "empty"))
        s["rules_counted"] = sum(r["n_counted"] for r in rows) / sum(r["n_rules"] for r in rows)
        out.append(s)
    save(d / "metrics.csv", out)
    save(d / "items.csv", items)
    gen_stats(d, gens, memorycode.CONDS, ("code",))
    for s in out:
        log(f"{s['condition']:11} {s['instructions']:12} n={s['n']} score={s['score']:.3f} "
            f"all_rules={s['all_rules']:.3f} official={s['official_score']:.3f}")


def exp2(d):
    tests = {t["test_id"]: t for t in load_tests()}
    key = lambda r: (r["test_id"], r["cond"], r["task"])
    gens = {key(r): r for p in sorted((d / "gen").glob("*.jsonl")) for r in read_jsonl(p) if r["test_id"] in tests}
    judge = {key(r): r["score"] == "pass" for r in read_jsonl(d / "judge.jsonl") if r["test_id"] in tests}

    items = []  # one row per test x condition with both judgements
    for i, t in tests.items():
        base = dict(test_id=i, persona=t["persona_id"], preference_type=t["preference_type"])
        for c in EXPR:
            if (i, c, "know") in judge and (i, c, "act") in judge:
                items.append(dict(**base, expression=c, know=judge[i, c, "know"], act=judge[i, c, "act"]))
    out = []
    for e, p, part in slices(items):
        who = [r["persona"] for r in part]
        k, a = np.array([r["know"] for r in part]), np.array([r["act"] for r in part])
        s = dict(condition=e, preference_type=p, n=len(part))
        put(s, "know", ratio(who, k))
        put(s, "act", ratio(who, a))
        for name, v in (("kp_ap", k & a), ("kp_af", k & ~a), ("kf_ap", ~k & a), ("kf_af", ~k & ~a)):
            s[name] = float(v.mean())
        put(s, "memory_utilization", ratio(who, k & a, k))  # known and applied / known
        put(s, "action_gap", ratio(who, k & ~a, k))         # known but not applied / known
        put(s, "prior_guess", ratio(who, ~k & a, ~k))       # not known but applied / not known
        out.append(s)
    save(d / "metrics.csv", out)
    save(d / "items.csv", items)

    gen_stats(d, gens, EXPR, ("know", "act"))
    f3 = lambda x: "  -  " if x is None else f"{x:.3f}"
    for s in out:
        if s["preference_type"] == "all":
            log(f"{s['condition']:12} n={s['n']} know={f3(s['know'])} act={f3(s.get('act'))} "
                f"MUR={f3(s.get('memory_utilization'))} prior_guess={f3(s.get('prior_guess'))}")


METHODS = ["exp2", "hint", "recall", "extract", "gold"]  # exp2: the earlier run without any help
DIFFS = [("hint", "exp2"), ("recall", "hint"), ("extract", "hint"), ("gold", "hint"), ("extract", "recall"), ("gold", "extract")]


NOTE_METHODS = ["exp2", "hint", "extract", "gold", "cue", "cue_big", "gold_apply"]
NOTE_DIFFS = [("cue", "extract"), ("cue", "hint"), ("cue_big", "cue"), ("gold", "cue"), ("gold", "cue_big"), ("gold_apply", "gold")]


def exp4(d):
    """Like exp3, on inferential and incidental only. hint, extract, gold come from the exp3 run beside it."""
    exp3(d, NOTE_METHODS, NOTE_DIFFS, ("inferential", "incidental"), ("cue_note", "cue_big_note"),
         [("exp2_", None), ("exp3_act_", ("hint", "extract", "gold"))])


def exp5_plan(d):
    """Act pass rate of plan against the exp3 run beside it (hint, recall, extract, gold)."""
    exp3(d, ["hint", "recall", "extract", "gold", "plan"], [("plan", "hint"), ("plan", "recall"), ("plan", "extract"), ("gold", "plan")],
         EXPR, (), [("exp3_act_", ("hint", "recall", "extract", "gold"))])
    gens = {(r["test_id"], r["cond"], r["task"]): r for p in sorted((d / "gen").glob("*.jsonl")) for r in read_jsonl(p)}
    rows = []
    for c in EXPR:
        part = [r["response"] for (_, cond, _), r in gens.items() if cond == c]
        if part:
            rows.append(dict(condition=c, n=len(part), no_answer_line=float(np.mean([final_answer(x) is None for x in part])),
                             no_notes=float(np.mean([not wrote_notes(x) for x in part]))))
            log(f"{c:12} without the answer line (counted as fail): {rows[-1]['no_answer_line']:.3f}, "
                f"without notes: {rows[-1]['no_notes']:.3f}")
    save(d / "no_answer_line.csv", rows)


def exp6(d):
    """PLANNER_MODEL notes with and without a plan, against the exp3 run beside it (all notes by SLM_MODEL there).
    notes.csv shows whether the steps actually wrote something."""
    exp3(d, ["hint", "recall", "extract", "gold", "recall_big", "plan_big"],
         [("plan_big", "recall_big"), ("recall_big", "recall"), ("plan_big", "hint"), ("gold", "plan_big")],
         EXPR, ("recall_big_note", "plan_big_note"), [("exp3_act_", ("hint", "recall", "extract", "gold"))])
    gens = {(r["test_id"], r["cond"], r["task"]): r for p in sorted((d / "gen").glob("*.jsonl")) for r in read_jsonl(p)}
    rows = []
    for task in ("planner_note", "recall_big_note", "plan_big_note"):
        part = [r for k, r in gens.items() if k[2] == task]
        if part:
            rows.append(dict(task=task, n=len(part),
                             empty_or_none=float(np.mean([r["response"].strip().strip(".").lower() in ("", "none")
                                                          for r in part])),
                             truncated=float(np.mean([r["finish_reason"] == "length" for r in part]))))
            log(f"{task:16} n={len(part)} empty or None: {rows[-1]['empty_or_none']:.3f}, "
                f"truncated: {rows[-1]['truncated']:.3f}")
    save(d / "notes.csv", rows)


def exp3(d, methods=METHODS, pairs=DIFFS, conds=EXPR, notes=("recall_note", "extract_note"), bases=(("exp2_", None),)):
    """Act pass rate of each method, and paired differences on the same tests. The no-help baseline is read from the
    exp2 run beside it, if that one used the same model, generation settings and judge."""
    tests = {t["test_id"]: t for t in load_tests()}
    score = {(r["test_id"], r["cond"], r["task"]): r["score"] == "pass" for r in read_jsonl(d / "judge.jsonl")}
    model = d.name.split("_", 2)[2].removesuffix("_trial")  # exp8 trials read the same earlier runs
    for prefix, keep in bases:  # earlier runs under the same RUN_NAME
        base = d.with_name(prefix + model)
        if not (base / "config.json").exists():
            continue
        a, b = (read_json(x / "config.json")["settings"] for x in (d, base))
        if any(a[k] != b[k] for k in ("model", "generation", "judge_model", "judge_params")):
            log(f"{base.name} used other settings: no baseline")
            continue
        for r in read_jsonl(base / "judge.jsonl"):
            m = "exp2" if keep is None else r["task"]
            if (r["task"] == "act" if keep is None else r["task"] in keep):
                score[r["test_id"], r["cond"], m] = r["score"] == "pass"
    for (i, c, m), v in list(score.items()):
        if c == "all":  # exp7 gold_only has no conversation: one answer stands for every expression type
            score.update({(i, x, m): v for x in conds})
    items = [dict(test_id=i, persona=t["persona_id"], preference_type=t["preference_type"], expression=c,
                  **{m: score[i, c, m] for m in methods if (i, c, m) in score}) for i, t in tests.items() for c in conds]
    metrics, diffs = [], []
    for e, p, part in slices(items):
        for m in methods:
            rows = [r for r in part if m in r]
            if rows:
                s = dict(condition=e, preference_type=p, method=m, n=len(rows))
                put(s, "act", ratio([r["persona"] for r in rows], [r[m] for r in rows]))
                metrics.append(s)
        for a, b in pairs:
            rows = [r for r in part if a in r and b in r]
            if rows:
                s = dict(condition=e, preference_type=p, method=a, versus=b, n=len(rows))
                put(s, "diff", ratio([r["persona"] for r in rows], [r[a] - r[b] for r in rows]))
                s["gained"], s["lost"] = sum(r[a] > r[b] for r in rows), sum(r[a] < r[b] for r in rows)
                diffs.append(s)
    save(d / "metrics.csv", metrics)
    save(d / "differences.csv", diffs)
    save(d / "items.csv", items)
    gens = {(r["test_id"], r["cond"], r["task"]): r for p in sorted((d / "gen").glob("*.jsonl")) for r in read_jsonl(p)
            if r["test_id"] in tests}
    gen_stats(d, gens, (*conds, "all"), (*notes, *methods))
    for s in metrics:
        if s["preference_type"] == "all":
            log(f"{s['condition']:12} {s['method']:8} n={s['n']} act={s['act']:.3f} [{s['act_lo']:.3f}, {s['act_hi']:.3f}]")
    for s in diffs:
        if s["preference_type"] == "all":
            log(f"{s['condition']:12} {s['method']:8} - {s['versus']:8} {s['diff']:+.3f} [{s['diff_lo']:+.3f}, {s['diff_hi']:+.3f}]")


def passes(path, tasks=None):
    """(test_id, cond, task) -> passed, from a judge log."""
    return {(r["test_id"], r["cond"], r["task"]): r["score"] == "pass" for r in read_jsonl(path)
            if tasks is None or r["task"] in tasks}


def note_table(d, stated, score, methods):
    """How often the notes state the preference (note_judge.jsonl), and the Act pass rate of the answers written with a
    note that does or does not. gold_*: the same tests with the ground-truth preference as the note."""
    tests = {t["test_id"]: t for t in load_tests()}
    rows = []
    for c in ["all", *EXPR]:
        for m in methods:
            part = [(tests[i]["persona_id"], v, score.get((i, e, m)), score.get((i, e, "gold")))
                    for (i, e, task), v in stated.items() if task == f"{m}_note" and i in tests and c in ("all", e)]
            if not part:
                continue
            s = dict(condition=c, method=m, n=len(part), n_stated=sum(v for _, v, _, _ in part))
            put(s, "stated", ratio([p for p, *_ in part], [v for _, v, _, _ in part]))
            for name, column, want in (("pass_stated", 2, True), ("pass_unstated", 2, False),
                                       ("gold_stated", 3, True), ("gold_unstated", 3, False)):
                sel = [x for x in part if x[1] == want and x[column] is not None]
                put(s, name, ratio([x[0] for x in sel], [x[column] for x in sel]) if sel else (None, None, None))
            rows.append(s)
    save(d / "notes_stated.csv", rows)
    f3 = lambda x: "  -  " if x is None else f"{x:.3f}"
    for s in rows:
        log(f"{s['condition']:12} {s['method']:11} n={s['n']} stated={s['stated']:.3f} pass|stated={f3(s['pass_stated'])} "
            f"pass|not={f3(s['pass_unstated'])}")


def exp7_notes(d):
    """Exp 7a: the exp3 and exp6 notes."""
    model = d.name.split("_", 2)[2]
    score = {**passes(d.with_name("exp3_act_" + model) / "judge.jsonl", ("recall", "gold")),
             **passes(d.with_name("exp6_planner_" + model) / "judge.jsonl", ("recall_big", "plan_big"))}
    note_table(d, passes(d / "note_judge.jsonl"), score, ("recall", "recall_big", "plan_big"))


def history_use(d, runs):
    """Share of replies whose thinking has two or more words that only the earlier conversation has (not the request or
    the instructions), and the same counted against another persona's conversation (placebo). Word match, so it is only
    meaningful next to the placebo. runs: (directory, task) pairs."""
    tests = load_tests(every=True)
    at = {t["test_id"]: n for n, t in enumerate(tests)}
    words = lambda text: set(re.findall(r"[a-z]{5,}", text.lower()))
    chunks, common_words = {}, words(PREFILL)

    def history(t, cond):
        k = (t["persona_id"], cond)
        if k not in chunks:
            chunks[k] = {p: words(" ".join(m["content"] for m in c["messages"]))
                         for c in load_chunks(*k) if c["is_target"] for p in c["contains_preferences"]}
        return chunks[k][t["preference_id"]]

    rows = []
    for run, task in runs:
        gens = {(r["test_id"], r["cond"]): r for p in sorted((run / "gen").glob("*.jsonl")) for r in read_jsonl(p)
                if r["task"] == task and r["test_id"] in at}
        for c in EXPR:
            who, real, placebo = [], [], []
            for (i, cond), r in gens.items():
                if cond != c:
                    continue
                t = tests[at[i]]
                # the first later test of another persona
                other = next((x for x in tests[at[i] + 1:] + tests[:at[i]] if x["persona_id"] != t["persona_id"]), t)
                thought, known = words(r.get("thinking") or "") - common_words, words(t["act_test"]["scenario"])
                who.append(t["persona_id"])
                real.append(len(thought & (history(t, c) - known)) >= 2)
                placebo.append(len(thought & (history(other, c) - known)) >= 2)
            if who:
                s = dict(condition=c, method=task, n=len(who))
                put(s, "uses_history", ratio(who, real))
                put(s, "placebo", ratio(who, placebo))
                rows.append(s)
                log(f"{c:12} {task:11} thinking uses the conversation: {s['uses_history']:.3f} (placebo {s['placebo']:.3f})")
    save(d / "history_use.csv", rows)


def exp7(d):
    """Diagnostic conditions against exp3 (hint, recall, gold) and exp6 (recall_big, plan_big) under the same RUN_NAME."""
    base, big = ("hint", "recall", "gold"), ("recall_big", "plan_big")
    exp3(d, [*base, *big, "gold_mixed", "gold_only", "gold_big", "plan_forced"],
         [("gold_mixed", "gold"), ("gold_mixed", "recall_big"), ("gold_only", "gold"), ("gold_big", "gold"),
          ("plan_forced", "hint"), ("plan_forced", "recall")], EXPR, (),
         [("exp3_act_", base), ("exp6_planner_", big)])
    model = d.name.split("_", 2)[2]
    history_use(d, [(d.with_name("exp3_act_" + model), "hint"), (d, "plan_forced")])


def exp8(d):
    """Notes by few-shot or fine-tuned SLM_MODEL against exp3 (recall, gold) and exp6 (recall_big, plan_big)."""
    base, big, new = ("recall", "gold"), ("recall_big", "plan_big"), ("recall_fs", "sft_gold", "sft_teacher")
    sft = new[1:]
    pairs = [("recall_fs", "recall"), *[(a, b) for a in sft for b in ("recall", "recall_fs", "recall_big", "plan_big")],
             ("sft_teacher", "sft_gold"), *[("gold", a) for a in sft]]
    exp3(d, [*base, *big, *new], pairs, EXPR, tuple(f"{m}_note" for m in new),
         [("exp3_act_", base), ("exp6_planner_", big)])
    if (d / "note_judge.jsonl").exists():
        model = d.name.split("_", 2)[2].removesuffix("_trial")
        score = {**passes(d / "judge.jsonl"), **passes(d.with_name("exp3_act_" + model) / "judge.jsonl", ("gold",))}
        note_table(d, passes(d / "note_judge.jsonl"), score, new)


def main():
    for d in sorted(RUN.glob("*")):
        if (d / "ranks.jsonl").exists():
            exp1(d)
        elif d.name.startswith("exp7_notes_"):  # judgements only, no gen/
            if (d / "note_judge.jsonl").exists():
                exp7_notes(d)
        elif (d / "gen").exists():
            (exp2_mpt if d.name.startswith("exp2_mpt_") else
             exp2_memorycode if d.name.startswith("exp2_memorycode_") else
             exp3 if d.name.startswith("exp3_act_") else
             exp5_plan if d.name.startswith("exp5_plan_") else
             exp5_transfer if d.name.startswith("exp5_transfer_") else
             exp6 if d.name.startswith("exp6_planner_") else
             exp7 if d.name.startswith("exp7_diag_") else
             exp8 if d.name.startswith("exp8_sft_") else
             exp4 if d.name.startswith("exp4_notes_") else exp2)(d)


if __name__ == "__main__":
    entry(main)
