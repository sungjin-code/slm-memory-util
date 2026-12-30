"""MPT (arXiv:2604.17886) helpers: parsing, prompt, scoring. Ported from the mpt-slm-pilot code
(src/data.py, conditions.py, prompt.py, parse.py, evaluate.py) so this repo runs on its own."""
import json
import os
import re

from common import MODELS, Fatal, read_json

DIR = MODELS.parent / "mpt"
PROCESSED = DIR / "processed.json"
CONDS = ["oracle"]  # no zero-memory baseline
INCLUDE_CALLS = (os.environ.get("MPT_INCLUDE_CALLS") or "1") == "1"  # show each session's executed API calls

_CALL = re.compile(r'^\s*(\w+)\((.*)\)\s*$', re.S)
_ARG = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def parse_call(s):
    m = _CALL.match(s)
    if not m:
        raise ValueError(f"bad call string: {s[:120]}")
    return m.group(1), _ARG.findall(m.group(2))


def load(reasoning=None):
    """reasoning: keep only that type (LIMIT counts after the filter)."""
    if not PROCESSED.exists():
        raise Fatal(f"{PROCESSED} not found. Run ./run.sh setup first.")
    data = read_json(PROCESSED)
    if reasoning:
        data["instances"] = [i for i in data["instances"] if i["reasoning_type"] == reasoning]
    if os.environ.get("LIMIT"):
        data["instances"] = data["instances"][:int(os.environ["LIMIT"])]
    return data


# ── Text: one session is one retrieval unit ──

def session_text(s):
    lines = [f"[Session {s['idx']}]"] + [f"{who}: {text}" for who, text in s["turns"]]
    if INCLUDE_CALLS and s["calls"]:
        lines.append("Executed API calls: " + "; ".join(s["calls"]))
    return "\n".join(lines)


def query_text(inst):
    """All turns up to the last user turn."""
    q = inst["query"]
    last = max((i for i, (who, _) in enumerate(q) if who == "User"), default=len(q) - 1)
    return "\n".join(text for _, text in q[:last + 1])


def memory_text(data, inst, cond):
    sessions = data["histories"][inst["history_id"]]
    return "\n\n".join(session_text(sessions[i]) for i in inst["oracle"])


# ── Prompt ──

SYSTEM = (
    "You are a tool-calling assistant. Given the API schema, the user's memory, and the conversation, "
    "output exactly one API call as JSON: "
    '{"function": "<name>", "arguments": {"<slot>": "<value>"}}. '
    "Fill arguments the user stated. Also fill arguments the user omitted when the memory supports a "
    "value for them. Omit any argument you cannot justify. Output only the JSON."
)
SLOT = "<<MEMORY>>"
USER_TMPL = "## API schema\n{schema}\n\n## Memory\n<memory>\n" + SLOT + "\n</memory>\n\n## Conversation\n{query}\n\nAPI call:"


def messages(data, inst, cond):
    q = "\n".join(f"{who}: {text}" for who, text in inst["query"])
    user = USER_TMPL.format(schema=json.dumps([data["schema"][f] for f in inst["functions"]], ensure_ascii=False), query=q)
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user.replace(SLOT, memory_text(data, inst, cond), 1)}]


def parse(raw):
    """First JSON object with a function name, or None."""
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).replace("```json", "").replace("```", "")
    dec, i = json.JSONDecoder(), 0
    while (i := text.find("{", i)) != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        fn = obj.get("function", obj.get("name")) if isinstance(obj, dict) else None
        if fn:
            args = obj.get("arguments", obj.get("args", {}))
            return {"function": fn, "arguments": args if isinstance(args, dict) else {}}
        i = end
    return None


# ── Scoring: EXP / IMP / O-F1 (paper §5.2) ──

def norm(v):
    s = re.sub(r"\s+", " ", str(v).strip().lower())
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except (ValueError, OverflowError):
        return s


def contains(text, value):
    """Whole-token containment (so '4' does not match '14')."""
    v, t = norm(value), re.sub(r"\s+", " ", str(text).lower())
    return bool(v) and re.search(rf"(?<![a-z0-9]){re.escape(v)}(?![a-z0-9])", t) is not None


def _f1(tp, p, g):
    return 1.0 if p == g == 0 else 2 * tp / (p + g)


def _one(inst, gold, pred):
    gargs = {k: v for k, v in gold["arguments"].items() if v not in (None, "")}
    imp = set(inst["implicit_slots"])
    is_imp = lambda s: s in imp or (s not in gargs and s in inst["target_slots_fn"])  # overfilling is penalized
    pargs = {k: v for k, v in pred["arguments"].items() if v not in (None, "")}
    if pred["function"] != gold["function"]:
        return dict(exp_f1=0.0, imp_f1=0.0, o_f1=0.0, wrong_function=True)
    tp = {True: 0, False: 0}
    for s in set(gargs) & set(pargs):
        tp[is_imp(s)] += norm(gargs[s]) == norm(pargs[s])
    n = lambda a, k: sum(is_imp(s) == k for s in a)
    return dict(exp_f1=_f1(tp[False], n(pargs, False), n(gargs, False)),
                imp_f1=_f1(tp[True], n(pargs, True), n(gargs, True)),
                o_f1=_f1(tp[True] + tp[False], len(pargs), len(gargs)), wrong_function=False)


def score(inst, pred):
    """Best of the acceptable gold alternatives (imp_f1, then o_f1)."""
    if pred is None:
        return dict(exp_f1=0.0, imp_f1=0.0, o_f1=0.0, wrong_function=False, parse_fail=True)
    best = max((_one(inst, g, pred) for g in inst["gold_calls"]), key=lambda r: (r["imp_f1"], r["o_f1"]))
    return dict(best, parse_fail=False)
