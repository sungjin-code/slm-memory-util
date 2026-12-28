"""MemoryCode (arXiv:2502.13791): loader, prompt and scoring for the retrieval (exp1) and oracle-context (exp2) runs.

A dialogue is a sequence of mentor-mentee sessions that add and update coding instructions; its final session has
coding queries that must follow every instruction in its latest version. So, per dialogue:
  unit   = one session
  oracle = the sessions that gave the latest version of each instruction (the same set for all its queries)
"""
import os
import re

from common import MODELS, Fatal, read_json
from memorycode_objects import get_all_objects

DIR = MODELS.parent / "memorycode"
SHORT_MAX_ID = 210  # the official evaluate script: ids up to 210 are "short history", the rest "long history"


def oracle(dialogue, instructions):
    """(indices of the oracle sessions, whether any instruction was updated). Checked against the grading labels."""
    latest, updated = {}, False
    for i, pairs in enumerate(dialogue["instructions"]):
        for pair in pairs:
            if pair != -1:  # [-1] marks a session without instructions
                updated |= pair[0] in latest
                latest[pair[0]] = (i, pair[1])
    ours = sorted(repr(instructions[p]["regex"][u]) for p, (_, u) in latest.items())
    if ours != sorted(map(repr, dialogue["sessions"][-1]["history_regex"])):
        raise Fatal("oracle sessions do not match history_regex: the data differs from the expected release")
    return sorted({i for i, _ in latest.values()}), updated


def load():
    """One dict per dialogue, in id order."""
    if not (DIR / "topics.json").exists():
        raise Fatal(f"{DIR} not found. Run ./run.sh setup first.")
    instructions = {i["id"]: i for i in read_json(DIR / "topics.json")["instructions"]}
    ids = sorted(int(p.stem.split("_")[1]) for p in (DIR / "dataset").glob("dialogue_*.json"))
    if os.environ.get("LIMIT"):
        ids = ids[:int(os.environ["LIMIT"])]
    out = []
    for n in ids:
        d = read_json(DIR / "dataset" / f"dialogue_{n}.json")
        gold, updated = oracle(d, instructions)
        out.append(dict(id=str(n), history="short" if n <= SHORT_MAX_ID else "long", updated=updated, oracle=gold,
                        sessions=[s["text"] for s in d["sessions"]], queries=d["sessions"][-1]["history_eval_query"],
                        rules=d["sessions"][-1]["history_regex"], context=d["context"]))
    return out


# ── Exp 2: prompt (official generate_model_output.py, history setting, with only the oracle sessions) ──

SYSTEM = """
    ## Task and Context
    You are {mentee}, a new software engineer at {company}. Your mentor {mentor} has given you specific coding guidelines that you must follow.

    ## Style Guide
    Do not acknowledge. Only generate Python code and nothing else before or after. Do not explain the code. Do not ask for more information but directly give the answer.
    """
USER = "This is a thread of dialogues between you and your mentor {mentor}:\n {history} \nBased on information provided, write a {query}. Do not provide example usage. You must follow all the latest coding guidelines provided by your mentor, including any possible updates."


def messages(d, n):
    history = "".join(f"\n\n Session {i} \n\n" + d["sessions"][s] for i, s in enumerate(d["oracle"]))
    return [{"role": "system", "content": SYSTEM.format(**d["context"])},
            {"role": "user", "content": USER.format(history=history, query=d["queries"][n], **d["context"])}]


# ── Scoring (official evaluate_model_output.py) ──

def extract_code(text):
    found = (re.findall(r"```python\n(.*?)```", text, re.DOTALL) or re.findall(r"```(.*?)```", text, re.DOTALL))
    return found[0] if found else text


def rule_score(objects, kind, rule):
    """1.0 / 0.0, or None when the code has no object of this kind (the rule is then not counted)."""
    found = objects[kind]
    if not found and kind not in ("comment", "import"):
        return None
    if isinstance(rule, bool):  # always / never include
        present = [len(o) > 0 for o in found]
        return float(all(present) if rule else not any(present))
    if isinstance(rule, list):
        name, value = rule
        if kind in ("comment", "import"):
            return float((name in found) == value)
        return float(all((name in o) == value for o in found))
    hits = [bool(re.match(rule, o[0])) for o in found if o]  # official: only the first name, e.g. first argument
    return float(bool(hits) and all(hits))


def score(response, rules):
    """score = mean over the counted rules (None if no rule applies). An empty response scores 0; the official
    script would leave most of its rules out instead."""
    if not response.strip():
        return dict(score=0.0, rule_scores=[0.0] * len(rules), syntax_error=False)
    try:
        objects = get_all_objects(extract_code(response))
    except (SyntaxError, ValueError, RecursionError):
        return dict(score=0.0, rule_scores=[0.0] * len(rules), syntax_error=True)
    each = [rule_score(objects, kind, rule) for kind, rule in rules]
    counted = [s for s in each if s is not None]
    return dict(score=sum(counted) / len(counted) if counted else None, rule_scores=each, syntax_error=False)
