"""MemoryCode (arXiv:2502.13791) loader for the retrieval experiment.

A dialogue is a sequence of mentor-mentee sessions that add and update coding instructions; its final session has
coding queries that must follow every instruction in its latest version. So, per dialogue:
  unit   = one session
  oracle = the sessions that gave the latest version of each instruction (the same set for all its queries)
"""
import os

from common import MODELS, Fatal, read_json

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
                        sessions=[s["text"] for s in d["sessions"]], queries=d["sessions"][-1]["history_eval_query"]))
    return out
