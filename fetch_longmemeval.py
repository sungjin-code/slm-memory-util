"""Download LongMemEval (cleaned release, MIT) into DATA_DIR/longmemeval and report its oracle labels. Rerun to resume.

Usage: fetch_longmemeval.py [oracle s m]      default: oracle s   (m is 2.7 GB)
  oracle: each question with its evidence sessions only
  s, m  : the same questions inside long haystacks; answer_session_ids and has_answer mark the evidence
"""
import sys
from collections import Counter

from huggingface_hub import hf_hub_download

from common import DATA, entry, log, read_json

REPO = "xiaowu0162/longmemeval-cleaned"
FILES = {"oracle": "longmemeval_oracle.json", "s": "longmemeval_s_cleaned.json", "m": "longmemeval_m_cleaned.json"}
OUT = DATA.parent / "longmemeval"


def describe(name, rows):
    n_evidence, n_turns, missing, no_turn = Counter(), Counter(), 0, []
    for q in rows:
        sessions = dict(zip(q["haystack_session_ids"], q["haystack_sessions"]))
        gold = q["answer_session_ids"]
        n_evidence[len(gold)] += 1
        missing += any(g not in sessions for g in gold)
        turns = sum(bool(t.get("has_answer")) for g in gold for t in sessions.get(g, []))
        n_turns[turns] += 1
        if not turns:
            no_turn.append(q["question_id"])
    sizes = sorted(len(q["haystack_sessions"]) for q in rows)
    log(f"{name}: {len(rows)} questions, abstention {sum(q['question_id'].endswith('_abs') for q in rows)}")
    log(f"  types: {dict(Counter(q['question_type'] for q in rows))}")
    log(f"  haystack sessions min/median/max: {sizes[0]}/{sizes[len(sizes) // 2]}/{sizes[-1]}")
    log(f"  evidence sessions per question: {dict(sorted(n_evidence.items()))}, missing from haystack: {missing}")
    log(f"  has_answer turns per question: {dict(sorted(n_turns.items()))}")
    log(f"  questions without a has_answer turn: {len(no_turn)}, of which abstention: {sum(i.endswith('_abs') for i in no_turn)}")


def main(*names):
    for name in names or ("oracle", "s"):
        path = hf_hub_download(REPO, FILES[name], repo_type="dataset", local_dir=OUT)
        log("saved", path)
        describe(name, read_json(path))


if __name__ == "__main__":
    entry(lambda: main(*sys.argv[1:]))
