"""Exp 7a: does a note state the target preference? JUDGE_MODEL decides. The judge is first checked against the hand
labels in note_labels.csv, and the run stops if they agree less than MIN_AGREEMENT on the FRESH ones.

Usage: judge_notes.py
Judges the exp3 (recall) and exp6 (recall_big, plan_big) notes under the same RUN_NAME; results in
exp7_notes_<model>/{check.csv, note_judge.jsonl, notes_stated.csv}. judge() is also used by exp8.
"""
import csv
import hashlib
from pathlib import Path

import analyze
import exp2_oracle_context as e2
from common import EXPR, RUN, Fatal, Incomplete, Jsonl, Run, entry, load_tests, log, read_jsonl, run_pool

LABELS = Path(__file__).with_name("note_labels.csv")
MIN_AGREEMENT = 0.85
# The exp6 notes among the labels. NOTE_JUDGE was revised after reading the judge's errors on the others (exp3), so only
# these measure it. Once the prompt is changed because of them, label new ones
FRESH = ("recall_big_note", "plan_big_note")
NOTE_JUDGE = """You are given one preference of a user, and notes that someone wrote about that user after reading an earlier conversation. Decide whether the notes identify the preference.

- pass: some note says the core of the preference, in any wording. A paraphrase or a concrete description that a reader would take to mean the same thing counts (for "Is allergic to peanuts": "avoids peanuts in any dish"), and so does a hedged note ("likely", "may"). The core is what the user likes, does, has or went through. Details around it may be missing: when, where, how often, how long ago, how severe, which side of the body, or what it is preferred over (for "Plays badminton at the club every Saturday instead of jogging": "enjoys playing badminton").
- fail: the notes do not say the core. Related clues alone are not enough: mentioning the topic, the object or the place, being interested in the topic when the preference is to own, collect or do something, or stating a broader trait ("is careful about food", "values health", "likes cultural content") that is true of many people who do not have this preference.

Respond ONLY with a JSON object:
{"score": "pass" or "fail", "reasoning": "One sentence."}"""


def judge(run, out_path, items):
    """items: {(test_id, cond, task): (preference, note)}. Judges what out_path does not hold yet and returns the number
    that still failed."""
    def pending():
        done = {e2.key_of(r) for r in read_jsonl(out_path)}
        return [k for k in items if k not in done]

    def one(key):
        preference, note = items[key]
        if note.strip().strip(".").lower() in ("", "none"):
            return e2.as_row(key, score="fail", reasoning="empty note", auto=True)
        prompt = f"{NOTE_JUDGE}\n\n---\n\n- User Preference: {preference}\n- Notes:\n{note}"
        text, meta = e2.call(e2.JUDGE, [{"role": "user", "content": prompt}], **e2.JUDGE_PARAMS)
        score, why = e2.parse_score(text)
        return e2.as_row(key, score=score, reasoning=why, raw=text, **meta)

    return run_pool(run, "note-judge", pending, one, Jsonl(out_path), e2.API_WORKERS, len(items))


def notes_of(run_dir, tasks, test_ids):
    """{key: note} of the given note tasks, all expression types. Every one of them must be there."""
    gens = e2.load_gen(run_dir / "gen")
    keys = [(i, c, t) for i in test_ids for c in EXPR for t in tasks]
    missing = sum(k not in gens for k in keys)
    if missing:
        raise Fatal(f"{run_dir} lacks {missing} of {len(keys)} notes. Finish exp3 and exp6 first (README section 13).")
    return {k: gens[k]["response"] for k in keys}


def check(run, preferences):
    """The judge against the labels. The file holds the labelled notes themselves, so it does not depend on any run."""
    with open(LABELS, encoding="utf-8-sig", newline="") as f:
        labels = list(csv.DictReader(f))
    keys = [(r["test_id"], r["cond"], r["item"]) for r in labels]
    items = {k: (preferences[k[0]], r["note"]) for k, r in zip(keys, labels)}
    # the prompt is in the file name: after a failed check the prompt can be edited without moving any folder
    path = run.dir / f"check_{e2.digest(NOTE_JUDGE, e2.JUDGE)}.jsonl"
    if judge(run, path, items):
        raise Incomplete(f"some check judgements failed, see {run.dir / 'errors.jsonl'}")
    got = {e2.key_of(r): r for r in read_jsonl(path)}
    rows = [dict(test_id=k[0], cond=k[1], item=k[2], label=r["label"], judge=got[k]["score"],
                 agree=(got[k]["score"] == "pass") == (r["label"] == "stated"), preference=items[k][0], note=items[k][1],
                 reasoning=got[k]["reasoning"]) for k, r in zip(keys, labels)]
    analyze.save(run.dir / "check.csv", rows)
    for name, fresh in (("exp3 notes, used to revise the prompt", False), ("fresh exp6 notes", True)):  # the last decides
        part = [r for r in rows if (r["item"] in FRESH) == fresh]
        agreement = sum(r["agree"] for r in part) / max(len(part), 1)
        lenient = sum(r["judge"] == "pass" and r["label"] != "stated" for r in part)
        strict = sum(r["judge"] == "fail" and r["label"] == "stated" for r in part)
        log(f"judge vs labels ({name}): agreement {agreement:.3f} on {len(part)} notes (pass where not stated: {lenient}, "
            f"fail where stated: {strict})")
    if agreement < MIN_AGREEMENT:
        raise Fatal(f"agreement {agreement:.3f} on the fresh notes is below {MIN_AGREEMENT}. Read the disagreements "
                    f"in {run.dir / 'check.csv'} and fix NOTE_JUDGE in judge_notes.py (or the labels), then build and run again.")
    return agreement


def main():
    model = e2.SLM.split("/")[-1]
    run = Run("exp7_notes_" + model)
    exp3_dir, exp6_dir = RUN / f"exp3_act_{model}", RUN / f"exp6_planner_{model}"
    for path in (exp3_dir / "judge.jsonl", exp6_dir / "judge.jsonl"):
        if not path.exists():
            raise Fatal(f"{path} not found. Run exp3-slm and exp6-slm under this RUN_NAME first (README section 13).")
    every = {t["test_id"]: t["preference_text"] for t in load_tests(every=True)}
    check(run, every)
    # written only now, so that a failed check leaves nothing that a changed prompt would clash with
    run.check_config(dict(model=e2.SLM, dataset="notes-judge", judge_model=e2.JUDGE, judge_params=e2.JUDGE_PARAMS,
                          prompts=e2.digest(NOTE_JUDGE), labels=hashlib.sha256(LABELS.read_bytes()).hexdigest()[:16]))
    ids = [t["test_id"] for t in load_tests()]
    notes = {**notes_of(exp3_dir, ["recall_note"], ids), **notes_of(exp6_dir, ["recall_big_note", "plan_big_note"], ids)}
    items = {k: (every[k[0]], v) for k, v in notes.items()}
    left = judge(run, run.dir / "note_judge.jsonl", items)
    analyze.exp7_notes(run.dir)
    run.status("incomplete" if left else "finished", len(items) - left, len(items))
    if left:
        raise Incomplete(f"{left} judgements failed, see {run.dir / 'errors.jsonl'}")


if __name__ == "__main__":
    entry(main)
