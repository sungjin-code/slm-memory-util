"""Exp 1: how many chunks must be retrieved before the oracle chunk (the one that carries the target
preference) is included? Compares BM25 and EMBED_MODEL (bge-m3).

For each test x 3 expression types x 2 queries (Know question, Act scenario), rank the persona's chunks.
Output: results/<RUN_NAME>/exp1/ranks.jsonl (one row per query x retriever), then analyze.py.

With the argument "mpt": the same on MPT, where the unit is a history session and an instance has several
oracle sessions. rank = depth that holds all of them, rank_first = depth of the first one (exp1_mpt/).

With "memorycode": the same on MemoryCode, see memorycode.py (exp1_memorycode/).
"""
import faulthandler, os, re, sys
from collections import defaultdict

import numpy as np

import analyze
import memorycode
import mpt
from common import (EXPR, MAX_PASSES, Fatal, Incomplete, Jsonl, Run, device, entry, load_chunks, load_tests,
                    log, model_path, now, read_jsonl)

EMBED = os.environ["EMBED_MODEL"].split("/")[-1]
STALL_SEC = int(os.environ.get("WORKER_STALL_SEC") or 3600)
MAX_SEQ = 8192  # bge-m3's own limit; no chunk is truncated
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+")


def tok(text):
    """Words for alphabetic scripts; character bigrams for CJK/Hangul (no spaces there)."""
    text = text.lower()
    toks = []
    for run in CJK.findall(text):
        toks += [run[i:i + 2] for i in range(max(len(run) - 1, 1))]
    return toks + re.findall(r"[^\W_]+", CJK.sub(" ", text))


def chunk_text(c):
    return "\n".join(f"{m['role']}: {m['content']}" for m in c["messages"])


def rank_row(s, gold, toks, ids):
    """gold: indices of the oracle chunks. A chunk tied with an oracle counts as retrieved before it, so top-`rank`
    always holds all of them. BM25 gives many zero-score ties when query and chunk languages differ;
    rank_optimistic ignores those ties."""
    top = np.argsort(-s, kind="stable")[:10]
    ranks = sorted(int((s >= s[g]).sum()) for g in gold)
    worst, best = min(gold, key=lambda g: s[g]), max(gold, key=lambda g: s[g])
    return dict(rank=ranks[-1], rank_optimistic=int((s > s[worst]).sum()) + 1,
                budget_tokens=int(toks[s >= s[worst]].sum()), n_chunks=len(s), total_tokens=int(toks.sum()),
                n_oracle=len(gold), oracle_ranks=ranks, rank_first=ranks[0],
                budget_tokens_first=int(toks[s >= s[best]].sum()),
                oracle_chunk=[ids[g] for g in gold], oracle_score=[float(s[g]) for g in gold],
                top10=[[ids[i], round(float(s[i]), 4)] for i in top])


class Encoder:
    """Halves the batch on CUDA OOM and tries again."""

    def __init__(self, model, batch):
        self.model, self.batch = model, batch

    def __call__(self, texts):
        import torch
        while True:
            try:
                return self.model.encode(texts, batch_size=self.batch, normalize_embeddings=True)
            except torch.OutOfMemoryError:
                if self.batch == 1:
                    raise
            self.batch //= 2
            torch.cuda.empty_cache()
            log(f"CUDA OOM: batch size -> {self.batch}")


def row_key(r):
    return r["test_id"], r["expression"], r["query"], r["retriever"]


def run_unit(pid, et, ptests, encode):
    from rank_bm25 import BM25Okapi
    chunks = load_chunks(pid, et)
    ids = [c["chunk_id"] for c in chunks]
    texts = [chunk_text(c) for c in chunks]
    toks = np.array([c["estimated_tokens"] for c in chunks])
    oracle = {p: i for i, c in enumerate(chunks) if c["is_target"] for p in c["contains_preferences"]}
    queries = [(t, k, q) for t in ptests
               for k, q in (("know", t["know_test"]["question"]), ("act", t["act_test"]["scenario"]))]
    bm25 = BM25Okapi([tok(x) for x in texts])
    dense = encode([q for *_, q in queries]) @ encode(texts).T
    rows = []
    for (t, k, q), d in zip(queries, dense):
        for name, s in (("bm25", bm25.get_scores(tok(q))), (EMBED, d)):
            rows.append(dict(test_id=t["test_id"], persona=pid, preference_type=t["preference_type"], expression=et,
                             query=k, retriever=name, **rank_row(s, [oracle[t["preference_id"]]], toks, ids), time=now()))
    return rows


def run_unit_mpt(hid, insts, sessions, encode):
    from rank_bm25 import BM25Okapi
    texts = [mpt.session_text(s) for s in sessions]
    ids = [s["dialogue_id"] for s in sessions]
    toks = np.array([len(t) // 4 for t in texts])  # ponytail: chars/4 estimate, good for relative budgets
    queries = [mpt.query_text(i) for i in insts]
    bm25 = BM25Okapi([tok(x) for x in texts])
    dense = encode(queries) @ encode(texts).T
    rows = []
    for inst, q, d in zip(insts, queries, dense):
        for name, s in (("bm25", bm25.get_scores(tok(q))), (EMBED, d)):
            rows.append(dict(test_id=inst["id"], persona=hid, preference_type="conflict" if inst["conflict"] else "no_conflict",
                             expression=inst["reasoning_type"], query=inst["query_type"], retriever=name,
                             **rank_row(s, inst["oracle"], toks, ids), time=now()))
    return rows


def run_unit_memorycode(d, encode):
    from rank_bm25 import BM25Okapi
    texts, queries = d["sessions"], d["queries"]
    ids = list(range(len(texts)))
    toks = np.array([len(t) // 4 for t in texts])  # ponytail: chars/4 estimate, as for MPT
    bm25 = BM25Okapi([tok(x) for x in texts])
    dense = encode(queries) @ encode(texts).T
    rows = []
    for n, (q, dv) in enumerate(zip(queries, dense)):
        for name, s in (("bm25", bm25.get_scores(tok(q))), (EMBED, dv)):
            rows.append(dict(test_id=f"{d['id']}-{n}", persona=d["id"],
                             preference_type="updated" if d["updated"] else "not_updated", expression=d["history"],
                             query="history", retriever=name, **rank_row(s, d["oracle"], toks, ids), time=now()))
    return rows


def plan(dataset):
    """(run name, {unit: row keys it must produce}, function computing a unit)"""
    keys = lambda items: {(i, e, q, r) for i, e, q in items for r in ("bm25", EMBED)}
    if dataset == "mpt":
        data = mpt.load()
        by_hist = defaultdict(list)
        for i in data["instances"]:
            by_hist[i["history_id"]].append(i)
        units = {(h,): keys((i["id"], i["reasoning_type"], i["query_type"]) for i in by_hist[h]) for h in sorted(by_hist)}
        return "exp1_mpt", units, lambda u, enc: run_unit_mpt(u[0], by_hist[u[0]], data["histories"][u[0]], enc)
    if dataset == "memorycode":
        data = {d["id"]: d for d in memorycode.load()}
        units = {(i,): keys((f"{i}-{n}", d["history"], "history") for n in range(len(d["queries"])))
                 for i, d in data.items()}
        return "exp1_memorycode", units, lambda u, enc: run_unit_memorycode(data[u[0]], enc)
    by_persona = defaultdict(list)
    for t in load_tests():
        by_persona[t["persona_id"]].append(t)
    units = {(p, et): keys((t["test_id"], et, q) for t in by_persona[p] for q in ("know", "act"))
             for p in sorted(by_persona) for et in EXPR}
    return "exp1", units, lambda u, enc: run_unit(u[0], u[1], by_persona[u[0]], enc)


def main(dataset="knowact"):
    name, units, compute = plan(dataset)
    run = Run(name)
    cfg = dict(embed_model=os.environ["EMBED_MODEL"], max_seq=MAX_SEQ, tie="pessimistic")
    if dataset == "mpt":
        cfg.update(dataset="mpt", include_calls=mpt.INCLUDE_CALLS)
    elif dataset == "memorycode":
        cfg.update(dataset="memorycode")
    run.check_config(cfg)
    path = run.dir / "ranks.jsonl"

    def pending():
        done = {row_key(r) for r in read_jsonl(path)}
        return [u for u, need in units.items() if need - done]

    todo = pending()
    log(f"{name}: {len(units) - len(todo)}/{len(units)} units already done")
    if todo:
        from sentence_transformers import SentenceTransformer
        dev = device()
        model = SentenceTransformer(model_path(os.environ["EMBED_MODEL"]), device=dev)
        model.max_seq_length = MAX_SEQ
        log("device:", dev, "gpu:", os.environ.get("GPU_IDS"))
        encode, out = Encoder(model, int(os.environ.get("EMBED_BATCH") or 32)), Jsonl(path)
        for _ in range(MAX_PASSES):
            for n, u in enumerate(todo, 1):
                # A hung GPU call never returns: exit after STALL_SEC without a finished unit, and get restarted.
                faulthandler.dump_traceback_later(STALL_SEC, exit=True)
                try:
                    out.write(*compute(u, encode))
                    log("done", *u)
                except Fatal:
                    raise
                except Exception as e:
                    run.error(list(u), e, stage="rank")
                run.status("rank", len(units) - len(todo) + n, len(units))
            todo = pending()
            if not todo:
                break
    faulthandler.cancel_dump_traceback_later()
    analyze.exp1(run.dir)
    run.status("finished" if not todo else "incomplete", len(units) - len(todo), len(units))
    if todo:
        raise Incomplete(f"{len(todo)} units failed, see {run.dir / 'errors.jsonl'}")


if __name__ == "__main__":
    entry(lambda: main(*sys.argv[1:]))
