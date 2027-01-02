"""Recovery and metric checks with fake models and a fake API. Run: ./run.sh test"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

T = Path(tempfile.mkdtemp())
# ./run.sh test passes the env file into the container; the checks assume the code's defaults
for name in ("PLANNER_MODEL PLANNER_GPUS NOTE_MODEL SEED MAX_NEW_TOKENS MAX_TOKENS SLM_BATCH EMBED_BATCH SFT_MICRO_BATCH "
             "API_WORKERS WORKER_MODEL WORKER_SPLIT WORKER_STALL_SEC WORKER_THREADS MPT_INCLUDE_CALLS GPU_IDS").split():
    os.environ.pop(name, None)
os.environ.update(DATA_DIR=str(T), MODEL_DIR=str(T / "models"), RESULT_DIR=str(T / "results"), RUN_NAME="t", LIMIT="",
                  GPT_MODEL="gpt-x", SLM_MODEL="q/slm-x", EMBED_MODEL="b/emb-x", JUDGE_MODEL="judge-x",
                  JUDGE_REASONING="minimal", OPENAI_API_KEY="dummy", PASS_WAIT="0", MAX_PASSES="3")

import httpx2, numpy as np, openai, torch
import analyze, common, exp1_oracle_retrieval as e1, exp2_oracle_context as e2
from common import Fatal, Incomplete, Jsonl, Run, read_jsonl


def raises(exc, fn):
    try:
        fn()
    except exc as e:
        return e
    raise AssertionError(f"{exc.__name__} not raised")


# tiny dataset: 2 personas x 2 preferences
tests = []
for p in ("P1", "P2"):
    prefs = [f"{p}_a", f"{p}_b"]
    tests += [dict(test_id=f"t_{x}", preference_id=x, persona_id=p, preference_text=x, preference_type="neutral",
                   know_test=dict(question=f"what {x}", ground_truth=x), act_test=dict(scenario=f"plan {x}")) for x in prefs]
    for et in common.EXPR:
        d = T / "dataset" / "chunk_sequences" / p
        d.mkdir(parents=True, exist_ok=True)
        chunks = [dict(chunk_id=f"{p}_{i}", is_target=bool(x), contains_preferences=[x] if x else [], estimated_tokens=10,
                       messages=[dict(role="user", content=f"about {x or 'noise'}"), dict(role="assistant", content="ok")])
                  for i, x in enumerate([None, *prefs, None])]
        common.write_json(d / f"baseline_{et}.json", dict(chunks=chunks))
common.write_json(T / "dataset" / "paired_tests.json", dict(paired_tests=tests))


def test_torn_jsonl():
    p = T / "torn.jsonl"
    p.write_bytes('{"a": 1}\n{"a": "\ud55c'.encode()[:-1])  # cut inside a character
    Jsonl(p).write({"a": 2})
    assert [r["a"] for r in read_jsonl(p)] == [1, 2]


def test_config_guard():
    run = Run("cfg")
    run.check_config(dict(model="a")); run.check_config(dict(model="a"))
    raises(Fatal, lambda: run.check_config(dict(model="b")))


def test_rank_ties():
    r = e1.rank_row(np.array([3.0, 0, 0, 0]), [2], np.array([10, 20, 30, 40]), list("abcd"))
    assert (r["rank"], r["rank_optimistic"], r["budget_tokens"]) == (4, 2, 100)
    r = e1.rank_row(np.array([3.0, 2, 1]), [1], np.array([10, 20, 30]), list("abc"))
    assert (r["rank"], r["rank_optimistic"], r["budget_tokens"]) == (2, 2, 30)


def test_oom_halves_batch():
    sizes, failed = [], []

    def step(part):
        if len(part) > 2 or "big" in part:
            raise torch.OutOfMemoryError("oom")
        sizes.extend(part)
    e2.run_batches([1, 2, 3, 4, 5, "big", 7], 8, step, lambda it, e: failed.append(it))
    assert sizes == [1, 2, 3, 4, 5, 7] and failed == ["big"], (sizes, failed)

    class M:
        def encode(self, texts, batch_size, **k):
            if batch_size > 4:
                raise torch.OutOfMemoryError("oom")
            return batch_size
    assert e1.Encoder(M(), 32)(["x"]) == 4


def test_parse():
    assert e2.parse_score('```json\n{"score": "Pass", "reasoning": "uses {x}"}\n```')[0] == "pass"
    assert e2.parse_score('{"score": "fail", "reasoning": "says "no""}')[0] == "fail"
    raises(ValueError, lambda: e2.parse_score("dunno"))
    assert e2.split_think("<think>\na\n</think>\n\nB") == ("a", "B")
    assert e2.split_think("<think>\na") == ("a", "") and e2.split_think("B") == ("", "B")


def api_error(cls, status, code=None):
    resp = httpx2.Response(status, request=httpx2.Request("POST", "http://x"))
    return cls("boom", response=resp, body={"code": code})


class FakeClient:
    """Raises the queued errors first, then answers."""

    def __init__(self, errors=()):
        self.errors, self.n = list(errors), 0
        self.chat = self.completions = self

    def create(self, model, messages, **k):
        from types import SimpleNamespace as N
        self.n += 1
        if self.errors:
            raise self.errors.pop(0)
        text = '{"score": "pass", "reasoning": "r"}' if model == "judge-x" else "answer"
        return N(choices=[N(message=N(content=text), finish_reason="stop")], usage=None, model=model, service_tier="flex", id="i")


def test_api_errors():
    e2.backoff = lambda i: None
    e2._client = c = FakeClient([api_error(openai.RateLimitError, 429), api_error(openai.InternalServerError, 500)])
    assert e2.call("m", [])[1]["attempts"] == 3 and c.n == 3
    e2._client = c = FakeClient([api_error(openai.RateLimitError, 429, "insufficient_quota")])
    raises(Fatal, lambda: e2.call("m", [])); assert c.n == 1
    e2._client = c = FakeClient([api_error(openai.AuthenticationError, 401)])
    raises(Fatal, lambda: e2.call("m", [])); assert c.n == 1


def test_gpt_resume():
    """8 item failures in the first pass, a crash that tears the log, then a resume without duplicates."""
    e2._client = FakeClient([api_error(openai.BadRequestError, 400)] * 8)
    e2._api.update(ok=1)
    e2.main("gpt")
    d = common.RUN / "exp2_gpt-x"
    gen = d / "gen" / "api.jsonl"
    assert len(list(read_jsonl(gen))) == 4 * 3 * 2 and len(list(read_jsonl(d / "judge.jsonl"))) == 4 * 3 * 2
    assert len(list(read_jsonl(d / "errors.jsonl"))) == 8
    gen.write_bytes(gen.read_bytes()[:-20])
    e2._client = c = FakeClient()
    e2.main("gpt")
    assert c.n == 1, c.n  # only the torn item is generated again; nothing is judged twice
    assert len({e2.key_of(r) for r in read_jsonl(gen)}) == 24
    m = (d / "metrics.csv").read_text().splitlines()
    assert m[0].startswith("condition,preference_type,n,know") and len(m) == 1 + 8
    # an item that never succeeds is reported, not hidden
    e2._client = FakeClient([api_error(openai.BadRequestError, 400)] * 3)
    gen.write_bytes(b"".join(gen.read_bytes().splitlines(True)[1:]))
    raises(Incomplete, lambda: e2.main("gpt"))


def test_worker_death():
    """GPU 1 dies at once, GPU 2 dies halfway, GPU 3 is healthy: all jobs still finish."""
    run, gen_dir = Run("sup"), T / "sup"
    gen_dir.mkdir()
    keys = [(f"t{i}", "zero", "know") for i in range(30)]
    code = ("import json,sys\ng,out,keys=sys.argv[1],sys.argv[2],json.loads(sys.argv[3])\n"
            "if g=='1': sys.exit(1)\n"
            "keys=keys[:len(keys)//2] if g=='2' else keys\n"
            "f=open(out,'a')\nfor k in keys: f.write(json.dumps(dict(test_id=k[0],cond=k[1],task=k[2]))+'\\n')\n"
            "f.close(); sys.exit(1 if g=='2' else 0)")
    used = []

    def spawn(d, slot, gpu, ks):
        used.append(gpu)
        return subprocess.Popen([sys.executable, "-c", code, gpu, str(d / f"gpu{gpu}.jsonl"), json.dumps(ks)])
    pending = lambda: [k for k in keys if k not in e2.load_gen(gen_dir)]
    assert e2.supervise(run, pending, 30, gen_dir, ["1", "2", "3"], spawn, poll=0.1) == 0
    assert used.count("1") == 1 and not pending()
    dead = lambda d, s, g, ks: subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(1)"])
    raises(RuntimeError, lambda: e2.supervise(run, lambda: keys, 30, gen_dir, ["1"], dead, poll=0.1))


def test_metrics():
    v, lo, hi = analyze.ratio(["a", "a", "b", "b"], [1, 0, 1, 1])
    assert v == 0.75 and lo == 0.5 and hi == 1.0
    assert analyze.ratio(["a"], [0], [0]) == (None, None, None)
    run = Run("exp1")
    enc = lambda texts: np.eye(4)[[0 if "noise" in t else 1 + t.count("_b") for t in texts]]
    out = Jsonl(run.dir / "ranks.jsonl")
    for p in ("P1", "P2"):
        for et in common.EXPR:
            out.write(*e1.run_unit(p, et, [t for t in tests if t["persona_id"] == p], enc))
    analyze.exp1(run.dir)
    rows = list(read_jsonl(run.dir / "ranks.jsonl"))
    assert len(rows) == 4 * 3 * 2 * 2 and all(r["rank"] == 1 for r in rows if r["retriever"] == "emb-x")


def test_act():
    """Exp 3: notes come first, each method sees only what it should, and a rerun repeats nothing."""
    run_dir, base = common.RUN / "exp3_act_slm-x", common.RUN / "exp2_slm-x"
    common.write_json(T / "models" / "slm-x" / "config.json", {}) if (T / "models" / "slm-x").mkdir(parents=True) is None else None
    common.write_json(T / "models" / "slm-x" / "generation_config.json", dict(temperature=0.6))
    order, prompts = [], {}

    def fake(run, pending, total, gen_dir, gpus):
        jobs = e2.dataset_jobs()
        for k in pending():
            order.append(k)
            prompts[k] = "\n".join(m["content"] for m in jobs.messages(k))
            text = "" if k == ("t_P1_a", "explicit", "extract_note") else f"{k[2]} of {k[0]} {k[1]}"
            Jsonl(gen_dir / "gpu0.jsonl").write(e2.as_row(k, response=text, finish_reason="stop"))
        return 0
    real, e2.supervise, os.environ["GPU_IDS"] = e2.supervise, fake, "0"
    e2._client = c = FakeClient()
    try:
        e2.main("slm", "act")
        assert len(order) == 4 * 3 * 6 and all(k[2].endswith("_note") for k in order[:24]) and c.n == 4 * 3 * 4
        p = {m: prompts["t_P2_b", "incidental", m] for m in (*e2.ACT_METHODS, "recall_note", "extract_note")}
        assert all("about P2_b" in x for x in p.values())  # the chunk is always there
        assert "plan P2_b" in p["recall_note"] and "plan P2_b" not in p["extract_note"]
        assert "Notes about" not in p["hint"] and p["gold"].count("P2_b") == p["hint"].count("P2_b") + 1
        assert all(f"{m}_note of t_P2_b incidental" in p[m] for m in ("recall", "extract"))
        assert "user:\nNone" in prompts["t_P1_a", "explicit", "extract"]  # an empty note does not break the answer
        # baseline: used only when the settings match
        cfg = common.read_json(run_dir / "config.json")
        base.mkdir()
        common.write_json(base / "config.json", cfg)
        Jsonl(base / "judge.jsonl").write(*[e2.as_row((t["test_id"], x, "act"), score="fail") for t in tests for x in common.EXPR])
        e2.main("slm", "act")
        assert len(order) == 72 and c.n == 48
        rows = [l.split(",") for l in (run_dir / "differences.csv").read_text().splitlines()]
        assert float(next(r for r in rows if r[:4] == ["all", "all", "hint", "exp2"])[rows[0].index("diff")]) == 1
        cfg["settings"]["judge_model"] = "other"
        common.write_json(base / "config.json", cfg)
        analyze.exp3(run_dir)
        assert "exp2" not in (run_dir / "metrics.csv").read_text()
    finally:
        e2.supervise = real
        os.environ["DATASET"] = "knowact"


def test_notes():
    """Exp 4: each note is written by its own model, only the two indirect types run, exp3 gives the baseline."""
    run_dir, base = common.RUN / "exp4_notes_slm-x", common.RUN / "exp3_act_slm-x"
    for name in ("slm-x", "Qwen3-8B"):
        (T / "models" / name).mkdir(parents=True, exist_ok=True)
        common.write_json(T / "models" / name / "config.json", {})
        common.write_json(T / "models" / name / "generation_config.json", dict(temperature=0.6))
    seen, prompts = [], {}

    def fake(run, pending, total, gen_dir, gpus):
        jobs = e2.dataset_jobs()
        for k in pending():
            seen.append((k, os.environ.get("WORKER_MODEL")))
            prompts[k] = "\n".join(m["content"] for m in jobs.messages(k))
            Jsonl(gen_dir / "gpu0.jsonl").write(e2.as_row(k, response=f"{k[2]} of {k[0]} {k[1]}", finish_reason="stop"))
        return 0
    real, e2.supervise, os.environ["GPU_IDS"] = e2.supervise, fake, "0"
    e2._client = c = FakeClient()
    try:
        base.mkdir(exist_ok=True)
        e2.main("slm", "notes")
        cfg = common.read_json(run_dir / "config.json")
        common.write_json(base / "config.json", cfg)
        Jsonl(base / "judge.jsonl").write(*[e2.as_row((t["test_id"], x, m), score="fail")
                                            for t in tests for x in common.EXPR for m in ("hint", "extract", "gold")])
        e2.main("slm", "notes")
        assert len(seen) == 4 * 2 * 5 and c.n == 4 * 2 * 3 and {k[1] for k, _ in seen} == {"inferential", "incidental"}
        assert all(w == (e2.NOTE_MODEL if k[2] == "cue_big_note" else e2.SLM) for k, w in seen if k[2].endswith("_note"))
        assert all(w is None for k, w in seen if not k[2].endswith("_note"))
        p = {m: prompts["t_P2_b", "incidental", m] for m in e2.NOTE_METHODS}
        assert all(f"{m}_note of t_P2_b incidental" in p[m] for m in ("cue", "cue_big"))
        assert e2.APPLY in p["gold_apply"] and e2.APPLY not in p["cue"] and "plan P2_b" not in prompts["t_P2_b", "incidental", "cue_note"]
        rows = [l.split(",") for l in (run_dir / "differences.csv").read_text().splitlines()]
        assert float(next(r for r in rows if r[:4] == ["all", "all", "cue", "extract"])[rows[0].index("diff")]) == 1
    finally:
        e2.supervise = real
        os.environ["DATASET"] = "knowact"


def test_mpt():
    import mpt, prepare_mpt
    ses = lambda i, call: dict(dialogue_id=i, api_call=[call] if call else [], dialogue=[dict(role="User", message=f"hi {i}")])
    hist = dict(example_id="h", sessions=[ses("d1", 'GetR(price="cheap")'), ses("d2", None), ses("d3", 'GetH(star="2")')],
                api_calls_pref=[dict(value_group="low", evidence=[dict(values=[dict(meta=dict(dialogue_ids=["d3"]))])])])
    inst = lambda n, gold, pref, q: dict(sample_id=n, example_id="h", reasoning_type="", pref_type=pref, query_type=q,
                                         conflict=False, schema="easy", query="book it", reference_ground_truth=[gold])
    groups = dict(low=dict(rules=[dict(domain="GetF", slot="cls", value="Economy"), dict(domain="GetR", slot="price", value="cheap")]))
    data = prepare_mpt.process([hist], [inst("transfer", 'GetF(cls="Economy")', "hard", "singleturn"),
                                        inst("recall", 'GetH(star="2")', "easy", "multiturn"),
                                        inst("both", 'GetR(price="cheap")', "medium", "singleturn")], groups)
    assert [i["oracle"] for i in data["instances"]] == [[2], [2], [0, 2]]
    common.write_json(mpt.DIR / "processed.json", data) if mpt.DIR.mkdir(exist_ok=True) is None else None

    r = e1.rank_row(np.array([0.9, 0.5, 0.1]), [0, 2], np.array([10, 20, 30]), list("abc"))
    assert (r["rank_first"], r["rank"], r["budget_tokens_first"], r["budget_tokens"]) == (1, 3, 10, 60)
    name, units, compute = e1.plan("mpt")
    out = Jsonl(Run(name).dir / "ranks.jsonl")
    enc = lambda texts: np.ones((len(texts), 2))
    for u, need in units.items():
        rows = compute(u, enc)
        assert {e1.row_key(x) for x in rows} == need
        out.write(*rows)
    analyze.exp1(common.RUN / name)
    assert "hit@1" in (common.RUN / name / "summary.csv").read_text()

    i = data["instances"][0]
    assert mpt.score(i, mpt.parse('<think>{"function": "x"}</think> {"function": "GetF", "arguments": {"cls": "economy"}}'))["imp_f1"] == 1
    assert mpt.score(i, mpt.parse("no idea"))["parse_fail"]
    assert "Session 3" in mpt.messages(data, i, "oracle")[1]["content"]
    d = common.RUN / "exp2_mpt_slm-x"
    Jsonl(d / "gen" / "gpu0.jsonl").write(*[
        e2.as_row((x["id"], c, "call"), response=json.dumps(x["gold_calls"][0]), finish_reason="stop")
        for x in data["instances"] for c in mpt.CONDS])
    analyze.exp2_mpt(d)
    lines = [l.split(",") for l in (d / "metrics.csv").read_text().splitlines()]
    head = lines[0]
    total = {l[0]: l for l in lines[1:] if l[1:4] == ["all", "all", "all"]}
    assert float(total["oracle"][head.index("o_f1")]) == 1


def test_plan():
    """Exp 5 KnowAct: only the text after the answer line reaches the judge."""
    run_dir = common.RUN / "exp5_plan_slm-x"
    assert common.final_answer("- likes x\n### Answer\nB") == "B" == common.final_answer("x\n**Answer:** B")
    assert common.final_answer("answer this: B") is None
    assert common.wrote_notes("### Notes\n- likes x\n### Answer\nB")
    assert not any(map(common.wrote_notes, ("### Answer\nB", "### Notes\n\n### Answer\nB", "- likes x")))

    def fake(run, pending, total, gen_dir, gpus):
        jobs = e2.dataset_jobs()
        for k in pending():
            assert e2.PLAN in jobs.messages(k)[0]["content"]
            text = "likes SECRET" if k[0] == "t_P1_a" else "likes SECRET\n### Answer\nok"
            Jsonl(gen_dir / "gpu0.jsonl").write(e2.as_row(k, response=text, finish_reason="stop"))
        return 0

    class Spy(FakeClient):
        def create(self, model, messages, **k):
            assert "SECRET" not in messages[0]["content"]
            return super().create(model, messages, **k)
    real, e2.supervise, os.environ["GPU_IDS"] = e2.supervise, fake, "0"
    e2._client = c = Spy()
    try:
        e2.main("slm", "plan")
        assert c.n == 3 * 3  # t_P1_a has no answer line: failed without a judge call
        assert "no_notes" in (run_dir / "no_answer_line.csv").read_text()
    finally:
        e2.supervise = real
        os.environ["DATASET"] = "knowact"


def test_planner():
    """Exp 6: plans, then extraction, then answers; only the notes use PLANNER_MODEL and only plan_big sees the plan."""
    run_dir = common.RUN / "exp6_planner_slm-x"
    (T / "models" / "Qwen3-32B").mkdir(parents=True, exist_ok=True)
    common.write_json(T / "models" / "Qwen3-32B" / "config.json", {})
    common.write_json(T / "models" / "Qwen3-32B" / "generation_config.json", dict(temperature=0.6))
    seen, prompts = [], {}

    def fake(run, pending, total, gen_dir, gpus):
        jobs = e2.dataset_jobs()
        for k in pending():
            seen.append((k, os.environ.get("WORKER_MODEL")))
            split = k[2].endswith("_note")  # only the large model owns a GPU group and runs without batching
            assert gpus == (["0,1,2,3"] if split else list("01234")) and bool(os.environ.get("WORKER_SPLIT")) == split
            prompts[k] = "\n".join(m["content"] for m in jobs.messages(k))
            Jsonl(gen_dir / "gpu0.jsonl").write(e2.as_row(k, response=f"{k[2]} of {k[0]} {k[1]}", finish_reason="stop"))
        return 0
    spawned = []

    class Done:
        returncode = 0
        poll = lambda self: 0
    e2.supervise(None, iter([["k"], []]).__next__, 1, T, ["4,5", "6,7"],
                 spawn=lambda d, slot, gpu, keys: spawned.append((slot, gpu)) or Done(), poll=0)
    assert spawned == [("0,1", "4,5"), ("2,3", "6,7")]
    real, e2.supervise, os.environ["GPU_IDS"] = e2.supervise, fake, "0,1,2,3,4"
    e2._client = c = FakeClient()
    try:
        e2.main("slm", "planner")
        tasks = [k[2] for k, _ in seen]
        assert len(seen) == 4 + 4 * 3 * 4 and c.n == 4 * 3 * 2
        assert tasks[:4] == ["planner_note"] * 4 and tasks[16:28] == ["plan_big_note"] * 12
        assert all(w == (e2.PLANNER_MODEL if k[2].endswith("_note") else None) for k, w in seen)
        plan = prompts["t_P2_b", "all", "planner_note"]
        assert "plan P2_b" in plan and "about P2_b" not in plan  # the planner sees the request only
        a, b = (prompts["t_P2_b", "incidental", f"{m}_note"] for m in ("recall_big", "plan_big"))
        assert "planner_note of t_P2_b all" in b and "planner_note" not in a and "about P2_b" in a and "about P2_b" in b
        for m in ("recall_big", "plan_big"):
            assert f"{m}_note of t_P2_b incidental" in prompts["t_P2_b", "incidental", m]
        assert "planner_note,4" in (run_dir / "notes.csv").read_text()
        e2.main("slm", "planner")
        assert len(seen) == 52 and c.n == 24
    finally:
        e2.supervise = real
        os.environ["DATASET"] = "knowact"


def test_transfer():
    """Exp 5 MPT: runs after test_mpt, whose data and exp2_mpt results it reuses."""
    import mpt
    data = common.read_json(mpt.PROCESSED)
    assert data["instances"][0]["pref_groups"] == ["low"]
    for i in data["instances"][::2]:  # both of these have preference groups
        i["reasoning_type"] = "Transfer"
    common.write_json(mpt.PROCESSED, data)
    base = common.RUN / "exp2_mpt_slm-x"
    run_dir = common.RUN / "exp5_transfer_slm-x"
    order = []

    def fake(run, pending, total, gen_dir, gpus):
        jobs = e2.dataset_jobs()
        for k in pending():
            order.append(k)
            text = "\n".join(m["content"] for m in jobs.messages(k))
            if k[1:] == ("gold", "call"):
                assert "Consistent preference: low" in text
            if k[1:] == ("note", "call"):
                assert "NOTE-" + k[0] in text
            call = json.dumps(jobs.insts[k[0]]["gold_calls"][0])
            resp = "NOTE-" + k[0] if k[2] == "extract_note" else f'x {{"function": "bad"}}\n### Answer\n{call}' if k[1] == "plan" else call
            Jsonl(gen_dir / "gpu0.jsonl").write(e2.as_row(k, response=resp, finish_reason="stop"))
        return 0
    real, e2.supervise, os.environ["GPU_IDS"] = e2.supervise, fake, "0"
    try:
        e2.main("slm", "transfer")
        assert len(order) == 2 * 4 and all(k[2] == "extract_note" for k in order[:2])
        cfg = common.read_json(run_dir / "config.json")
        common.write_json(base / "config.json", cfg)
        analyze.exp5_transfer(run_dir)
        lines = [l.split(",") for l in (run_dir / "metrics.csv").read_text().splitlines()]
        total = {l[0]: float(l[lines[0].index("o_f1")]) for l in lines[1:] if l[1:4] == ["all", "all", "all"]}
        assert total == {"hint": 1, "plan": 1, "note": 1, "gold": 1}, total
        assert "plan,hint" in (run_dir / "differences.csv").read_text()
    finally:
        e2.supervise = real
        os.environ["DATASET"] = "knowact"


def test_memorycode():
    import memorycode
    topics = dict(instructions=[dict(id=0, text=["use a_", "use b_"], regex=[["function", "^a_"], ["function", "^b_"]]),
                                dict(id=1, text=["use C"], regex=[["class", "^C"]])])
    last = dict(text="s2 noise", history_regex=[["function", "^b_"], ["class", "^C"]], history_eval_query=["q0", "q1"])
    d = dict(context=dict(mentee="Me", mentor="Mo", company="Co"), instructions=[[[0, 0]], [[1, 0]], [[0, 1]], [-1]],
             sessions=[dict(text="s0 old"), dict(text="s1"), dict(text="s2"), last])
    (memorycode.DIR / "dataset").mkdir(parents=True)
    common.write_json(memorycode.DIR / "topics.json", topics)
    common.write_json(memorycode.DIR / "dataset" / "dialogue_211.json", d)
    [x] = memorycode.load()
    # the overwritten version in session 0 is not an oracle
    assert (x["oracle"], x["updated"], x["history"]) == ([1, 2], True, "long")
    name, units, compute = e1.plan("memorycode")
    out = Jsonl(Run(name).dir / "ranks.jsonl")
    for u, need in units.items():
        rows = compute(u, lambda texts: np.ones((len(texts), 2)))
        assert {e1.row_key(r) for r in rows} == need and len(rows) == 4
        out.write(*rows)
    analyze.exp1(common.RUN / name)
    assert "hit@1" in (common.RUN / name / "summary.csv").read_text()
    # exp 2: long dialogues are not run, so make this one short
    (memorycode.DIR / "dataset" / "dialogue_211.json").unlink()
    common.write_json(memorycode.DIR / "dataset" / "dialogue_1.json", d)
    os.environ["DATASET"] = "memorycode"
    jobs = e2.dataset_jobs()
    assert [k[:2] for k in jobs.keys] == [(q, c) for q in ("1-0", "1-1") for c in memorycode.CONDS]
    only, session = (jobs.messages(k)[1]["content"] for k in jobs.keys[:2])
    assert "s1" in session and "s2" in session and "s0 old" not in session
    assert "use C, use b_." in only and "use a_" not in only and "s1" not in only  # latest versions, no dialogue
    rules = [["function", "^b_"], ["class", "^C"], ["function argument", "^e_"]]
    s = memorycode.score("```python\ndef b_f(e_x, y):\n    pass\n```", rules)
    assert (s["score"], s["rule_scores"]) == (1.0, [1.0, None, 1.0])  # no class: not counted; first argument only
    assert memorycode.score("def (", rules)["syntax_error"] and memorycode.score("", rules)["score"] == 0
    run_dir = common.RUN / e2.run_name("q/slm-x")
    Jsonl(run_dir / "gen" / "gpu0.jsonl").write(
        e2.as_row(jobs.keys[0], response="def b_f():\n    pass", finish_reason="stop"),
        e2.as_row(jobs.keys[2], response="def a_f():\n    pass", finish_reason="stop"))
    analyze.exp2_memorycode(run_dir)
    head, total = [l.split(",") for l in (run_dir / "metrics.csv").read_text().splitlines()[:2]]
    assert float(total[head.index("score")]) == 0.5
    os.environ["DATASET"] = "knowact"
    last["history_regex"] = []
    raises(Fatal, lambda: memorycode.oracle(d, {i["id"]: i for i in topics["instructions"]}))


def baselines():
    """exp3 and exp6 results for exp7 and exp8: those of test_act and test_planner, with matching settings again."""
    common.write_json(common.RUN / "exp3_act_slm-x" / "config.json",
                      common.read_json(common.RUN / "exp6_planner_slm-x" / "config.json"))


def table(path):
    head, *rows = [l.split(",") for l in path.read_text().splitlines()]
    return [dict(zip(head, r)) for r in rows]


def test_diag():
    """Exp 7: each condition gets exactly its own input, only gold_big uses the large model."""
    baselines()
    run_dir = common.RUN / "exp7_diag_slm-x"
    seen, prompts = [], {}

    def fake(run, pending, total, gen_dir, gpus):
        jobs = e2.dataset_jobs()
        for k in pending():
            seen.append((k, os.environ.get("WORKER_MODEL")))
            prompts[k] = "\n".join(m["content"] for m in jobs.messages(k)) + jobs.prefix(k)
            Jsonl(gen_dir / "gpu0.jsonl").write(e2.as_row(k, response="a", thinking="t", finish_reason="stop"))
        return 0
    real, e2.supervise, os.environ["GPU_IDS"] = e2.supervise, fake, "0"
    e2._client = c = FakeClient()
    try:
        e2.main("slm", "diag")
        assert len(seen) == 4 * 2 + 4 + 4 * 2 + 4 * 3 and c.n == 32
        assert all(w == (e2.NOTE_MODEL if k[2] == "gold_big" else None) for k, w in seen)
        p = {m: prompts["t_P2_b", "incidental", m] for m in ("gold_mixed", "gold_big", "plan_forced")}
        only = prompts["t_P2_b", "all", "gold_only"]
        assert "about P2_b" not in only and "plan P2_b" in only and "user:\nP2_b" in only
        assert all("about P2_b" in x for x in p.values()) and "user:\nP2_b" in p["gold_big"]
        assert p["plan_forced"].endswith(common.PREFILL) and "Notes about" not in p["plan_forced"]
        key = ("t_P2_b", "incidental", "gold_mixed")
        mixed = e2.DiagJobs(tests).mixed(key)
        assert sorted(mixed.splitlines()) == ["- P2_b", "recall_big_note of t_P2_b incidental"]
        assert mixed == e2.DiagJobs(tests).mixed(key) and mixed in p["gold_mixed"]
        rows = table(run_dir / "differences.csv")
        one = next(r for r in rows if (r["condition"], r["preference_type"], r["method"]) == ("explicit", "all", "gold_only"))
        assert one["n"] == "4"  # the one answer without a conversation is compared in every expression type
        assert {r["method"] for r in table(run_dir / "history_use.csv")} == {"hint", "plan_forced"}
        e2.main("slm", "diag")
        assert len(seen) == 32 and c.n == 32
        # the word-match measure: a persona's own conversation counts, another persona's is the placebo
        said = dict(P1="sailing harbour", P2="mountain glacier")
        chunks, analyze.load_chunks = analyze.load_chunks, lambda persona, cond: [
            dict(is_target=True, contains_preferences=[t["preference_id"]], messages=[dict(content=said[persona])])
            for t in tests if t["persona_id"] == persona]
        try:
            d = T / "use"
            Jsonl(d / "gen" / "g.jsonl").write(*[e2.as_row((t["test_id"], "explicit", "x"), thinking=said[t["persona_id"]])
                                                 for t in tests])
            analyze.history_use(d, [(d, "x")])
            assert [(r["uses_history"], r["placebo"]) for r in table(d / "history_use.csv")] == [("1.0", "0.0")]
        finally:
            analyze.load_chunks = chunks
    finally:
        e2.supervise = real
        os.environ["DATASET"] = "knowact"


def test_judge_notes():
    """Exp 7a: nothing is judged unless the judge agrees with the fresh labels."""
    import judge_notes
    baselines()
    labels, real = T / "labels.csv", judge_notes.LABELS
    judge_notes.LABELS = labels

    def write(stated):
        keys = [(t["test_id"], c, "recall_big_note") for t in tests for c in common.EXPR][:10]
        # an exp3 note the judge gets wrong: reported, but it must not count
        labels.write_text("test_id,cond,item,label,note\nt_P1_a,explicit,recall_note,absent,a note\n" + "".join(
            f"{i},{c},{t},{'stated' if n < stated else 'absent'},a note\n" for n, (i, c, t) in enumerate(keys)))
    run_dir = common.RUN / "exp7_notes_slm-x"
    e2._client = c = FakeClient()
    try:
        write(8)  # the fake judge passes everything: agreement 0.8
        assert "agreement 0.800" in str(raises(Fatal, judge_notes.main))
        assert c.n == 11 and (run_dir / "check.csv").exists()
        assert not (run_dir / "config.json").exists() and not (run_dir / "note_judge.jsonl").exists()
        write(9)
        judge_notes.main()
        assert c.n == 11 + 4 * 3 * 3 and len(list(read_jsonl(run_dir / "note_judge.jsonl"))) == 36
        row = table(run_dir / "notes_stated.csv")[0]
        assert row["stated"] == "1.0" and row["n"] == "12"
        judge_notes.main()
        assert c.n == 47
    finally:
        judge_notes.LABELS = real


def test_folds():
    every = [dict(test_id=f"p{i}_{j}", persona_id=f"p{i:02}", preference_text="shared" if j == 0 else f"{i} {j}")
             for i in range(50) for j in range(3)]
    assert sorted(list(e2.folds(every).values()).count(f) for f in range(e2.FOLDS)) == [10] * 5
    evaluated = []
    for f in range(e2.FOLDS):
        train, dev, held = e2.split(every, f)
        who = lambda part: {t["persona_id"] for t in part}
        assert (len(who(train)), len(who(dev)), len(who(held))) == (36, 4, 10)
        assert not who(held) & who(train + dev)
        assert not {t["preference_text"] for t in held} & {t["preference_text"] for t in train + dev}
        evaluated += [t["test_id"] for t in held]
    assert sorted(evaluated) == sorted(t["test_id"] for t in every)


def test_sft():
    """Exp 8: one adapter per method and fold, each note from the adapter that never saw its persona; a rerun trains
    and repeats nothing."""
    import train_sft
    os.environ["DATASET"] = "sft"
    baselines()
    run_dir = common.RUN / "exp8_sft_slm-x"
    trained, seen, prompts, roles = [], [], {}, {}

    def fake(run, pending, total, gen_dir, gpus, spawn=None, stage="gen"):
        jobs = e2.dataset_jobs()
        for k in pending():
            if stage == "train":
                trained.append(k)
                e2.adapter_dir(*k).mkdir()
                continue
            seen.append((k, os.environ.get("WORKER_MODEL")))
            prompts[k] = "\n".join(m["content"] for m in jobs.messages(k))
            roles[k] = [m["role"] for m in jobs.messages(k)]
            Jsonl(gen_dir / "gpu0.jsonl").write(e2.as_row(k, response=f"{k[2]} of {k[0]} {k[1]}", finish_reason="stop"))
        return 0
    real, e2.supervise, os.environ["GPU_IDS"] = e2.supervise, fake, "0"
    e2._client = c = FakeClient()
    try:
        train_sft.main()
        of = e2.folds(tests)
        assert sorted(trained) == sorted((m, f) for m in train_sft.SFT for f in of.values())
        assert len(seen) == 4 * 3 * 3 * 2 and c.n == 4 * 3 * 3 * 2  # Act judge and note judge
        for (i, cond, task), w in seen:
            if not task.endswith("_note"):
                assert w is None
            elif task == "recall_fs_note":
                assert w == e2.SLM
            else:
                fold = of[next(t["persona_id"] for t in tests if t["test_id"] == i)]
                assert w == f"{e2.SLM}@{e2.adapter_dir(task.removesuffix('_note'), fold)}"
        shot = ("t_P2_b", "incidental", "recall_fs_note")
        assert roles[shot] == ["user", "assistant"] * 3 + ["user"]
        assert "about P1_" in prompts[shot] and "about P2_a" not in prompts[shot] and "about P2_b" in prompts[shot]
        jobs = e2.SftJobs(tests)
        assert not jobs.thinking(("t_P1_a", "explicit", "sft_gold_note")) and jobs.thinking(shot)
        assert "sft_gold_note of t_P2_b incidental" in prompts["t_P2_b", "incidental", "sft_gold"]
        assert {r["method"] for r in table(run_dir / "notes_stated.csv")} == set(e2.SFT_METHODS)
        assert {"sft_gold", "sft_teacher", "gold", "recall_big"} <= {r["method"] for r in table(run_dir / "metrics.csv")}
        train_sft.main()
        assert len(trained) == 4 and len(seen) == 72 and c.n == 72
        # a worker that is restarted leaves finished adapters alone
        done, one = [], train_sft.train_one
        train_sft.train_one = lambda method, fold, out, *a: done.append((method, fold))
        try:
            common.write_json(T / "keys.json", [["sft_gold", 0], ["sft_gold", 7]])
            train_sft.worker(T / "keys.json", T / "progress.jsonl")
            assert done == [("sft_gold", 7)]
        finally:
            train_sft.train_one = one
    finally:
        e2.supervise = real
        os.environ["DATASET"] = "knowact"


def test_train_tiny():
    """The real LoRA training and adapter loading on a tiny random model, so that a peft / torch mismatch shows up here
    and not after hours. The loss must not depend on how the batch is cut into micro-batches."""
    import train_sft
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    words = ["<pad>", "<unk>", "</s>", "user", "assistant", "about", "plan", "ok", "a", "b"]
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tk = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="</s>", pad_token="<pad>", unk_token="<unk>")
    tk.chat_template = ("{% for m in messages %}{{ m['role'] + ' ' + m['content'] + ' </s> ' }}{% endfor %}"
                        "{% if add_generation_prompt %}assistant {% endif %}")
    torch.manual_seed(0)
    m = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(words), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                     num_attention_heads=2, num_key_value_heads=2, head_dim=8,
                                     max_position_embeddings=4096, pad_token_id=0, eos_token_id=2, bos_token_id=2))
    tk.save_pretrained(T / "models" / "tiny")
    m.save_pretrained(T / "models" / "tiny")
    ids, labels = train_sft.encode(tk, ([dict(role="user", content="a")], True, "b"))
    assert [x for x in labels if x != -100] == [words.index("b"), words.index("</s>")] and len(ids) == len(labels)

    slm, limit, tokens = e2.SLM, os.environ.get("LIMIT"), e2.MAX_NEW_TOKENS
    e2.SLM, e2.MAX_NEW_TOKENS = "q/tiny", 4
    os.environ.update(DATASET="sft", ALLOW_CPU="1")
    try:
        jobs = e2.SftJobs(tests)
        teacher = {(t["test_id"], x, "recall_big_note"): dict(thinking="a", response="b") for t in tests for x in common.EXPR}
        passed = {(t["test_id"], "explicit") for t in tests}
        assert len(train_sft.examples("sft_teacher", tests, jobs, teacher, passed)) == 4
        assert len(train_sft.examples("sft_gold", tests, jobs, teacher, passed)) == 12
        progress = Jsonl(T / "tiny.jsonl")
        e2.adapter_dir("sft_gold", 0).parent.mkdir(parents=True)
        losses = []
        for micro, fold, method in (("1", 0, "sft_gold"), ("8", 0, "sft_teacher"), ("8", 0, "sft_gold")):
            os.environ["SFT_MICRO_BATCH"] = micro
            out = e2.adapter_dir(method, fold).with_name(f"{method}_{micro}")
            train_sft.train_one(method, fold, out, jobs, teacher, {(t["test_id"], "explicit") for t in tests}, progress)
            assert (out / "adapter_model.safetensors").exists()
            losses.append([e["loss"] for e in common.read_json(out / "train.json")["epochs"]])
        assert np.allclose(losses[0], losses[2], atol=1e-4) and losses[0][-1] < losses[0][0], losses
        assert any(r.get("sec_per_step") is not None for r in read_jsonl(T / "tiny.jsonl"))
        os.environ["WORKER_MODEL"] = f"q/tiny@{e2.adapter_dir('sft_gold', 0).with_name('sft_gold_8')}"
        common.write_json(T / "keys.json", [["t_P2_a", "explicit", "sft_gold_note"]])
        e2.slm_worker(T / "keys.json", T / "adapted.jsonl")
        assert [r["task"] for r in read_jsonl(T / "adapted.jsonl")] == ["sft_gold_note"]
    finally:
        e2.SLM, e2.MAX_NEW_TOKENS = slm, tokens
        os.environ.pop("WORKER_MODEL", None)
        os.environ.pop("SFT_MICRO_BATCH", None)
        os.environ.update(DATASET="knowact", ALLOW_CPU="")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name, flush=True)
    print("all tests passed")
