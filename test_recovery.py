"""Recovery and metric checks with fake models and a fake API. Run: ./run.sh test"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

T = Path(tempfile.mkdtemp())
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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name, flush=True)
    print("all tests passed")
