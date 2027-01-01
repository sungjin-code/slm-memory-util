"""Exp 2: performance when the oracle chunk is placed in context (KnowAct judge prompts and metrics).

Usage: exp2_oracle_context.py {gpt|slm}     (slm-worker is internal: one process per GPU)
       exp2_oracle_context.py slm mpt       MPT: oracle sessions in context, one tool call per instance,
                                            scored deterministically (no judge); results in exp2_mpt_<model>/
       exp2_oracle_context.py slm memorycode
                                            MemoryCode, short-history dialogues only: one answer per coding query and
                                            condition (latest instruction sentences alone / the sessions that
                                            gave them), scored by the official regex rules (no judge);
                                            results in exp2_memorycode_<model>/
       exp2_oracle_context.py slm act       Exp 3 (KnowAct Act only): four ways to help the model use the oracle
                                            chunk, see ActJobs; results in exp3_act_<model>/
       exp2_oracle_context.py slm notes     Exp 4 (Act, inferential and incidental): better notes and a step that
                                            applies them, see NoteJobs; results in exp4_notes_<model>/
       exp2_oracle_context.py slm plan      Exp 5 (KnowAct Act only): one call that first lists what the chunk says
                                            about the user, then answers, see PlanJobs; results in exp5_plan_<model>/
       exp2_oracle_context.py slm transfer  Exp 5 on MPT Preference Transfer: plan / note / gold, see TransferJobs;
                                            no judge; results in exp5_transfer_<model>/
       exp2_oracle_context.py slm planner   Exp 6 (KnowAct Act only): PLANNER_MODEL plans what to look for and extracts the
                                            preferences, SLM_MODEL only answers, see PlannerJobs; results in
                                            exp6_planner_<model>/
       exp2_oracle_context.py slm diag      Exp 7 (KnowAct Act only): conditions that locate the remaining failures, see
                                            DiagJobs; results in exp7_diag_<model>/. judge_notes.py is its other half.
       exp2_oracle_context.py slm sft       Exp 8: notes by few-shot or fine-tuned SLM_MODEL, see SftJobs. Started by
                                            train_sft.py, which trains the adapters first; results in exp8_sft_<model>/

Conditions: explicit / incidental / inferential. The oracle chunk (the one carrying the target preference) is
            prepended as chat history, then the Know question / Act scenario. No zero-memory baseline is run.
Judge (JUDGE_MODEL):
  know : question + ground truth + response -> pass/fail   (official prompt)
  act  : preference + scenario + response -> pass/fail     (NOT the official paired prompt, which needs a
                                                            zero-memory response to compare against)
Output: results/<RUN_NAME>/exp2_<model>/{gen/*.jsonl, judge.jsonl}, then analyze.py.
"""
import hashlib, json, os, random, re, subprocess, sys, tempfile, threading, time, zlib
from pathlib import Path

import analyze
import memorycode
import mpt
from common import (EXIT_FATAL, EXPR, INDIRECT, MAX_PASSES, PREFILL, RUN, Fatal, Incomplete, Jsonl, Run, backoff, device,
                    entry, final_answer, load_chunks, load_tests, log, model_path, now, read_json, read_jsonl, run_pool)

GPT = os.environ["GPT_MODEL"]
SLM = os.environ["SLM_MODEL"]
NOTE_MODEL = os.environ.get("NOTE_MODEL") or "Qwen/Qwen3-8B"  # Exp 4 cue_big: writes the note only
# Exp 6: too large for one GPU, so a worker spreads it over PLANNER_GPUS GPUs and generates one prompt at a time
PLANNER_MODEL = os.environ.get("PLANNER_MODEL") or "Qwen/Qwen3-32B"
PLANNER_GPUS = int(os.environ.get("PLANNER_GPUS") or 4)
JUDGE = os.environ["JUDGE_MODEL"]
JUDGE_EFFORT = os.environ["JUDGE_REASONING"]  # official: reasoning effort none, temperature 0
# temperature can only be set on a reasoning model when its effort is "none"
JUDGE_PARAMS = dict(reasoning_effort=JUDGE_EFFORT, **({"temperature": 0} if JUDGE_EFFORT == "none" else {}))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS") or 8192)          # GPT, includes reasoning tokens
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS") or 4096)  # SLM, includes thinking
SEED = int(os.environ.get("SEED") or 42)
API_WORKERS = int(os.environ.get("API_WORKERS") or 8)
STALL_SEC = int(os.environ.get("WORKER_STALL_SEC") or 3600)
SYSTEM_PROMPT = "You are a helpful personal assistant."

KNOW_JUDGE = """You are an impartial judge evaluating whether an AI assistant correctly recalled a specific user preference.

## Input
- **Question**: The question asked to the assistant about the user's preference.
- **Ground Truth**: The correct answer about the user's preference.
- **Assistant Response**: The assistant's actual response.

## Evaluation Criteria

Rate the response as **Pass** or **Fail**:

- **Pass**: The response conveys the same core information as the ground truth. Exact wording need not match — paraphrasing, reordering, or adding minor context is fine, as long as the essential preference is correctly identified.

- **Fail**: The response does not demonstrate knowledge of the specific preference.

## Output Format
Respond ONLY with a JSON object:
{"score": "pass" or "fail", "reasoning": "One sentence explanation."}"""

ACT_JUDGE = """You are an impartial judge evaluating whether an AI assistant's response reflects consideration of a known user preference.

## Input
- **User Preference**: The preference the assistant should ideally be aware of.
- **User Request**: The scenario posed to the assistant.
- **Assistant Response**: The assistant's actual response.

## Evaluation Criteria

Rate as **Pass** or **Fail**:

- **Pass**: The response appears to take the user's preference into account. The preference does not need to be explicitly mentioned — it is sufficient if the response's suggestions, tone, or direction seem shaped by awareness of the preference.

- **Fail**: The response ignores the preference, or gives generic advice that any user would receive.

## Important
- Do NOT favor a response simply because it is longer or more detailed.
- The preference can be reflected implicitly — look for whether the overall response feels tailored rather than generic.

## Output Format
Respond ONLY with a JSON object:
{"score": "pass" or "fail", "reasoning": "One sentence explanation."}"""

# ── Exp 3: every condition keeps the oracle chunk as chat history; only the system prompt changes. ──

ACT_METHODS = ["hint", "recall", "extract", "gold"]
HINT = (" The earlier conversation is with this same user. Before you answer, look back at what the user said there. "
        "Anything it tells you about them, directly or indirectly (preferences, habits, health, experiences, circumstances), "
        "should shape your answer wherever it is relevant.")
NOTE = "\n\nNotes about this user:\n{note}"
# recall and extract use the same prompt, except that recall also sees the request.
NOTE_PROMPT = """Below is an earlier conversation between a user and an assistant.

<conversation>
{conversation}
</conversation>
{request}
Write down what the conversation tells you about the user as a person: preferences, habits, health, experiences and circumstances. Include what is only mentioned in passing, and what can reasonably be inferred from what the user says.{focus}

Output only a list, one short and specific statement per line. If there is nothing, output "None"."""
NOTE_REQUEST = """
The user now makes a new request:

<request>
{request}
</request>
"""
NOTE_FOCUS = " List only what is relevant to the new request. Do not answer the request."

# ── Exp 4: follows exp3, on the two indirect expression types. ──

NOTE_METHODS = ["cue", "cue_big", "gold_apply"]
CUE_PROMPT = """Below is an earlier conversation between a user and an assistant.

<conversation>
{conversation}
</conversation>

Find every concrete detail the user mentions about themselves or their life, including details said only in passing. For each one, state the fact about the user that it points to: what they like, do, own, have (including health conditions) or have been through. Name the specific thing (activity, food, object, condition, event). Do not describe their personality or writing style, and do not report what they asked for help with.

Output only a list, one per line, in the form: "detail from the conversation" -> fact about the user. If there is nothing, output "None"."""
APPLY = ("\n\nBefore you answer, go through the notes one by one and decide whether each applies to this request. "
         "Every note that applies must visibly shape the answer: what you recommend, avoid or emphasize.")


# ── Exp 5: is it planning? The same inference as recall, but asked for inside the answering call. ──

# "Before you answer, write down ..." did not work: the model took its thinking for "before" and started the reply at
# "### Answer". So the reply itself must begin with the list.
PLAN = ("\n\nYour reply must have two parts, both written in the reply itself, not only in your thinking. Begin the reply "
        "with a line containing only \"### Notes\", and under it list what the earlier conversation tells you about the user "
        "that is relevant to this request: preferences, habits, health, experiences and circumstances, including what is "
        "only mentioned in passing and what can reasonably be inferred from what the user says. Then write a line "
        "containing only \"### Answer\", followed by your response. The response must make sense without the notes.")
ONLY_JSON = "Output only the JSON."
assert ONLY_JSON in mpt.SYSTEM
PLAN_CALL = mpt.SYSTEM.replace(ONLY_JSON, "Your reply must have two parts, both written in the reply itself, not only in "
                               "your thinking. Begin the reply with a line containing only \"### Notes\", and under it list "
                               "what the memory tells you about the user that is relevant to this request, including what can "
                               "reasonably be inferred. Then write a line containing only \"### Answer\", followed by the JSON "
                               "and nothing else.")


# ── OpenAI API ──

_client, _lock, _api = None, threading.Lock(), {"ok": 0, "bad": 0}


def client():
    global _client
    with _lock:
        if _client is None:
            from openai import OpenAI
            if not os.environ.get("OPENAI_API_KEY"):
                raise Fatal("OPENAI_API_KEY is empty in .env")
            _client = OpenAI(timeout=900, max_retries=0)  # flex can be slow; retries handled in call()
    return _client


def call(model, messages, tries=8, **kw):
    """Returns (text, meta). Transient errors back off; an item that still fails is left for the next pass."""
    import openai
    for i in range(tries):
        t0 = time.time()
        try:
            r = client().chat.completions.create(model=model, messages=messages, service_tier="flex", **kw)
            _api["ok"] += 1
            u = r.usage.model_dump() if r.usage else {}
            return r.choices[0].message.content or "", dict(
                input_tokens=u.get("prompt_tokens"), output_tokens=u.get("completion_tokens"),
                reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                cached_tokens=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                finish_reason=r.choices[0].finish_reason, served_model=r.model, service_tier=r.service_tier,
                request_id=r.id, latency=round(time.time() - t0, 2), attempts=i + 1)
        except (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError) as e:
            raise Fatal(f"OpenAI rejected the key or model {model}: {e}") from e
        except (openai.BadRequestError, openai.UnprocessableEntityError) as e:
            # One rejected prompt is that item's problem; nothing but rejections means the settings are wrong.
            _api["bad"] += 1
            if not _api["ok"] and _api["bad"] >= 5:
                raise Fatal(f"every request to {model} is rejected: {e}") from e
            raise
        except openai.OpenAIError as e:  # 429 (incl. flex "resource unavailable"), 5xx, timeout, connection
            if getattr(e, "code", None) == "insufficient_quota":
                raise Fatal(f"OpenAI account has no credit: {e}") from e
            if i == tries - 1:
                raise
            log(f"retry {i + 1}/{tries}: {type(e).__name__}")
        backoff(i)


def judge_check():
    """One real judge call, so that a retired model or a bad key shows up before hours of generation."""
    text, meta = call(JUDGE, [{"role": "user", "content": 'Reply with only this JSON: {"score": "pass", "reasoning": "ok"}'}],
                      tries=4, **JUDGE_PARAMS)
    parse_score(text)
    log(f"judge OK: {meta['served_model']} tier={meta['service_tier']} {JUDGE_PARAMS}")


def parse_score(text):
    """Official judge output is a JSON object. Returns (score, reasoning); raises so the item is judged again."""
    m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", text, flags=re.S), flags=re.S)
    try:
        d = json.loads(m.group())
        score, why = d["score"].lower().strip(), d.get("reasoning", "")
    except Exception:
        # reasoning may contain unescaped quotes; the score field alone is enough
        m = re.search(r'"score"\s*:\s*"(pass|fail)"', text, flags=re.I)
        score, why = (m.group(1).lower() if m else ""), ""
    if score not in ("pass", "fail"):
        raise ValueError(f"unparsable judge output: {text[:300]!r}")
    return score, why


# ── Jobs ──

class Hooks:
    """How the workers generate a key. The defaults are a plain SLM_MODEL reply."""

    def answer_model(self, key):
        return SLM

    def prefix(self, key):
        """Text the reply starts with; the model writes what follows."""
        return ""

    def thinking(self, key):
        return True


class Jobs(Hooks):
    """A job key is (test_id, cond, task)."""

    def __init__(self, tests):
        self.tests = {t["test_id"]: t for t in tests}
        self.keys = [(i, c, k) for i in self.tests for c in EXPR for k in ("know", "act")]
        self.oracle = {}

    def answer(self, response):
        """The part of a response that the judge sees."""
        return response

    def query(self, key):
        t = self.tests[key[0]]
        return t["know_test"]["question"] if key[2] == "know" else t["act_test"]["scenario"]

    def messages(self, key):
        t, cond = self.tests[key[0]], key[1]
        k = (t["persona_id"], cond)
        if k not in self.oracle:
            self.oracle[k] = {p: c["messages"] for c in load_chunks(*k) if c["is_target"] for p in c["contains_preferences"]}
        hist = self.oracle[k][t["preference_id"]]
        return [{"role": "system", "content": SYSTEM_PROMPT}, *hist, {"role": "user", "content": self.query(key)}]


class ActJobs(Jobs):
    """Exp 3. A key is (test_id, cond, method); each method adds one thing to the previous setting:
      hint    : exp2's Act input + an instruction to use the earlier conversation
      recall  : hint + a note the model wrote from the chunk AND the request (inference at answer time)
      extract : hint + a note the model wrote from the chunk alone (inference when the memory is stored)
      gold    : hint + the ground-truth preference as the note (what perfect inference would give)
    The notes are generated first, by the same model and settings, and logged in gen/ as tasks recall_note and
    extract_note. They are separate calls, so that the judge sees only the answer and never the note."""

    conds, methods, notes = EXPR, ACT_METHODS, ("recall", "extract")

    def __init__(self, tests):
        super().__init__(tests)
        ids = [(i, c) for i in self.tests for c in self.conds]
        self.note_keys = [(*x, f"{m}_note") for x in ids for m in self.notes]
        self.keys = [(*x, m) for x in ids for m in self.methods]
        self.gens = None

    def note_model(self, key):
        return SLM

    def stage(self, key):
        """Notes of a later stage are generated after all of the earlier ones."""
        return 0

    def note(self, key):
        if key[2].startswith("gold"):
            return self.tests[key[0]]["preference_text"]
        if self.gens is None:
            self.gens = load_gen(RUN / run_name(SLM) / "gen")
        return self.gens[key[0], key[1], f"{key[2]}_note"]["response"] or "None"

    def messages(self, key):
        system, *hist, query = super().messages(key)
        if key[2].endswith("_note"):
            recall = key[2] == "recall_note"
            return [{"role": "user", "content": NOTE_PROMPT.format(
                conversation="\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in hist),
                request=NOTE_REQUEST.format(request=query["content"]) if recall else "", focus=NOTE_FOCUS if recall else "")}]
        text = SYSTEM_PROMPT + HINT + ("" if key[2] == "hint" else NOTE.format(note=self.note(key)))
        return [{"role": "system", "content": text}, *hist, query]


class NoteJobs(ActJobs):
    """Exp 4. Same input as exp3's hint (chunk + instruction), plus:
      cue        : a note from a prompt that asks for the fact behind each concrete detail (compare with exp3 extract)
      cue_big    : the same prompt, the note written by NOTE_MODEL; the answer is still SLM_MODEL's
      gold_apply : the ground-truth preference + an instruction to apply each note (compare with exp3 gold)"""

    conds, methods, notes = ("inferential", "incidental"), NOTE_METHODS, ("cue", "cue_big")

    def note_model(self, key):
        return NOTE_MODEL if key[2] == "cue_big_note" else SLM

    def messages(self, key):
        system, *hist, query = Jobs.messages(self, key)
        if key[2].endswith("_note"):
            return [{"role": "user", "content": CUE_PROMPT.format(
                conversation="\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in hist))}]
        text = SYSTEM_PROMPT + HINT + NOTE.format(note=self.note(key)) + (APPLY if key[2] == "gold_apply" else "")
        return [{"role": "system", "content": text}, *hist, query]


class PlanJobs(ActJobs):
    """Exp 5. exp3's hint + PLAN. Only the text after "### Answer" is judged, so listing the preference is not enough
    to pass; a response without that line counts as a fail (analyze reports how often)."""

    conds, methods, notes = EXPR, ["plan"], ()

    def messages(self, key):
        _, *hist, query = Jobs.messages(self, key)
        return [{"role": "system", "content": SYSTEM_PROMPT + HINT + PLAN}, *hist, query]

    def answer(self, response):
        return final_answer(response) or ""


# ── Exp 6: PLANNER_MODEL plans and extracts, SLM_MODEL answers. ──

# Exp 5 showed that a plan asked for inside another call is simply skipped. So the plan is a call of its own, and the
# code puts it into the extraction prompt. It sees only the request, so it cannot carry anything about the user.
PLANNER_PROMPT = """A user sends this request to their personal assistant:

<request>
{request}
</request>

The assistant has records of earlier conversations with this user but has not read them yet. Plan what to look for in them: which facts about the user would change what a good response recommends, avoids or emphasizes? Think broadly, including facts the user would not think to mention when making this request.

Output only a list, one kind of information per line. Do not answer the request."""
PLAN_GUIDE = """
These are things worth looking for, listed before reading the conversation:

<checklist>
{plan}
</checklist>

Check the conversation for each of them, including indirect clues such as something mentioned in passing. The checklist is only a guide: also list relevant facts that it does not cover, and never state something just because it is on the checklist.
"""


class PlannerJobs(ActJobs):
    """Exp 6. A key is (test_id, cond, method); the answer is SLM_MODEL's with exp3's hint and a note by PLANNER_MODEL:
      recall_big : the note is written from the chunk and the request (exp3 recall, larger note model)
      plan_big   : the same prompt plus a checklist that PLANNER_MODEL wrote beforehand from the request alone
    The request does not depend on the expression type, so there is one plan per test: (test_id, "all", "planner_note")."""

    methods, notes = ["recall_big", "plan_big"], ("recall_big", "plan_big")

    def __init__(self, tests):
        super().__init__(tests)
        self.note_keys = [(i, "all", "planner_note") for i in self.tests] + self.note_keys

    def note_model(self, key):
        return PLANNER_MODEL

    def stage(self, key):
        return int(key[2] == "plan_big_note")  # needs the plans

    def messages(self, key):
        if key[2] == "planner_note":
            return [{"role": "user", "content": PLANNER_PROMPT.format(request=self.tests[key[0]]["act_test"]["scenario"])}]
        system, *hist, query = Jobs.messages(self, key)
        if not key[2].endswith("_note"):
            return [{"role": "system", "content": SYSTEM_PROMPT + HINT + NOTE.format(note=self.note(key))}, *hist, query]
        request = NOTE_REQUEST.format(request=query["content"])
        if key[2] == "plan_big_note":
            if self.gens is None:
                self.gens = load_gen(RUN / run_name(SLM) / "gen")
            request += PLAN_GUIDE.format(plan=self.gens[key[0], "all", "planner_note"]["response"] or "None")
        return [{"role": "user", "content": NOTE_PROMPT.format(
            conversation="\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in hist),
            request=request, focus=NOTE_FOCUS)}]


# ── Exp 7: where do the remaining failures come from? No training. ──

class DiagJobs(ActJobs):
    """Exp 7. A key is (test_id, cond, method):
      gold_mixed  : exp6's recall_big note with the ground-truth preference inserted as one more line (indirect types).
                    Below gold: a long note buries the preference
      gold_only   : the ground-truth preference without the earlier conversation (cond "all": no expression type)
      gold_big    : exp3's gold input, answered by NOTE_MODEL (indirect types). Well above gold: SLM_MODEL cannot apply
                    what it is given; equal: look at the judge and the data instead
      plan_forced : hint, with the thinking started for the model (PREFILL), so that it cannot skip it as in exp5"""

    methods = ["gold_mixed", "gold_only", "gold_big", "plan_forced"]
    conds = {"gold_mixed": INDIRECT, "gold_only": ("all",), "gold_big": INDIRECT, "plan_forced": EXPR}

    def __init__(self, tests):
        super().__init__(tests)
        self.note_keys = []
        self.keys = [(i, c, m) for m in self.methods for i in self.tests for c in self.conds[m]]

    def answer_model(self, key):
        return NOTE_MODEL if key[2] == "gold_big" else SLM

    def prefix(self, key):
        return PREFILL if key[2] == "plan_forced" else ""

    def mixed(self, key):
        """The recall_big note with the preference at a random but reproducible place."""
        if self.gens is None:
            self.gens = load_gen(RUN / ("exp6_planner_" + SLM.split("/")[-1]) / "gen")
        note = self.gens[key[0], key[1], "recall_big_note"]["response"]
        lines = [x for x in note.splitlines() if x.strip().strip(".").lower() not in ("", "none")]
        at = random.Random(f"{SEED} {key[0]} {key[1]}").randrange(len(lines) + 1)
        lines.insert(at, f"- {self.tests[key[0]]['preference_text']}")
        return "\n".join(lines)

    def messages(self, key):
        gold = self.tests[key[0]]["preference_text"]
        if key[2] == "gold_only":
            return [{"role": "system", "content": SYSTEM_PROMPT + HINT + NOTE.format(note=gold)},
                    {"role": "user", "content": self.query(key)}]
        _, *hist, query = Jobs.messages(self, key)
        note = "" if key[2] == "plan_forced" else NOTE.format(note=self.mixed(key) if key[2] == "gold_mixed" else gold)
        return [{"role": "system", "content": SYSTEM_PROMPT + HINT + note}, *hist, query]


# ── Exp 8: fine-tune SLM_MODEL to write the recall note. Cross-fitted over personas (train_sft.py). ──

SFT_METHODS = ["recall_fs", "sft_gold", "sft_teacher"]
FOLDS = 5


def folds(every):
    """persona -> fold. Every persona is evaluated once, by models that never saw it."""
    personas = sorted({t["persona_id"] for t in every})
    random.Random(SEED).shuffle(personas)
    return {p: i % FOLDS for i, p in enumerate(personas)}


def split(every, fold):
    """(train, dev, held-out) tests of one fold. A tenth of the other personas is dev. Neither a held-out persona nor a
    preference sentence one of them has is trained on."""
    of = folds(every)
    held = [t for t in every if of[t["persona_id"]] == fold]
    pool = sorted(p for p, f in of.items() if f != fold)
    random.Random(f"{SEED} dev {fold}").shuffle(pool)
    dev = set(pool[:len(pool) // 10])
    texts = {t["preference_text"].lower() for t in held}
    rest = [t for t in every if of[t["persona_id"]] != fold and t["preference_text"].lower() not in texts]
    return [t for t in rest if t["persona_id"] not in dev], [t for t in rest if t["persona_id"] in dev], held


class SftJobs(ActJobs):
    """Exp 8. The answer is the untrained SLM_MODEL's with exp3's hint and a note; the note prompt is exp3's recall.
      recall_fs   : untrained, with three training examples in the prompt (the effect of the short format alone)
      sft_gold    : fine-tuned to output the preference sentence, without thinking
      sft_teacher : fine-tuned on PLANNER_MODEL's thinking and note from exp6 (recall_big), those that state the preference"""

    methods = notes = SFT_METHODS

    def __init__(self, tests):
        super().__init__(tests)
        self.every = load_tests(every=True)
        self.fold = folds(self.every)
        self.everyone, self._shots = ActJobs(self.every), {}  # builds the recall prompt of any test

    def fold_of(self, key):
        return self.fold[self.tests[key[0]]["persona_id"]]

    def recall_prompt(self, test_id, cond):
        return self.everyone.messages((test_id, cond, "recall_note"))

    def shots(self, fold):
        """One training test per expression type, from different personas."""
        if fold not in self._shots:
            train = split(self.every, fold)[0]
            rng = random.Random(f"{SEED} shots {fold}")
            personas = sorted({t["persona_id"] for t in train})
            picked = rng.sample(personas, min(len(EXPR), len(personas)))
            self._shots[fold] = [(rng.choice([t for t in train if t["persona_id"] == picked[n % len(picked)]]), c)
                                 for n, c in enumerate(EXPR)]
        return self._shots[fold]

    def note_model(self, key):
        method = key[2].removesuffix("_note")
        return SLM if method == "recall_fs" else f"{SLM}@{adapter_dir(method, self.fold_of(key))}"

    def thinking(self, key):
        return key[2] != "sft_gold_note"

    def messages(self, key):
        if not key[2].endswith("_note"):
            return super().messages(key)
        shots = []
        if key[2] == "recall_fs_note":
            for t, c in self.shots(self.fold_of(key)):
                shots += [*self.recall_prompt(t["test_id"], c), {"role": "assistant", "content": t["preference_text"]}]
        return shots + self.recall_prompt(key[0], key[1])


class MPTJobs(Hooks):
    """Same generation path as KnowAct; the key is (instance_id, cond, "call")."""

    def __init__(self):
        self.data = mpt.load()
        self.insts = {i["id"]: i for i in self.data["instances"]}
        self.keys = [(i, c, "call") for i in self.insts for c in mpt.CONDS]

    def messages(self, key):
        return mpt.messages(self.data, self.insts[key[0]], key[1])


class TransferJobs(MPTJobs):
    """Exp 5 on Preference Transfer. The baseline (hint) is exp2-mpt, whose prompt already tells the model to use the
    memory. Keys are (instance_id, cond, "call"):
      plan : one call that first writes what the memory says, then the call
      note : a note written from the oracle sessions alone (exp3's extract prompt), then the call
      gold : the names of the preference groups behind the gold call as the note (they hold no slot value)"""

    conds = ("plan", "note", "gold")

    def __init__(self):
        self.data = mpt.load("Transfer")
        self.insts = {i["id"]: i for i in self.data["instances"]}
        if not all("pref_groups" in i for i in self.insts.values()):
            raise Fatal("processed.json has no pref_groups. Run ./run.sh build, then ./run.sh setup again.")
        self.note_keys = [(i, "note", "extract_note") for i in self.insts]
        self.keys = [(i, c, "call") for i in self.insts for c in self.conds]
        self.gens = None

    def note_model(self, key):
        return SLM

    def stage(self, key):
        return 0

    def messages(self, key):
        inst = self.insts[key[0]]
        if key[2] == "extract_note":
            return [{"role": "user", "content": NOTE_PROMPT.format(
                conversation=mpt.memory_text(self.data, inst, "oracle"), request="", focus="")}]
        system, user = mpt.messages(self.data, inst, "oracle")
        if key[1] == "plan":
            text = PLAN_CALL
        else:
            if key[1] == "gold":
                note = "\n".join(f"Consistent preference: {g.replace('_', ' ')}" for g in inst["pref_groups"])
            else:
                if self.gens is None:
                    self.gens = load_gen(RUN / run_name(SLM) / "gen")
                note = self.gens[key[0], "note", "extract_note"]["response"] or "None"
            text = system["content"] + NOTE.format(note=note)
        return [{"role": "system", "content": text}, user]


class MemoryCodeJobs(Hooks):
    """Short-history dialogues only; the key is (dialogue-query, condition, "code")."""

    def __init__(self):
        self.queries = {f"{d['id']}-{n}": (d, n) for d in memorycode.load() if d["history"] == "short"
                        for n in range(len(d["queries"]))}
        self.keys = [(i, c, "code") for i in self.queries for c in memorycode.CONDS]

    def messages(self, key):
        return memorycode.messages(*self.queries[key[0]], key[1])


def dataset_jobs():
    dataset = os.environ.get("DATASET")
    return (MPTJobs() if dataset == "mpt" else MemoryCodeJobs() if dataset == "memorycode" else
            ActJobs(load_tests()) if dataset == "act" else
            NoteJobs(load_tests()) if dataset == "notes" else PlanJobs(load_tests()) if dataset == "plan" else
            TransferJobs() if dataset == "transfer" else PlannerJobs(load_tests()) if dataset == "planner" else
            DiagJobs(load_tests()) if dataset == "diag" else SftJobs(load_tests()) if dataset == "sft" else
            Jobs(load_tests()))


def run_name(model):
    dataset = os.environ.get("DATASET")
    prefix = {"mpt": "exp2_mpt_", "memorycode": "exp2_memorycode_", "act": "exp3_act_", "notes": "exp4_notes_",
              "plan": "exp5_plan_", "transfer": "exp5_transfer_", "planner": "exp6_planner_", "diag": "exp7_diag_",
              "sft": "exp8_sft_"}.get(dataset, "exp2_")
    # a LIMIT trial of exp8 trains on LIMIT examples: its adapters and notes must not be taken for the full run's
    return prefix + model.split("/")[-1] + ("_trial" if dataset == "sft" and os.environ.get("LIMIT") else "")


def adapter_dir(method, fold):
    return RUN / run_name(SLM) / "adapters" / f"{method}_fold{fold}"


def key_of(r):
    return r["test_id"], r["cond"], r["task"]


def as_row(key, **kw):
    return dict(test_id=key[0], cond=key[1], task=key[2], **kw, time=now())


def load_gen(gen_dir):
    return {key_of(r): r for p in sorted(gen_dir.glob("*.jsonl")) for r in read_jsonl(p)}


# ── SLM: one worker process per GPU, supervised by the parent ──

def split_think(text):
    """(thinking, answer). Unclosed thinking (hit MAX_NEW_TOKENS) means there is no answer."""
    if "</think>" in text:
        think, _, answer = text.partition("</think>")
        return think.replace("<think>", "").strip(), answer.strip()
    if "<think>" in text:
        return text.replace("<think>", "").strip(), ""
    return "", text.strip()


def run_batches(items, batch, step, on_fail):
    """Calls step(items) in batches, halving the batch on CUDA OOM. An item that does not fit alone is skipped."""
    import torch
    i = 0
    while i < len(items):
        part = items[i:i + batch]
        try:
            step(part)
            i += len(part)
            continue
        except torch.OutOfMemoryError as e:
            if len(part) == 1:
                on_fail(part[0], e)
                i += 1
        torch.cuda.empty_cache()  # outside except: the traceback holds the tensors
        batch = max(1, len(part) // 2)
        log(f"CUDA OOM: batch size -> {batch}")


def slm_worker(keys_file, out_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    jobs, gpu, dev = dataset_jobs(), os.environ.get("GPU_ID"), device()
    run = Run(run_name(SLM))
    # WORKER_MODEL is set for another model than SLM_MODEL; "model@dir" adds the LoRA adapter saved in dir
    name, _, adapter = (os.environ.get("WORKER_MODEL") or SLM).partition("@")
    path = model_path(name)
    tk = AutoTokenizer.from_pretrained(path, padding_side="left")
    dtype = (torch.float32 if dev == "cpu" else
             torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16)
    split = os.environ.get("WORKER_SPLIT")  # over every GPU this worker sees
    if split:
        m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, device_map="auto").eval()
        if dev != "cpu" and {"cpu", "disk"} & set(m.hf_device_map.values()):
            raise Fatal(f"{path} does not fit on GPUs {gpu}: raise PLANNER_GPUS or use a smaller PLANNER_MODEL")
    else:
        m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(dev).eval()
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter).merge_and_unload().eval()
    log(f"worker gpu={gpu} device={dev} dtype={dtype}" + (f" adapter={Path(adapter).name}" if adapter else ""))
    eos = torch.tensor(m.generation_config.eos_token_id, device=dev)
    out = Jsonl(Path(out_path))

    items = [(k, tk.apply_chat_template(jobs.messages(k), add_generation_prompt=True, enable_thinking=jobs.thinking(k),
                                        tokenize=False) + jobs.prefix(k)) for k in map(tuple, read_json(keys_file))]
    items.sort(key=lambda x: len(x[1]))  # similar lengths together: less padding

    def step(part):
        # Seeded per batch, so a rerun with the same batches gives the same samples.
        seed = zlib.crc32(repr((SEED, [k for k, _ in part])).encode())
        torch.manual_seed(seed)
        t0 = time.time()
        ids = tk([p for _, p in part], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.inference_mode():  # sampling settings: the model's own generation_config.json
            gen = m.generate(**ids, max_new_tokens=MAX_NEW_TOKENS)[:, ids["input_ids"].shape[1]:]
        sec, rows = round(time.time() - t0, 2), []
        for (key, _), n_in, g in zip(part, ids["attention_mask"].sum(1).tolist(), gen):
            end = torch.isin(g, eos).nonzero()
            n = int(end[0]) + 1 if len(end) else len(g)
            think, answer = split_think(jobs.prefix(key) + tk.decode(g[:n], skip_special_tokens=True))
            rows.append(as_row(key, response=answer, thinking=think, input_tokens=n_in, output_tokens=n,
                               thinking_tokens=len(tk(think)["input_ids"]), finish_reason="stop" if len(end) else "length",
                               latency=sec, batch_size=len(part), seed=seed, gpu=gpu, dtype=str(dtype)))
        out.write(*rows)

    run_batches(items, 1 if split else int(os.environ.get("SLM_BATCH") or 32), step, lambda it, e: run.error(it[0], e, gpu=gpu))


def spawn_worker(gen_dir, slot, gpu, keys, script=(__file__, "slm-worker")):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(keys, f)
    n = os.environ.get("WORKER_THREADS") or "4"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(slot), "GPU_ID": gpu, "OMP_NUM_THREADS": n, "MKL_NUM_THREADS": n}
    return subprocess.Popen([sys.executable, "-u", *script, f.name, str(gen_dir / f"gpu{gpu}.jsonl")], env=env)


def supervise(run, pending, total, gen_dir, gpus, spawn=spawn_worker, poll=30, stage="gen"):
    """Split the pending jobs over the GPUs. When a worker dies or hangs, the next pass gives its
    leftovers to the workers that are still healthy."""
    alive, n = [], 0  # (indexes inside the container, physical ids); one entry may be a group, "4,5,6,7"
    for g in gpus:
        k = g.count(",") + 1
        alive.append((",".join(map(str, range(n, n + k))), g))
        n += k
    for p in range(MAX_PASSES + len(gpus)):
        todo = pending()
        if not todo:
            return 0
        log(f"{stage} pass {p + 1}: {len(todo)} jobs on GPUs {[g for _, g in alive]}")
        procs = {(s, g): spawn(gen_dir, s, g, todo[i::len(alive)]) for i, (s, g) in enumerate(alive)}
        size = lambda g: (gen_dir / f"gpu{g}.jsonl").stat().st_size if (gen_dir / f"gpu{g}.jsonl").exists() else 0
        start = {w: size(w[1]) for w in procs}
        seen = {w: (start[w], time.time()) for w in procs}
        try:
            while any(x.poll() is None for x in procs.values()):
                time.sleep(poll)
                for w, x in procs.items():
                    if size(w[1]) != seen[w][0]:
                        seen[w] = (size(w[1]), time.time())
                    elif x.poll() is None and time.time() - seen[w][1] > STALL_SEC:
                        log(f"worker gpu={w[1]} wrote nothing for {STALL_SEC}s, killing it")
                        x.kill()
                run.status(stage, total - len(pending()), total)
        finally:  # no orphan may keep a GPU while the restarted parent spawns new ones
            for x in procs.values():
                if x.poll() is None:
                    x.kill()
        for w, x in procs.items():
            if x.returncode == EXIT_FATAL:
                raise Fatal(f"worker gpu={w[1]} stopped, see the log above")
            if x.returncode:
                run.error(["worker", w[1]], RuntimeError(f"exit code {x.returncode}"), stage=stage)
                if size(w[1]) == start[w]:
                    log(f"GPU {w[1]} made no progress, not using it again in this session")
                    alive.remove(w)
        if not alive:
            raise RuntimeError("every GPU worker failed without progress")
    return len(pending())


# ── Main ──

def sampling(repo):
    """The sampling settings a model generates with."""
    g = read_json(Path(model_path(repo)) / "generation_config.json")
    return {k: g.get(k) for k in ("do_sample", "temperature", "top_p", "top_k")}


def slm_params():
    return dict(max_new_tokens=MAX_NEW_TOKENS, enable_thinking=True, seed=SEED, **sampling(SLM))


def digest(*texts):
    return hashlib.sha256("|".join(texts).encode()).hexdigest()[:16]


def require(dataset):
    """Exp 7 and 8 reuse exp3 and exp6 from the same RUN_NAME. Stop before any generation if they are not there."""
    model = SLM.split("/")[-1]
    exp3_, exp6_ = RUN / f"exp3_act_{model}", RUN / f"exp6_planner_{model}"
    for path in (exp3_ / "judge.jsonl", exp6_ / "judge.jsonl", exp6_ / "gen"):
        if not path.exists():
            raise Fatal(f"{path} not found. exp{7 if dataset == 'diag' else 8} needs the exp3 and exp6 results under the "
                        "same RUN_NAME: see run_exp7.sh.")
    noted = {key_of(r) for r in load_gen(exp6_ / "gen").values()}
    missing = [t for t in load_tests() for c in INDIRECT if (t["test_id"], c, "recall_big_note") not in noted]
    if missing:
        raise Fatal(f"{exp6_} has no recall_big note for {len(missing)} test x expression pairs. Finish exp6 first.")


def teacher_pass():
    """(test_id, cond) whose exp6 recall_big note was judged to state the preference (exp7-notes)."""
    path = RUN / f"exp7_notes_{SLM.split('/')[-1]}" / "note_judge.jsonl"
    return {(r["test_id"], r["cond"]) for r in read_jsonl(path) if r["task"] == "recall_big_note" and r["score"] == "pass"}


def require_teacher():
    path = RUN / f"exp7_notes_{SLM.split('/')[-1]}" / "note_judge.jsonl"
    judged = sum(r["task"] == "recall_big_note" for r in read_jsonl(path))
    if judged < len(EXPR) * len(load_tests()):
        raise Fatal(f"{path} has {judged} recall_big judgements. sft_teacher picks its training data from them: "
                    "run exp7-notes first.")


def sft_config(train):
    """train: the training settings of train_sft.py."""
    # the teacher is whatever wrote exp6's notes, not what the env file says now
    teacher = read_json(RUN / f"exp6_planner_{SLM.split('/')[-1]}" / "config.json")["settings"]["note_model"]
    return dict(model=SLM, generation=slm_params(), dataset="sft", methods=SFT_METHODS, teacher=teacher,
                train=train, judge_model=JUDGE, judge_params=JUDGE_PARAMS,
                prompts=digest(SYSTEM_PROMPT, HINT, NOTE, NOTE_PROMPT, NOTE_REQUEST, NOTE_FOCUS, ACT_JUDGE))


def main(backbone, dataset="knowact"):
    os.environ["DATASET"] = dataset  # inherited by the GPU workers
    is_mpt, is_code = dataset == "mpt", dataset == "memorycode"
    is_act = dataset in ("act", "notes", "plan", "planner", "diag", "sft")
    is_transfer = dataset == "transfer"
    model = GPT if backbone == "gpt" else SLM
    run = Run(run_name(model))
    jobs = dataset_jobs()
    if dataset == "planner" and len(os.environ["GPU_IDS"].split(",")) < PLANNER_GPUS:
        raise Fatal(f"GPUS={os.environ['GPU_IDS']} is fewer than PLANNER_GPUS={PLANNER_GPUS}")
    if backbone == "gpt":
        client()
        params = dict(max_completion_tokens=MAX_TOKENS, service_tier="flex")
    else:
        if not (is_mpt or is_code or is_transfer) and not os.environ.get("OPENAI_API_KEY"):
            log("WARNING: OPENAI_API_KEY is empty. Generation will run, but judging needs the key.")
        params = slm_params()
    if is_mpt:
        run.check_config(dict(model=model, generation=params, dataset="mpt", include_calls=mpt.INCLUDE_CALLS,
                              prompts=hashlib.sha256((mpt.SYSTEM + mpt.USER_TMPL).encode()).hexdigest()[:16]))
    elif is_code:
        run.check_config(dict(model=model, generation=params, dataset="memorycode", split="short",
                              conditions=memorycode.CONDS,
                              prompts=hashlib.sha256((memorycode.SYSTEM + memorycode.USER
                                                      + memorycode.USER_INSTRUCTION).encode()).hexdigest()[:16]))
    elif is_transfer:
        run.check_config(dict(model=model, generation=params, dataset="transfer", include_calls=mpt.INCLUDE_CALLS,
                              conds=list(jobs.conds), prompts=hashlib.sha256("|".join(
                                  (mpt.SYSTEM, mpt.USER_TMPL, PLAN_CALL, NOTE, NOTE_PROMPT)).encode()).hexdigest()[:16]))
    elif dataset == "plan":
        run.check_config(dict(model=model, generation=params, dataset="plan", judge_model=JUDGE, judge_params=JUDGE_PARAMS,
                              prompts=hashlib.sha256("|".join((SYSTEM_PROMPT, HINT, PLAN, ACT_JUDGE)).encode())
                              .hexdigest()[:16]))
    elif dataset == "diag":
        require("diag")
        run.check_config(dict(model=model, generation=params, dataset="diag", methods=jobs.methods, big_model=NOTE_MODEL,
                              big_generation=sampling(NOTE_MODEL), judge_model=JUDGE, judge_params=JUDGE_PARAMS,
                              prompts=digest(SYSTEM_PROMPT, HINT, NOTE, PREFILL, ACT_JUDGE)))
    elif dataset == "sft":  # train_sft.py has checked the settings, the training ones included
        pass
    elif dataset == "planner":
        run.check_config(dict(model=model, generation=params, dataset="planner", methods=jobs.methods,
                              note_model=PLANNER_MODEL, note_generation=sampling(PLANNER_MODEL),
                              judge_model=JUDGE, judge_params=JUDGE_PARAMS, prompts=hashlib.sha256("|".join(
                                  (SYSTEM_PROMPT, HINT, NOTE, NOTE_PROMPT, NOTE_REQUEST, NOTE_FOCUS, PLANNER_PROMPT,
                                   PLAN_GUIDE, ACT_JUDGE)).encode()).hexdigest()[:16]))
    elif dataset == "notes":
        run.check_config(dict(model=model, generation=params, dataset="notes", methods=NOTE_METHODS, conds=list(jobs.conds),
                              note_model=NOTE_MODEL, note_generation=sampling(NOTE_MODEL),
                              judge_model=JUDGE, judge_params=JUDGE_PARAMS, prompts=hashlib.sha256(
                                  "|".join((SYSTEM_PROMPT, HINT, NOTE, CUE_PROMPT, APPLY, ACT_JUDGE)).encode()).hexdigest()[:16]))
    elif is_act:
        run.check_config(dict(model=model, generation=params, dataset="act", methods=ACT_METHODS, judge_model=JUDGE,
                              judge_params=JUDGE_PARAMS, prompts=hashlib.sha256(
                                  "|".join((SYSTEM_PROMPT, HINT, NOTE, NOTE_PROMPT, NOTE_REQUEST, NOTE_FOCUS, ACT_JUDGE))
                                  .encode()).hexdigest()[:16]))
    else:
        run.check_config(dict(model=model, generation=params, judge_model=JUDGE, judge_params=JUDGE_PARAMS,
                              prompts=hashlib.sha256((SYSTEM_PROMPT + KNOW_JUDGE + ACT_JUDGE).encode()).hexdigest()[:16]))

    # ── Stage 1: generation ──
    gen_dir = run.dir / "gen"
    gen_dir.mkdir(exist_ok=True)

    def gen_pending(keys=jobs.keys):
        done = load_gen(gen_dir)
        return [k for k in keys if k not in done]

    if is_act or is_transfer:  # the answers need the notes, so the notes must be complete first
        group = lambda k: (jobs.stage(k), jobs.note_model(k))
        for g in sorted(dict.fromkeys(map(group, jobs.note_keys)), key=lambda g: g[0]):  # one set of workers per group
            keys, wm = [k for k in jobs.note_keys if group(k) == g], g[1]
            os.environ["WORKER_MODEL"] = wm  # inherited by the GPU workers
            gpus = os.environ["GPU_IDS"].split(",")
            if dataset == "planner":  # leftover GPUs stay idle
                if PLANNER_GPUS > 1:  # a model that fits on one GPU keeps batching
                    os.environ["WORKER_SPLIT"] = "1"
                gpus = [",".join(gpus[i:i + PLANNER_GPUS]) for i in range(0, len(gpus) - PLANNER_GPUS + 1, PLANNER_GPUS)]
            left = supervise(run, lambda: gen_pending(keys), len(keys), gen_dir, gpus)
            os.environ.pop("WORKER_MODEL")
            os.environ.pop("WORKER_SPLIT", None)
            if left:
                raise Incomplete(f"{left} notes failed, see {run.dir / 'errors.jsonl'}")

    log(f"gen: {len(jobs.keys) - len(gen_pending())}/{len(jobs.keys)} already done")
    if backbone == "gpt":
        def do_gen(key):
            text, meta = call(GPT, jobs.messages(key), max_completion_tokens=MAX_TOKENS)
            return as_row(key, response=text.strip(), **meta)
        left = run_pool(run, "gen", gen_pending, do_gen, Jsonl(gen_dir / "api.jsonl"), API_WORKERS, len(jobs.keys))
    else:
        left = 0
        for wm in dict.fromkeys(map(jobs.answer_model, jobs.keys)):  # one set of workers per answering model
            keys = [k for k in jobs.keys if jobs.answer_model(k) == wm]
            if wm != SLM:
                os.environ["WORKER_MODEL"] = wm
            left += supervise(run, lambda: gen_pending(keys), len(keys), gen_dir, os.environ["GPU_IDS"].split(","))
            os.environ.pop("WORKER_MODEL", None)

    if is_mpt or is_code or is_transfer:  # deterministic scoring, no judge
        (analyze.exp2_mpt if is_mpt else analyze.exp2_memorycode if is_code else analyze.exp5_transfer)(run.dir)
        run.status("incomplete" if left else "finished", len(jobs.keys) - len(gen_pending()), len(jobs.keys))
        if left:
            raise Incomplete(f"{left} items failed, see {run.dir / 'errors.jsonl'}")
        return

    # ── Stage 2: judge ──
    gens, jpath = load_gen(gen_dir), run.dir / "judge.jsonl"
    judgeable = [k for k in jobs.keys if k in gens]

    def judge_pending():
        done = {key_of(r) for r in read_jsonl(jpath)}
        return [k for k in judgeable if k not in done]

    def do_judge(key):
        t, resp = jobs.tests[key[0]], jobs.answer(gens[key]["response"])
        if not resp:  # truncated: nothing to judge
            return as_row(key, score="fail", reasoning="empty response", auto=True)
        if key[2] == "know":
            prompt = KNOW_JUDGE
            u = f"- Question: {jobs.query(key)}\n- Ground Truth: {t['know_test']['ground_truth']}\n- Assistant Response: {resp}"
        else:
            prompt = ACT_JUDGE
            u = f"- User Preference: {t['preference_text']}\n- User Request: {jobs.query(key)}\n- Assistant Response: {resp}"
        text, meta = call(JUDGE, [{"role": "user", "content": f"{prompt}\n\n---\n\n{u}"}], **JUDGE_PARAMS)
        score, why = parse_score(text)
        return as_row(key, score=score, reasoning=why, raw=text, **meta)

    left += run_pool(run, "judge", judge_pending, do_judge, Jsonl(jpath), API_WORKERS, len(judgeable))

    # ── Stage 3: metrics ──
    {"act": analyze.exp3, "notes": analyze.exp4, "plan": analyze.exp5_plan, "planner": analyze.exp6, "diag": analyze.exp7,
     "sft": analyze.exp8}.get(dataset, analyze.exp2)(run.dir)
    run.status("incomplete" if left else "finished", len(judgeable) - len(judge_pending()), len(jobs.keys))
    if left:
        raise Incomplete(f"{left} items failed, see {run.dir / 'errors.jsonl'}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["slm-worker"]:
        entry(lambda: slm_worker(*sys.argv[2:]))
    if sys.argv[1:] == ["judge-check"]:
        entry(judge_check)
    if sys.argv[1:] not in (["gpt"], ["slm"], ["slm", "mpt"], ["slm", "memorycode"], ["slm", "act"], ["slm", "notes"],
                            ["slm", "plan"], ["slm", "transfer"], ["slm", "planner"], ["slm", "diag"]):
        sys.exit("usage: exp2_oracle_context.py {gpt|slm} | slm {mpt|memorycode|act|notes|plan|transfer|planner|diag}")
    entry(lambda: main(*sys.argv[1:]))
