"""Shared run infrastructure: resumable jsonl logs, config guard, error classes, retry passes."""
import json, os, random, re, sys, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

EXIT_FATAL = 78  # entrypoint.sh does not restart on this code

DATA = Path(os.environ["DATA_DIR"]) / "dataset"
MODELS = Path(os.environ["MODEL_DIR"])
RUN = Path(os.environ["RESULT_DIR"]) / os.environ["RUN_NAME"]
EXPR = ["explicit", "incidental", "inferential"]
INDIRECT = ("inferential", "incidental")
# Exp 7 plan_forced: the reply's thinking starts with this sentence. It must say nothing about the preference.
PREFILL = ("<think>\nBefore I think about the request, I will go through the earlier conversation and write down what "
           "the user said about themselves there.\n\n- In the earlier conversation, the user")
MAX_PASSES = int(os.environ.get("MAX_PASSES") or 3)
stop = threading.Event()  # set on a fatal error so that sleeping retries give up


class Fatal(Exception):
    """Retrying cannot help (bad key, no credit, wrong config). Stops the run."""


class Incomplete(Exception):
    """Some items still failed after every pass. The container restarts and resumes."""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(*a):
    print(now(), *a, flush=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    """Atomic, so a crash never leaves a half-written file."""
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path):
    """Skips unparsable lines: a crash can cut the last one, and that item is simply redone."""
    if not Path(path).exists():
        return
    with open(path, encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f, 1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if line.strip():
                    log(f"skip broken line {path}:{n}")


class Jsonl:
    """Append-only, thread-safe, flushed on every write."""

    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torn = path.exists() and path.stat().st_size and path.read_bytes()[-1:] != b"\n"
        self.f, self.lock = open(path, "a", encoding="utf-8"), threading.Lock()
        if torn:
            self.f.write("\n")

    def write(self, *rows):
        with self.lock:
            self.f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            self.f.flush()


class Run:
    """One experiment directory: config.json, status.json, errors.jsonl."""

    def __init__(self, name):
        self.dir = RUN / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.errors = Jsonl(self.dir / "errors.jsonl")

    def check_config(self, cfg):
        """Refuse to resume with other settings, which would mix two conditions in one result."""
        path = self.dir / "config.json"
        old = read_json(path) if path.exists() else {"settings": cfg, "sessions": []}
        diff = {k: (old["settings"].get(k), cfg.get(k)) for k in {*old["settings"], *cfg}
                if old["settings"].get(k) != cfg.get(k)}
        if diff:
            raise Fatal(f"settings differ from the earlier run in {self.dir} (old, new): {diff}. "
                        "Use a new RUN_NAME, or restore the old settings.")
        old["sessions"].append({"started": now(), "git_commit": os.environ.get("GIT_COMMIT"),
                                "gpus": os.environ.get("GPU_IDS"), "limit": os.environ.get("LIMIT")})
        write_json(path, old)

    def status(self, stage, done, total, **kw):
        write_json(self.dir / "status.json", dict(stage=stage, done=done, total=total, updated=now(), **kw))

    def error(self, key, e, **kw):
        log("ERROR", key, type(e).__name__, str(e)[:300])
        self.errors.write(dict(time=now(), key=key, type=type(e).__name__, error=str(e)[:2000],
                               trace=traceback.format_exception(e)[-3:], **kw))


def run_pool(run, stage, pending, fn, out, workers, total):
    """Run fn over pending() in threads, saving each result at once. Failures get another pass.
    Returns the number of items that still failed."""
    for p in range(MAX_PASSES):
        jobs = pending()
        if not jobs:
            break
        if p:
            log(f"{stage}: pass {p + 1}, retrying {len(jobs)} failed items")
            time.sleep(float(os.environ.get("PASS_WAIT") or 60))
        done = total - len(jobs)
        pool = ThreadPoolExecutor(workers)
        futs = {pool.submit(fn, j): j for j in jobs}
        try:
            for f in as_completed(futs):
                try:
                    out.write(f.result())
                    done += 1
                    if done % 50 == 0 or done == total:
                        log(f"{stage} {done}/{total}")
                        run.status(stage, done, total)
                except Fatal:
                    raise
                except Exception as e:
                    run.error(futs[f], e, stage=stage)
        except Fatal:
            stop.set()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown()
    return len(pending())


def backoff(i, base=5, cap=300):
    """Exponential backoff with jitter; returns early if the run is stopping."""
    if stop.wait(min(base * 2 ** i, cap) * random.uniform(0.5, 1.5)):
        raise Fatal("run is stopping")


ANSWER_LINE = r"(?im)^[ \t]*(?:#{1,4}[ \t]*\**answer\**[ \t]*:?|\**answer\**[ \t]*:)\**"


def wrote_notes(text):
    """Whether a plan response lists anything before its answer line. Without this, plan is not the condition."""
    parts = re.split(ANSWER_LINE, text)
    return len(parts) > 1 and bool(re.sub(r"(?im)^\W*notes\W*$", "", parts[0]).strip())


def final_answer(text):
    """What follows the last "### Answer" line of a plan response (exp5); None without one."""
    parts = re.split(ANSWER_LINE, text)
    return parts[-1].strip() if len(parts) > 1 else None


def load_tests(every=False):
    """every: ignore LIMIT (fold assignment and training data must not change with it)."""
    path = DATA / "paired_tests.json"
    if not path.exists():
        raise Fatal(f"{path} not found. Run ./run.sh setup (or ./run.sh models) first.")
    tests = read_json(path)["paired_tests"]
    return tests[:int(os.environ["LIMIT"])] if os.environ.get("LIMIT") and not every else tests


def load_chunks(persona, expr):
    return read_json(DATA / "chunk_sequences" / persona / f"baseline_{expr}.json")["chunks"]


def model_path(repo):
    path = MODELS / repo.split("/")[-1]
    if not (path / "config.json").exists():
        raise Fatal(f"{path} not found. Run ./run.sh setup (or ./run.sh models) first.")
    return str(path)


def device():
    """Fails instead of silently running for days on CPU. ALLOW_CPU=1 is for local tests."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if os.environ.get("ALLOW_CPU") == "1":
        return "cpu"
    raise Fatal("no GPU visible in the container. Run ./run.sh check.")


def entry(fn):
    """Map the outcome to an exit code. os._exit: API threads may still be waiting on a request."""
    code = 0
    try:
        fn()
        log("DONE")
    except Fatal as e:
        log("FATAL", e); code = EXIT_FATAL
    except Incomplete as e:
        log("INCOMPLETE", e); code = 1
    except Exception:
        log("CRASH\n" + traceback.format_exc()); code = 1
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)
