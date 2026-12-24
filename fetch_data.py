"""Download KnowAct dataset/ from anonymous.4open.science into DATA_DIR. Rerun to resume: saved files are kept."""
import json, time, urllib.parse, urllib.request

from common import DATA, entry, log

BASE = "https://anonymous.4open.science/api/repo/KnowAct_Benchmark-5BEB"
ROOT = "dataset"
N_FILES = 155


def get(url):
    time.sleep(1.2)  # site allows ~1 request/s, else 429
    for attempt in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
                return r.read()
        except Exception:
            if attempt == 7:
                raise
            time.sleep(5 * (attempt + 1))  # backoff (site rate-limits with 429)


def walk(path):
    """Yield repo file paths under `path` (entries without `size` are folders)."""
    for e in json.loads(get(f"{BASE}/files/?path={urllib.parse.quote(path)}")):
        p = f"{e['path']}/{e['name']}".lstrip("/")
        if "size" in e:
            yield p
        else:
            yield from walk(p)


def main():
    count = lambda: len(list(DATA.rglob("*.json")))
    if count() >= N_FILES:
        return log("dataset already complete:", DATA)
    for i, p in enumerate(walk(ROOT), 1):
        dest = DATA.parent / p
        if not dest.exists():
            body = get(f"{BASE}/file/{urllib.parse.quote(p)}")
            json.loads(body)  # an error page must not be saved as data
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(body)
            tmp.replace(dest)
        log(f"{i}/{N_FILES}", p)
    if count() < N_FILES:
        raise RuntimeError(f"only {count()}/{N_FILES} files in {DATA}")


if __name__ == "__main__":
    entry(main)
