"""Download MemoryCode (code, dataset, topics.json) into DATA_DIR/memorycode. Rerun to resume.
Model outputs, prompts and figures of the repository are left out."""
import io
import tarfile
import time
import urllib.request
from pathlib import PurePosixPath

from common import DATA, entry, log

COMMIT = "1ab87e119b2f9a498de8075219e1c07f6041b394"  # pinned: every run reads the same data
URL = f"https://codeload.github.com/Cohere-Labs-Community/MemoryCode/tar.gz/{COMMIT}"
OUT = DATA.parent / "memorycode"
N_DIALOGUES = 360


def wanted(rel):
    return ".." not in rel.parts and (str(rel) in ("topics.json", "README.md", "LICENSE")
                                      or rel.parts[0] in ("dataset", "code", "scripts"))


def main():
    done = OUT / f".complete-{COMMIT}"
    if done.exists():
        return log("already complete:", OUT)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(URL, timeout=300) as r:
                body = r.read()
            break
        except OSError as e:
            if attempt == 4:
                raise
            log(f"retry: {type(e).__name__}")
            time.sleep(10 * (attempt + 1))
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as tar:
        for m in tar:
            rel = PurePosixPath(*PurePosixPath(m.name).parts[1:])  # drop the "MemoryCode-<commit>" folder
            if m.isfile() and rel.parts and wanted(rel):
                dest = OUT / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(tar.extractfile(m).read())
    n = len(list((OUT / "dataset").glob("dialogue_*.json")))
    if n != N_DIALOGUES:
        raise RuntimeError(f"got {n} dialogues, expected {N_DIALOGUES}")
    done.touch()  # written last, so a cut-off extraction is redone
    log(f"{n} dialogues in {OUT}")


if __name__ == "__main__":
    entry(main)
