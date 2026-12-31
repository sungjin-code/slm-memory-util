"""Download EMBED_MODEL, SLM_MODEL, NOTE_MODEL and PLANNER_MODEL (HF repo ids) into MODEL_DIR. Cache: HF_HOME. Rerun to resume."""
import os

from huggingface_hub import snapshot_download

from common import MODELS, entry, log


def main():
    token = os.environ.get("HF_TOKEN") or None  # from .env; empty means anonymous
    log("HF_TOKEN:", "set" if token else "not set")
    for repo in filter(None, [os.environ["EMBED_MODEL"], os.environ["SLM_MODEL"], os.environ.get("NOTE_MODEL"),
                               os.environ.get("PLANNER_MODEL")]):
        path = snapshot_download(repo, local_dir=MODELS / repo.split("/")[-1], token=token)
        log(repo, "->", path)


if __name__ == "__main__":
    entry(main)
