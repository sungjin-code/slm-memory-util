"""Download EMBED_MODEL, SLM_MODEL and NOTE_MODEL (HF repo ids) into MODEL_DIR. Cache: HF_HOME. Rerun to resume."""
import os

from huggingface_hub import snapshot_download

from common import MODELS, entry, log


def main():
    for repo in filter(None, [os.environ["EMBED_MODEL"], os.environ["SLM_MODEL"], os.environ.get("NOTE_MODEL")]):
        log(repo, "->", snapshot_download(repo, local_dir=MODELS / repo.split("/")[-1]))


if __name__ == "__main__":
    entry(main)
