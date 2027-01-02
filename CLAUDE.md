# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Experiments on two benchmarks: KnowAct (do memory systems know a user preference, and act on it?) and MPT (personalized tool calling from multi-session history). README.md (Korean) is the user-facing guide: the code is pushed to GitHub, cloned on an Ubuntu server (8 GPUs, CUDA 11.6 driver) and run by following it. Keep the README in step with behavior changes. The user writes in Korean.

## Hard requirements

- Experiments run through Docker. Report writing the user asks for (analysis scripts, tables, figures from existing results) runs locally.
- Every file the experiments write goes under `../../data/sungjin/` (relative to the repo root).
- Experiments must recover from failures on their own, resume after interruption, and log enough to derive further metrics later.
- Every process has an explicit GPU assignment (devices 0-7) and CPU limit: one `GPUS` and one `CPUS` in `.env` for all experiments, overridable per run (`GPUS=4 ./run.sh exp1`).
- exp1 and exp2 run independently and may run in parallel; so do their MPT versions (`exp1-mpt`, `exp2-slm-mpt`). Parallel runs need a per-run `GPUS`.
- The gpt-6-luna backbone run is excluded for now: `run.sh` has no command for it, though the `gpt` code path in `exp2_oracle_context.py` remains and is tested. The SLM run still needs `OPENAI_API_KEY` for the judge.

## Commands

```bash
bash run_all.sh    # build, check, judge-check, setup, then all four experiments one after another
./run.sh build     # code is COPYed into the image: rebuild after every .py / entrypoint.sh change
./run.sh test      # fake model and API, no GPU or key needed
./run.sh check     # GPUs visible in the container, /data writable
./run.sh setup     # download dataset (~25 min, rate limited) and models
LIMIT=5 ./run.sh exp1          # smoke run on the first 5 tests
LIMIT=5 ./run.sh exp2-slm      # containers are detached
RUN_NAME=run3 ./run.sh exp7-all             # background: exp3 -> exp6 -> exp7 -> exp8 from scratch
./run.sh exp7-notes | exp7-slm | exp8-slm   # one at a time; need exp3 + exp6 under RUN_NAME
./run.sh status | logs <name> | stop <name> | analyze
```

A single test (there is no test framework; tests are plain functions):

```bash
docker run --rm --entrypoint python knowact -c "import test_recovery as t; t.test_parse()"
```

There is no linter configured. Dependencies are managed with uv (`uv add`, `uv lock`); the lock targets Linux x86_64 only, so `uv run` on a Windows dev machine is not expected to work.

On a Windows dev machine (Git Bash): `export MSYS_NO_PATHCONV=1`, and use a separate env file such as `ENV_FILE=.env.verify` (ignored by git) whose `HOST_DATA_ROOT` is an existing `C:/...` or `/c/...` folder, because `../../data` does not exist there.

## Architecture

`run.sh` sources `.env`, then starts one container per experiment (named `sungjin_<command>`) with a read-only root filesystem, `HOST_DATA_ROOT` mounted at `/data`, and `--gpus` / `--cpus` from `.env`. Inside, `entrypoint.sh` redirects output to `results/<RUN_NAME>/logs/<name>.log` and restarts the process after a crash, except on exit code 78 (`common.EXIT_FATAL`, raised as `Fatal`: bad key, no credit, settings mismatch).

`common.py` holds what every experiment shares: append-only jsonl that tolerates a torn last line, `Run.check_config` (refuses to resume a `RUN_NAME` whose settings differ), and `run_pool` with retry passes. Resume works by re-reading the jsonl logs and computing what is still pending; there is no separate checkpoint state. An item that never succeeds raises `Incomplete` and is never reported as finished.

- `exp1_oracle_retrieval.py`: per persona x expression type, rank the chunks with BM25 and bge-m3 and record how deep the oracle chunk (the one carrying the target preference) sits. Ties are counted against the oracle (`rank`); `rank_optimistic` is kept alongside.
- `exp2_oracle_context.py`: generate answers with the oracle chunk as chat history, then judge. No zero-memory baseline is run (the user's choice), for either dataset. The SLM path runs one worker subprocess per GPU, supervised by a parent that redistributes a dead or stalled worker's jobs.
- Exp 3 (`exp3-slm`, `exp2_oracle_context.py slm act`, class `ActJobs`): Act only, four ways to help the SLM use the oracle chunk (`hint`, `recall`, `extract`, `gold`). Notes for `recall`/`extract` are generated first and must be complete before the answers. `analyze.exp3` reads the no-help baseline from `exp2_<model>/` in the same `RUN_NAME`.
- Exp 4 (`exp4-slm`, `slm notes`, class `NoteJobs`): inferential and incidental only; `cue`, `cue_big` (note by `NOTE_MODEL`, worker env `WORKER_MODEL`), `gold_apply`. `analyze.exp4` reads `hint`/`extract`/`gold` from `exp3_act_<model>/` in the same `RUN_NAME`. `./run.sh models` downloads the models alone.
- Exp 5 (planning, FAILURE_ANALYSIS.md P1): `exp5-slm` (`slm plan`, `PlanJobs`: KnowAct Act, one call that lists then answers; only the text after `### Answer` is judged; baselines from `exp3_act_<model>/`) and `exp5-slm-transfer` (`slm transfer`, `TransferJobs`: MPT Transfer plan/note/gold; baseline `exp2_mpt_<model>/`; gold = preference group names from `pref_groups` in `processed.json`).
- Exp 6 (`exp6-slm`, `slm planner`, class `PlannerJobs`): `PLANNER_MODEL` (32B, split over `PLANNER_GPUS` GPUs per worker, no batching) plans (request only) and extracts, `SLM_MODEL` only answers; `plan_big` vs `recall_big` (no plan). Baselines from `exp3_act_<model>/`. Each step is its own call because exp5's in-call plan was skipped. Not the FAILURE_ANALYSIS `plan` condition.
- Exp 7 (diagnosis): `exp7-notes` (`judge_notes.py`: judges whether exp3/exp6 notes state the preference; stops unless it agrees with the exp6 notes in `note_labels.csv`, which were not used to revise the prompt) and `exp7-slm` (`slm diag`, `DiagJobs`: `gold_mixed`, `gold_only`, `gold_big`, `plan_forced`). The workers' hooks are `answer_model`, `prefix`, `thinking` on the job classes.
- Exp 8 (`exp8-slm`, `train_sft.py` then `SftJobs`): LoRA on `SLM_MODEL` to write the recall note, 5-fold over personas (`folds`/`split`), compared with a few-shot control. Needs `exp7-notes`. With `LIMIT` it writes to `exp8_sft_<model>_trial/`.
- Exp 7 and 8 reuse the exp3 and exp6 results under the same `RUN_NAME` and refuse to start without them (`require`, checked inside the container because host file tests may not work on the server). `./run.sh exp7-all` (with a new `RUN_NAME`; runs `run_exp7.sh` with nohup on the host) produces the whole chain from scratch, with `PLANNER_MODEL=Qwen/Qwen3-8B` as in the reported exp6; `note_labels.csv` carries the labelled note texts so it depends on no run.
- MPT: `prepare_mpt.py` downloads the release and builds `processed.json` (with the oracle sessions); `mpt.py` holds the prompt, parser and F1 scoring, ported from the reference code in `mpt-pilot-main/` (git-ignored, not needed at run time). The same two experiment scripts take `mpt` as an argument; MPT uses no judge and no API.
- `analyze.py`: recomputes all metrics from the logs alone; both experiments call it at the end.

Settings that change results belong in the `check_config` dict, so that runs with different conditions are not mixed.

## Failure analysis

`FAILURE_ANALYSIS.md` defines the three failure types (P1 planning, P2 inference, P3 application), the conditions that separate them, and the decision rules. Use it when analyzing any benchmark's results or adding a new benchmark, and update its section 6 with the outcome. Do not claim P1 without the `plan` condition.

## Benchmark fidelity

The judge is gpt-5.1 with reasoning effort none and temperature 0 (the official gpt-5 is retired). The judge prompts and the 2x2 metrics follow the official repo (https://anonymous.4open.science/r/KnowAct_Benchmark-5BEB/; `ref_scripts/` holds a local, git-ignored copy of some of its scripts). The official Act judge is a paired comparison against a zero-memory response; since no `zero` condition is run, ours judges the single response. Deliberate deviations are listed in README section 6; add to that list when introducing another.

The site allows about one request per second (429 otherwise), and its file listing is `/api/repo/<id>/files/?path=<dir>` (entries without `size` are folders).
