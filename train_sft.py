"""Exp 8: LoRA fine-tuning of SLM_MODEL to write the recall note, cross-fitted over personas, then the exp8 conditions
(exp2_oracle_context.SftJobs) and the judging of their notes.

Usage: train_sft.py            trains the missing adapters (one worker per GPU), generates, judges
       train_sft.py worker ... (internal)
Needs exp3, exp6 and exp7-notes under the same RUN_NAME.
Output: results/<RUN_NAME>/exp8_sft_<model>/{adapters/, train/*.jsonl, gen/, judge.jsonl, note_judge.jsonl, *.csv}.
With LIMIT: exp8_sft_<model>_trial/, trained on LIMIT examples of the LIMIT tests (only checks that it runs).
"""
import os

os.environ["DATASET"] = "sft"  # inherited by the generation workers

import random, shutil, sys, time
from pathlib import Path

import analyze
import exp2_oracle_context as e2
import judge_notes
from common import EXPR, RUN, Fatal, Incomplete, Jsonl, Run, device, entry, load_tests, log, model_path, now, read_json, write_json

SFT = ("sft_gold", "sft_teacher")  # the conditions that need an adapter
# Fixed before seeing any evaluation result. BATCH is the optimizer's batch; memory is set by SFT_MICRO_BATCH alone.
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
EPOCHS, LR, BATCH = 3, 1e-4, 8


def settings():
    return dict(lora=LORA, epochs=EPOCHS, lr=LR, batch=BATCH, folds=e2.FOLDS, limit=os.environ.get("LIMIT") or None)


def examples(method, tests, jobs, teacher, passed):
    """(messages, enable_thinking, reply) for every given test and expression type, in a fixed random order.
    teacher: exp6's notes by key, passed: the (test_id, cond) whose teacher note states the preference."""
    out = []
    for t in tests:
        for c in EXPR:
            messages = jobs.recall_prompt(t["test_id"], c)
            if method == "sft_gold":
                out.append((messages, False, t["preference_text"]))
            elif (t["test_id"], c) in passed:
                r = teacher[t["test_id"], c, "recall_big_note"]
                out.append((messages, True, f"<think>\n{r['thinking']}\n</think>\n\n{r['response']}"))
    random.Random(f"{e2.SEED} order").shuffle(out)
    return out[:int(os.environ["LIMIT"])] if os.environ.get("LIMIT") else out


def encode(tk, example):
    """Token ids and labels; only the reply (and the token that ends it) is learned."""
    messages, thinking, reply = example
    prompt = tk.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=thinking, tokenize=False)
    p = tk(prompt, add_special_tokens=False)["input_ids"]
    r = tk(reply + tk.eos_token, add_special_tokens=False)["input_ids"]
    return p + r, [-100] * len(p) + r


def train_one(method, fold, out, jobs, teacher, passed, progress):
    """Writes the adapter to out only when it is finished, so an interrupted training starts over."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name, t0 = out.name, time.time()
    progress.write(dict(adapter=name, stage="loading", time=now()))
    train, dev_tests, _ = e2.split(jobs.every, fold)
    if os.environ.get("LIMIT"):  # trial: only these tests have teacher notes. Not a held-out setup; never reused
        train, dev_tests = list(jobs.tests.values()), []
    path, dev = model_path(e2.SLM), device()
    tk = AutoTokenizer.from_pretrained(path)
    data = [encode(tk, x) for x in examples(method, train, jobs, teacher, passed)]
    held = [encode(tk, x) for x in examples(method, dev_tests, jobs, teacher, passed)]
    if not data:
        raise Fatal(f"{name}: no training example")
    torch.manual_seed(e2.SEED)
    bf16 = dev != "cpu" and torch.cuda.is_bf16_supported(including_emulation=False)
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16 if bf16 else torch.float32).to(dev)
    m.config.use_cache = False
    m = get_peft_model(m, LoraConfig(task_type="CAUSAL_LM", **LORA))
    m.gradient_checkpointing_enable()
    m.enable_input_require_grads()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR)
    micro = int(os.environ.get("SFT_MICRO_BATCH") or 4)
    log(f"{name}: {len(data)} examples, {len(held)} dev, {sum(p.numel() for p in params)} trainable parameters")

    def batch_loss(batch, backward):
        """Mean loss per learned token over the batch, the same however it is cut into micro-batches."""
        total = sum(sum(x != -100 for x in labels) for _, labels in batch)
        loss = 0.0
        for i in range(0, len(batch), micro):
            part = batch[i:i + micro]
            width = max(len(ids) for ids, _ in part)
            pad = lambda seqs, v: torch.tensor([s + [v] * (width - len(s)) for s in seqs], device=dev)
            ids = pad([ids for ids, _ in part], tk.pad_token_id)
            mask = pad([[1] * len(ids) for ids, _ in part], 0)
            labels = pad([labels for _, labels in part], -100)
            share = int((labels != -100).sum()) / total
            part_loss = m(input_ids=ids, attention_mask=mask, labels=labels).loss * share
            if backward:
                part_loss.backward()
            loss += float(part_loss.detach())
        return loss

    history, steps = [], -(-len(data) // BATCH)
    for epoch in range(EPOCHS):
        m.train()
        order = list(range(len(data)))
        random.Random(f"{e2.SEED} {name} {epoch}").shuffle(order)
        started, losses = time.time(), []
        for step in range(steps):
            batch = [data[i] for i in order[step * BATCH:(step + 1) * BATCH]]
            while True:
                try:
                    opt.zero_grad(set_to_none=True)
                    losses.append(batch_loss(batch, True))
                    break
                except torch.OutOfMemoryError:
                    if micro == 1:
                        raise
                micro //= 2  # outside except: the traceback holds the tensors
                torch.cuda.empty_cache()
                log(f"CUDA OOM: micro batch -> {micro}")
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if (step + 1) % 20 == 0 or step + 1 == steps:  # also what tells supervise() that this worker is alive
                progress.write(dict(adapter=name, epoch=epoch, step=step + 1, steps=steps, time=now(),
                                    loss=sum(losses[-20:]) / len(losses[-20:]),
                                    sec_per_step=round((time.time() - started) / (step + 1), 3)))
        m.eval()
        with torch.no_grad():
            dev_loss = batch_loss(held, False) if held else None
        history.append(dict(epoch=epoch, loss=sum(losses) / len(losses), dev_loss=dev_loss))
        log(f"{name} epoch {epoch + 1}/{EPOCHS}: loss {history[-1]['loss']:.4f} dev {dev_loss}")

    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    m.save_pretrained(tmp)
    write_json(tmp / "train.json", dict(examples=len(data), dev_examples=len(held), epochs=history,
                                        seconds=round(time.time() - t0)))
    tmp.rename(out)


def worker(keys_file, progress_path):
    """One process per GPU: trains the adapters in keys_file that do not exist yet."""
    jobs, progress = e2.dataset_jobs(), Jsonl(Path(progress_path))
    teacher = e2.load_gen(RUN / f"exp6_planner_{e2.SLM.split('/')[-1]}" / "gen")
    passed = e2.teacher_pass()
    for method, fold in read_json(keys_file):
        out = e2.adapter_dir(method, fold)
        if not out.exists():
            train_one(method, fold, out, jobs, teacher, passed, progress)
            import gc, torch
            gc.collect()
            torch.cuda.empty_cache()


def spawn(gen_dir, slot, gpu, keys):
    return e2.spawn_worker(gen_dir, slot, gpu, keys, (__file__, "worker"))


def main():
    e2.require("sft")
    e2.require_teacher()
    run = Run(e2.run_name(e2.SLM))
    run.check_config(e2.sft_config(settings()))  # before training: other settings need other adapters
    jobs = e2.dataset_jobs()
    wanted = [(m, f) for m in SFT for f in sorted({jobs.fold[t["persona_id"]] for t in jobs.tests.values()})]
    pending = lambda: [k for k in wanted if not e2.adapter_dir(*k).exists()]
    train_dir = run.dir / "train"
    train_dir.mkdir(exist_ok=True)
    e2.adapter_dir(*wanted[0]).parent.mkdir(exist_ok=True)
    log(f"train: {len(wanted) - len(pending())}/{len(wanted)} adapters already done")
    if e2.supervise(run, pending, len(wanted), train_dir, os.environ["GPU_IDS"].split(","), spawn=spawn, stage="train"):
        raise Incomplete(f"{len(pending())} adapters failed, see {run.dir / 'errors.jsonl'}")

    e2.main("slm", "sft")  # notes, answers, Act judge

    notes = {k: (jobs.tests[k[0]]["preference_text"], r["response"])
             for k, r in e2.load_gen(run.dir / "gen").items() if k[2].endswith("_note") and k[0] in jobs.tests}
    left = judge_notes.judge(run, run.dir / "note_judge.jsonl", notes)
    analyze.exp8(run.dir)
    run.status("incomplete" if left else "finished", len(notes) - left, len(notes))
    if left:
        raise Incomplete(f"{left} note judgements failed, see {run.dir / 'errors.jsonl'}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        entry(lambda: worker(*sys.argv[2:]))
    entry(main)
