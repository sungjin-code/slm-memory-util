"""Download the MPT release and convert it to processed.json (one record per instance, with its oracle sessions).

Oracle sessions of an instance = sessions that executed a gold (function, slot, value)
                               ∪ evidence sessions of every preference group whose rules contain that triple.
Preference Transfer has no direct session by design; Recall targets outside the preference groups have no group.
"""
import json, os, re, time, urllib.request
from collections import Counter

from common import entry, log, read_json, write_json
from mpt import DIR, PROCESSED, contains, parse_call

BASE = "https://anonymous.4open.science/api/repo/MPT-4051/file/data/"
FILES = ["histories.json", "instances.json", "pref_groups.json"]
EXPECTED = (459, 4695)  # histories, instances
TYPES = {"easy": "Recall", "medium": "Induction", "hard": "Transfer"}
BOOLISH = {"on", "off", "true", "false"}  # "turn on" would falsely 'state' eco_mode="on"
MAX_ENUM = 12


def download(name):
    dest = DIR / name
    if dest.exists():
        return
    for attempt in range(8):
        time.sleep(1.5 + 5 * attempt)  # site allows ~1 request/s
        try:
            req = urllib.request.Request(BASE + name, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as r:
                body = r.read()
            json.loads(body)  # an error page or a cut download must not be saved
            break
        except Exception as e:
            if attempt == 7:
                raise
            log(f"retry {name}: {type(e).__name__}")
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(body)
    tmp.replace(dest)
    log("downloaded", name, len(body), "bytes")


def triples(calls):
    return {(f, k, v) for f, args in map(parse_call, calls) for k, v in args}


def parse_query(q):
    turns = []
    for line in q.split("\n"):
        m = re.match(r"^(User|Assistant):\s?(.*)$", line)
        if m:
            turns.append([m.group(1), m.group(2)])
        elif turns:
            turns[-1][1] += "\n" + line
    return turns or [["User", q]]


def build_schema(histories, instances):
    vals = {}
    calls = [c for h in histories for s in h["sessions"] for c in s["api_call"]]
    calls += [g for i in instances for g in i["reference_ground_truth"]]
    for fn, args in map(parse_call, calls):
        for k, v in args:
            vals.setdefault(fn, {}).setdefault(k, set()).add(v)
    return {fn: {"name": fn, "parameters": {k: sorted(v) if len(v) <= MAX_ENUM else "string" for k, v in sorted(sl.items())}}
            for fn, sl in sorted(vals.items())}


def process(histories, instances, groups):
    hist = {h["example_id"]: h for h in histories}
    schema = build_schema(histories, instances)
    targets = {(parse_call(i["reference_ground_truth"][0])[0], k) for i in instances if i["query_type"] == "singleturn"
               for k, _ in parse_call(i["reference_ground_truth"][0])[1]}
    rules = {name: {(r["domain"], r["slot"], r["value"]) for r in g["rules"]} for name, g in groups.items()}
    sessions = {h["example_id"]: [dict(idx=n, dialogue_id=s["dialogue_id"], calls=s["api_call"],
                                       turns=[[t["role"], t["message"]] for t in s["dialogue"]])
                                  for n, s in enumerate(h["sessions"], 1)] for h in histories}
    out = []
    for i in instances:
        h, gold = hist[i["example_id"]], triples(i["reference_ground_truth"])
        direct = {s["dialogue_id"] for s in h["sessions"] if gold & triples(s["api_call"])}
        pref = {d for p in h["api_calls_pref"] if gold & rules[p["value_group"]]
                for e in p["evidence"] for v in e["values"] for d in v["meta"]["dialogue_ids"]}
        oracle = [n for n, s in enumerate(h["sessions"]) if s["dialogue_id"] in direct | pref]
        if not oracle:
            raise ValueError(f"no oracle session for {i['sample_id']}")
        groups_of_gold = sorted({p["value_group"] for p in h["api_calls_pref"] if gold & rules[p["value_group"]]})
        golds = [dict(function=f, arguments=dict(a)) for f, a in map(parse_call, i["reference_ground_truth"])]
        query = parse_query(i["query"])
        user_text = " ".join(t for who, t in query if who == "User")
        g0 = golds[0]
        varying = {k for k in g0["arguments"] if len({g["arguments"].get(k) for g in golds}) > 1}
        implicit = [k for k, v in g0["arguments"].items()
                    if k in varying or ((g0["function"], k) in targets and (v.lower() in BOOLISH or not contains(user_text, v)))]
        out.append(dict(
            id=i["sample_id"], history_id=i["example_id"], reasoning_type=TYPES[i["pref_type"]], query_type=i["query_type"],
            conflict=bool(i["conflict"]), query=query, gold_calls=golds, implicit_slots=implicit,
            target_slots_fn=sorted(k for f, k in targets if f == g0["function"]),
            functions=[g0["function"]] if i["schema"] == "easy" else list(schema),
            oracle=oracle, pref_groups=groups_of_gold, n_direct=len(direct), n_pref=len(pref)))
    return dict(schema=schema, histories=sessions, instances=out)


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download(name)
    data = process(*(read_json(DIR / f) for f in FILES))
    n = (len(data["histories"]), len(data["instances"]))
    if n != EXPECTED:
        raise ValueError(f"got {n} (histories, instances), expected {EXPECTED}")
    write_json(PROCESSED, data)
    # exp5 gives these names to the model as the gold preference: they must not spell out the answer
    leaks = sum(any(contains(g.replace("_", " "), c["arguments"][s]) for g in i["pref_groups"] for c in i["gold_calls"]
                    for s in i["implicit_slots"] if s in c["arguments"]) for i in data["instances"])
    log("preference groups:", sorted({g for i in data["instances"] for g in i["pref_groups"]}))
    log("instances whose group names contain an implicit gold value:", leaks)
    log("wrote", PROCESSED, n, dict(Counter((i["reasoning_type"], i["query_type"]) for i in data["instances"])))


if __name__ == "__main__":
    entry(main)
