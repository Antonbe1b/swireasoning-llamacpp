#!/usr/bin/env python3
"""cot-vs-swir GSM8K smoke against a running llama-server (/completion over HTTP).

Reproduces the standalone Pareto result through the server. Start the server first, e.g.:
  llama-server -m <model> --host 127.0.0.1 --port 8081 -ngl 99 --parallel 2 --flash-attn on --swir

Config via env var:
  SWIR_PORT   server port (default: 8081)
"""
import json
import os
import re
import statistics
import urllib.request

PORT      = int(os.environ.get("SWIR_PORT", "8081"))
URL       = f"http://127.0.0.1:{PORT}/completion"
N_PREDICT = 1024
SEED      = 1234
SWIR      = {"enabled": True, "alpha": 0.5, "window": 256, "max_switch_count": 2}

# canonical GSM8K items
ITEMS = [
    ("Natalia sold clips to 48 of her friends in April, and then she sold half as "
     "many clips in May. How many clips did she sell altogether in April and May?", 72),
    ("Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of "
     "babysitting. How much did she earn?", 10),
    ("Betty is saving money for a new wallet which costs $100. Betty has only half of "
     "the money she needs. Her parents decided to give her $15 for that purpose, and "
     "her grandparents twice as much as her parents. How much more money does Betty "
     "need to buy the wallet?", 5),
    ("Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and "
     "today, she read twice as many pages as yesterday. If she wants to read half of "
     "the remaining pages tomorrow, how many pages should she read?", 42),
    ("James writes a 3-page letter to 2 different friends twice a week. How many pages "
     "does he write a year?", 624),
    ("James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint. "
     "How many total meters does he run a week?", 540),
    ("Kylar went to the store to buy glasses for his new apartment. One glass costs $5, "
     "but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. "
     "How much does he need to pay for them?", 64),
    ("Tina makes $18.00 an hour. If she works more than 8 hours per shift, she is "
     "eligible for overtime, which is paid by your hourly wage + 1/2 your hourly wage. "
     "If she works 10 hours every day for 5 days, how much money does she make?", 990),
    ("A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts "
     "in total does it take?", 3),
]


def grade(text, gold):
    t = text.replace(",", "")
    for pat in (r"\\boxed\{\s*(-?\d+(?:\.\d+)?)", r"final answer[^0-9-]*(-?\d+(?:\.\d+)?)",
                r"answer[^0-9-]*(-?\d+(?:\.\d+)?)", r"####\s*(-?\d+(?:\.\d+)?)"):
        m = re.findall(pat, t, flags=re.IGNORECASE)
        if m:
            try:
                return abs(float(m[-1]) - gold) < 1e-6
            except ValueError:
                pass
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    try:
        return bool(nums) and abs(float(nums[-1]) - gold) < 1e-6
    except ValueError:
        return False


def run(question, swir):
    body = {"prompt": f"{question} Think step by step, then give the final answer.",
            "n_predict": N_PREDICT, "seed": SEED, "cache_prompt": False}
    if swir:
        body["swireasoning"] = SWIR
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    return d.get("content", ""), int(d.get("tokens_predicted", 0))


def evaluate(swir):
    label = "swir" if swir else "cot "
    correct, toks = 0, []
    for q, gold in ITEMS:
        text, ntok = run(q, swir)
        ok = grade(text, gold)
        correct += int(ok)
        toks.append(ntok)
        print(f"  [{label}] {'OK ' if ok else 'XX '} tok={ntok:4d} gold={gold:<4d} {q[:46]}")
    mean = statistics.mean(toks) if toks else 0
    print(f"{label}: {correct}/{len(ITEMS)} correct, mean {mean:.0f} tokens\n")
    return correct, mean


if __name__ == "__main__":
    print(f"server: {URL}  n_predict: {N_PREDICT}\n")
    for mode in (False, True):
        evaluate(mode)
