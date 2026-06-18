#!/usr/bin/env python3
"""Scaled cot-vs-swir benchmark against a running llama-server.

Statistically-meaningful version of the smoke test: N GSM8K test items,
concurrency 2 (uses the server's --parallel 2 slots), shipping swir params,
numeric grader. Reports accuracy + token distribution (the Pareto axes) per mode.

Usage:
  python phase_c_eval.py [N] [port] [n_predict]
Start the server first (text-only is fine), e.g.:
  llama-server -m <model> --host 127.0.0.1 --port 8090 -ngl 99 --ctx-size 8192 --parallel 2 \
      --flash-attn on --swir
Requires: pip install datasets
"""
import json
import os
import re
import statistics
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("HF_DATASETS_OFFLINE", "0")
from datasets import load_dataset  # noqa: E402

N         = int(sys.argv[1]) if len(sys.argv) > 1 else 200
PORT      = int(sys.argv[2]) if len(sys.argv) > 2 else 8090
N_PREDICT = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
URL       = f"http://127.0.0.1:{PORT}/completion"
TEMP      = 0.6
SWIR      = {"enabled": True, "alpha": 0.5, "window": 256, "max_switch_count": 2}  # shipping config


def gold_of(answer):
    return answer.split("####")[-1].strip().replace(",", "")


def grade(text, gold):
    t = text.replace(",", "")
    cands = []
    for pat in (r"\\boxed\{\s*(-?\d+(?:\.\d+)?)", r"final answer[^0-9-]*(-?\d+(?:\.\d+)?)",
                r"answer[^0-9-]*is[^0-9-]*(-?\d+(?:\.\d+)?)", r"answer[^0-9-]*(-?\d+(?:\.\d+)?)",
                r"####\s*(-?\d+(?:\.\d+)?)"):
        m = re.findall(pat, t, flags=re.IGNORECASE)
        if m:
            cands = m
            break
    if not cands:
        cands = re.findall(r"-?\d+(?:\.\d+)?", t)
    if not cands:
        return False
    try:
        return abs(float(cands[-1]) - float(gold)) < 1e-4
    except ValueError:
        return False


def run(args):
    idx, question, gold = args
    body = {"prompt": f"{question} Think step by step, then give the final answer.",
            "n_predict": N_PREDICT, "seed": 1000 + idx, "temperature": TEMP,
            "top_p": 0.95, "cache_prompt": False}
    if MODE_SWIR:
        body["swireasoning"] = SWIR
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for _ in range(2):  # one retry on transient error
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                d = json.load(r)
            return grade(d.get("content", ""), gold), int(d.get("tokens_predicted", 0))
        except Exception as e:
            last = e
    print(f"  item {idx} failed: {last}", file=sys.stderr)
    return False, 0


def evaluate(items, swir):
    global MODE_SWIR
    MODE_SWIR = swir
    results = list(ThreadPoolExecutor(max_workers=2).map(run, items))
    correct = sum(1 for ok, _ in results if ok)
    toks = [t for _, t in results]
    label = "swir" if swir else "cot "
    print(f"{label}: {correct}/{len(items)} = {100*correct/len(items):.1f}%  | "
          f"tokens mean={statistics.mean(toks):.0f} median={statistics.median(toks):.0f} "
          f"max={max(toks)} capped@{N_PREDICT}={sum(1 for t in toks if t>=N_PREDICT)}")
    return correct, statistics.mean(toks)


if __name__ == "__main__":
    ds = load_dataset("gsm8k", "main", split="test")
    items = [(i, ds[i]["question"], gold_of(ds[i]["answer"])) for i in range(min(N, len(ds)))]
    print(f"GSM8K N={len(items)}  n_predict={N_PREDICT} temp={TEMP} swir={SWIR}\n")
    c0, t0 = evaluate(items, False)
    c1, t1 = evaluate(items, True)
    print(f"\nSUMMARY (N={len(items)}): "
          f"cot {100*c0/len(items):.1f}% @ {t0:.0f} tok  vs  "
          f"swir {100*c1/len(items):.1f}% @ {t1:.0f} tok  "
          f"(acc {100*(c1-c0)/len(items):+.1f}pp, tokens {100*(t1-t0)/t0:+.0f}%)")
