#!/usr/bin/env python3
"""Hard set: cot-vs-swir on MATH-500 against a running llama-server.

Harder reasoning than GSM8K. Uses SwiReasoning's math500_grader (math_verify).
Concurrency 2, shipping swir params.

Setup:
  pip install datasets math-verify
  git clone https://github.com/sdc17/SwiReasoning   # provides grader.py (math500_grader)
Config via env vars:
  SWIREASONING_REPO   path to a SwiReasoning checkout providing grader.py (default: ./SwiReasoning)
  MV_PKGS             optional extra sys.path entry for an isolated math_verify install

Usage: python phase_c_math.py [N] [port] [n_predict]
"""
import json
import os
import sys
import statistics
import urllib.request
from concurrent.futures import ThreadPoolExecutor

_mv = os.environ.get("MV_PKGS")
if _mv:
    sys.path.insert(0, _mv)
sys.path.insert(0, os.environ.get("SWIREASONING_REPO", "./SwiReasoning"))
from datasets import load_dataset          # noqa: E402
from grader import math500_grader          # noqa: E402

N         = int(sys.argv[1]) if len(sys.argv) > 1 else 100
PORT      = int(sys.argv[2]) if len(sys.argv) > 2 else 8090
N_PREDICT = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
URL       = f"http://127.0.0.1:{PORT}/completion"
TEMP      = 0.6
SWIR      = {"enabled": True, "alpha": 0.5, "window": 256, "max_switch_count": 2}


def run(args):
    idx, problem, gold = args
    body = {"prompt": f"{problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
            "n_predict": N_PREDICT, "seed": 2000 + idx, "temperature": TEMP,
            "top_p": 0.95, "cache_prompt": False}
    if MODE_SWIR:
        body["swireasoning"] = SWIR
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for _ in range(2):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                d = json.load(r)
            # NOTE: do NOT grade here — math_verify uses signal-based timeouts that only work
            # in the main thread. Generation is threaded; grading happens in evaluate() (main).
            return d.get("content", ""), gold, int(d.get("tokens_predicted", 0))
        except Exception as e:
            last = e
    print(f"  item {idx} failed: {last}", file=sys.stderr)
    return "", gold, 0


def evaluate(items, swir):
    global MODE_SWIR
    MODE_SWIR = swir
    gen = list(ThreadPoolExecutor(max_workers=2).map(run, items))  # threaded I/O
    correct = 0                                                    # grade in MAIN thread
    for content, gold, _ in gen:
        try:
            if content and bool(math500_grader(content, gold)[0]):
                correct += 1
        except Exception:
            pass
    toks = [t for _, _, t in gen]
    label = "swir" if swir else "cot "
    print(f"{label}: {correct}/{len(items)} = {100*correct/len(items):.1f}%  | "
          f"tokens mean={statistics.mean(toks):.0f} median={statistics.median(toks):.0f} "
          f"capped@{N_PREDICT}={sum(1 for t in toks if t>=N_PREDICT)}")
    return correct, statistics.mean(toks)


if __name__ == "__main__":
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    items = [(i, ds[i]["problem"], ds[i]["answer"]) for i in range(min(N, len(ds)))]
    print(f"MATH-500 N={len(items)} n_predict={N_PREDICT} temp={TEMP} swir={SWIR}\n")
    c0, t0 = evaluate(items, False)
    c1, t1 = evaluate(items, True)
    print(f"\nSUMMARY MATH-500 (N={len(items)}): "
          f"cot {100*c0/len(items):.1f}% @ {t0:.0f} tok  vs  "
          f"swir {100*c1/len(items):.1f}% @ {t1:.0f} tok  "
          f"(acc {100*(c1-c0)/len(items):+.1f}pp, tokens {100*(t1-t0)/t0:+.0f}%)")
