#!/usr/bin/env python3
"""cot-vs-swir smoke on a few GSM8K-style items via the llama-swir binary.

Scaffold for the Pareto axes (accuracy, mean completion tokens). Uses a
self-contained numeric grader (no math_verify dep). For the scaled benchmark
against a running llama-server, see phase_c_eval.py / phase_c_math.py.

Config via env vars:
  LLAMA_SWIR_BIN   path to the built llama-swir binary (default: ./build/bin/llama-swir)
  SWIR_MODEL       path to a .gguf model            (default: model.gguf)
"""
import os
import re
import subprocess
import statistics

BIN   = os.environ.get("LLAMA_SWIR_BIN", "./build/bin/llama-swir")
MODEL = os.environ.get("SWIR_MODEL", "model.gguf")
N_PREDICT = 512

# (question, integer gold)
ITEMS = [
    ("Natalia sold clips to 48 friends in April, then half as many in May. "
     "How many clips did she sell altogether?", 72),
    ("A robe takes 2 bolts of blue fiber and half that much white fiber. "
     "How many bolts in total does it take?", 3),
    ("Weng earns $12 an hour for babysitting. Yesterday she did 50 minutes "
     "of babysitting. How much did she earn?", 10),
]

SWIR_ARGS = ["--swir-soft-embd", "--swir-window", "128", "--swir-alpha", "0.6",
             "--swir-max-switches", "2"]
# fixed seed in the binary (default 1234) => cot and swir are reproducible & comparable


def grade(text: str, gold: int) -> bool:
    """Extract the model's final integer answer and compare to gold."""
    t = text.replace(",", "")
    # prefer a number after an explicit answer marker, else the last number in the text
    for pat in (r"\\boxed\{\s*(-?\d+(?:\.\d+)?)", r"final answer[^0-9-]*(-?\d+(?:\.\d+)?)",
                r"answer[^0-9-]*(-?\d+(?:\.\d+)?)", r"####\s*(-?\d+(?:\.\d+)?)"):
        m = re.findall(pat, t, flags=re.IGNORECASE)
        if m:
            try:
                return abs(float(m[-1]) - gold) < 1e-6
            except ValueError:
                pass
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    if not nums:
        return False
    try:
        return abs(float(nums[-1]) - gold) < 1e-6
    except ValueError:
        return False


def run(question: str, swir: bool):
    prompt = f"{question} Think step by step, then give the final answer."
    cmd = [BIN, "-m", MODEL, "-n", str(N_PREDICT), "-p", prompt]
    cmd += SWIR_ARGS if swir else ["--swir-off"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    gen = p.stdout
    if gen.startswith(prompt):          # strip the echoed prompt so it isn't graded
        gen = gen[len(prompt):]
    ntok = 0
    m = re.search(r"decoded (\d+) tokens", p.stderr)
    if m:
        ntok = int(m.group(1))
    return gen, ntok


def evaluate(swir: bool):
    label = "swir" if swir else "cot "
    correct, toks = 0, []
    for q, gold in ITEMS:
        gen, ntok = run(q, swir)
        ok = grade(gen, gold)
        correct += int(ok)
        toks.append(ntok)
        print(f"  [{label}] {'OK ' if ok else 'XX '} tok={ntok:4d} gold={gold:<4d} {q[:48]}")
    mean_tok = statistics.mean(toks) if toks else 0
    print(f"{label}: {correct}/{len(ITEMS)} correct, mean {mean_tok:.0f} tokens\n")
    return correct, mean_tok


if __name__ == "__main__":
    print(f"model: {MODEL.split('/')[-1]}  n_predict: {N_PREDICT}\n")
    for mode in (False, True):
        evaluate(mode)
