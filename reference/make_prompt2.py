#!/usr/bin/env python3
"""Build a second test prompt (Tokyo weather) + expected greedy output.

Writes:
  data/prompt2_ids.f32       fp32 token ids (BOS + chat-template prompt)
  data/prompt2_expected.i32  int32 prompt ids + greedy continuation (incl. EOS)
"""
import json
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from numpy_ref import NumpyNeedle
from needle.model.run import build_prompt
from needle.model.tokenizer import get_tokenizer, BOS_ID, EOS_ID

QUERY = "What's the weather in Tokyo?"
NGEN = 16

def main():
    with open(os.path.join(HERE, "sample_tools.json")) as f:
        tools = json.load(f)
    tok = get_tokenizer(8192)
    prompt_ids = [BOS_ID] + tok.encode(build_prompt(QUERY, tools))
    print("prompt2 ids:", prompt_ids, "len", len(prompt_ids))

    ref = NumpyNeedle()
    ids = list(prompt_ids)
    gen = []
    for _ in range(NGEN):
        lg = ref.forward(np.asarray(ids, dtype=np.int64))
        nxt = int(np.argmax(lg[-1]))
        gen.append(nxt)
        ids.append(nxt)
        if nxt == EOS_ID:
            break
    print("prompt2 gen:", gen)
    print("prompt2 text:", repr(tok.decode(gen)))

    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    np.asarray(prompt_ids, np.float32).tofile(os.path.join(ROOT, "data", "prompt2_ids.f32"))
    np.asarray(ids, np.int32).tofile(os.path.join(ROOT, "data", "prompt2_expected.i32"))
    print("wrote data/prompt2_ids.f32 + data/prompt2_expected.i32")


if __name__ == "__main__":
    main()
