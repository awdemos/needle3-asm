# needle3-asm — from-scratch AArch64 engine for Cactus Needle 3

A from-scratch AArch64 (NEON) inference engine for **Cactus Compute
[Needle 3](https://huggingface.co/Cactus-Compute/needle3)**, a 121M-parameter
on-device tool-calling model. The whole model — embedding, engram n-gram
memory, 20 mhc hyper-connection layers (GQA attention + Hadamard/Kronecker
MLP), confidence head, tied-embedding logits, greedy decode — runs in a
single no-libc AArch64 binary (`build/needle`): no BLAS, no libc, no Python
at inference time, just `as` + `ld`. It also boots bare-metal under QEMU.

## Status: full engine VERIFIED vs oracle

`./verify.sh` rebuilds everything and checks every stage against the golden
references:

- ZCRMSNorm / GQA attention / Hadamard MLP kernel harnesses — PASS
- all 20 layer stream states, final logits — rel ~1e-6 vs the fp32 numpy
  reference (which itself reproduces the JAX bf16 oracle's argmax + tokens)
- confidence head scalar — rel ~2e-6
- greedy decode of 32 tokens — **exact match** with the JAX oracle
  (`<tool_call>[{"name":"get_weather","arguments":{"city":"Paris"}}]</tool_call>`)

## Layout

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — the model spec, from the `needle`
  package's JAX `architecture.py` (the authoritative reference for this model).
- `engine/needle.S` — the full engine (forward + confidence + greedy decode).
- `engine/kernels.inc` — shared NEON fp32 kernels: matmul, conv taps, per-head
  ZCRMSNorm, RoPE, GQA attention core, softmax, vectorized exp (Cody-Waite +
  degree-5 poly), sigmoid/silu gates, Kronecker MLP stages.
- `engine/sys.inc` — no-libc Linux syscall helpers (openat/mmap/write/exit).
- `engine/test_zcrms.S`, `test_attn.S`, `test_mlp.S` — per-kernel harnesses.
- `reference/` — oracle capture (`capture_oracle.py`), golden exporters
  (`export_n0c/n3b/n4/n5.py`), and `numpy_ref.py`, the validated fp32
  full-forward reference used for per-stage goldens.
- `compare.py` — fp32 comparator (abs < 1e-3 or rel-to-scale < 1e-5).

## Running

```sh
# one-off: weights + python deps (jax[cpu], flax, sentencepiece, safetensors)
scripts/get_weights.sh
export PY=/path/to/python   # with the deps above; default: whistle venv

# export goldens + weights (one-off)
cd reference
$PY capture_oracle.py     # JAX oracle -> oracle.npz
$PY export_n0c.py         # embedding + zcrms goldens
$PY export_n3b.py         # attention goldens
$PY export_n4.py          # hadamard goldens
$PY export_n5.py          # all engine weights + traces
cd ..

./verify.sh          # build + verify everything
./build/needle 0     # forward on the golden prompt: dumps logits/intermediates
./build/needle N     # greedy-decode N tokens -> data/gen_ids.i32

# arbitrary prompts (pre-tokenized fp32 ids, BOS-prefixed):
./build/needle N <plen> <prompt_ids.f32>
# generation stops early at EOS (id 1); the EOS token is included in the output
./scripts/test_prompt2.sh   # end-to-end test on a second prompt (Tokyo)
```

Weights come from `checkpoints/needle3.safetensors` (fp16, unquantized;
the engine computes in fp32) — fetch with `scripts/get_weights.sh`. Decode uses a KV-cached single-position path
(`decode_step`) with per-layer K/V caches and per-site engram caches —
~50 ms/token at T≈100 on this host.

## Bare-metal (QEMU)

The same engine builds as a bare-metal ELF (`build/needle.elf`) with
semihosting file I/O (`engine/sys_bare.inc`, `engine/boot_bare.S`,
`engine/needle.ld`):

```sh
make -f engine/Makefile needle-bare
make -f engine/Makefile run-bare     # qemu-system-aarch64 -M virt -cpu cortex-a57 ...
```

It boots on `-M virt`, loads the fp32 weights via ARM semihosting, decodes 32
tokens, writes `data/gen_ids.i32` back to the host, and exits — **verified
32/32 tokens identical to the JAX oracle, ~90 s under TCG**. `-cpu
cortex-a57` (or any 64-bit CPU) is **required** — the virt machine's default
CPU is 32-bit and the ELF loader will reject the image. `verify.sh` runs this
stage automatically when qemu-system-aarch64 is installed.

Bare-metal gotchas encoded in the boot stub: CPACR_EL1.FPEN must be set
(qemu boots with FP trapped), and all engine code must live in `.text` —
an include that leaves the assembler in `.rodata` will misalign functions
and the linker silently truncates misaligned `bl` targets.

## Limitations

- Prompts are read as pre-tokenized fp32 ids (default
  `data/trace_prompt_ids.f32`, or pass a path + length as argv[3]/argv[2]);
  there is no tokenizer in the asm (sentencepiece runs in the reference venv).
- Context is capped at TMAX=256 positions (RoPE tables + KV caches); the
  prompt is 99 tokens, so ~157 tokens of generation.
- Compute is fp32 throughout (the reference model is bf16; fp32 matches it
  to ~1e-6 relative, well within argmax tolerance).

## Reference runtime

The JAX reference runs on CPU (jax[cpu], flax, optax, sentencepiece,
safetensors):
`needle run --checkpoint checkpoints/needle3.safetensors
--query "..." --tools reference/sample_tools.json --temperature 0`.

verify.sh uses `PY` (default `~/.venvs/whistle/bin/python`) for the reference
python; override with `PY=/path/to/python ./verify.sh`.

## License

MIT — see [LICENSE](LICENSE). Needle 3 weights are downloaded separately and
are subject to their own license (see the
[model card](https://huggingface.co/Cactus-Compute/needle3)).
