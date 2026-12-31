# needle3-asm: from-scratch AArch64 engine for Cactus Needle 3

[![Sponsor on GitHub](https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/awdemos)

A hand-written AArch64 (NEON) inference engine for **Cactus Compute
[Needle 3](https://huggingface.co/Cactus-Compute/needle3)**, a 121M-parameter
on-device tool-calling model. The whole model runs in a single no-libc
(no C standard library, raw Linux syscalls only) AArch64 binary built with
`as` and `ld`, and the same code also builds as a bare-metal ELF that boots
under QEMU. Output is checked token-for-token against a JAX reference.

## What it does

The engine implements the full model in assembly: token embedding, engram
n-gram memory (the model's learned per-position key-value memory), 20 mhc
hyper-connection layers (grouped-query attention, or GQA, plus a
Hadamard/Kronecker MLP), the confidence head, tied-embedding logits, and
greedy decoding. There is no BLAS, no libc, and no Python at inference time.
For the model spec and the meaning of each term, see
[ARCHITECTURE.md](ARCHITECTURE.md), which is transcribed from the `needle`
package's JAX `architecture.py`.

## Status: verified against the reference

`./verify.sh` rebuilds everything and checks each stage against golden
values:

- ZCRMSNorm (zero-centered RMSNorm), GQA attention, and Hadamard MLP kernel
  harnesses pass.
- All 20 layer stream states and the final logits match the fp32 numpy
  reference to about 1e-6 relative error.
- The confidence head scalar matches to about 2e-6 relative error.
- Greedy decoding of 32 tokens matches the JAX oracle exactly, including the
  tool-call output
  `` `[{"name":"get_weather","arguments":{"city":"Paris"}}] ``.

The fp32 numpy reference is itself a separate implementation; it agrees with
the JAX bf16 (bfloat16) oracle on argmax choices and generated tokens.

## Prerequisites

- An AArch64 assembler and linker (`as`, `ld`), either native on aarch64 or
  from a cross toolchain. The Linux build produces a binary that only runs on
  aarch64.
- GNU make.
- Python 3 with the reference dependencies (`jax[cpu]`, flax, optax,
  sentencepiece, safetensors) for the golden exports and `verify.sh`.
- Optionally `qemu-system-aarch64` for the bare-metal stage.

## Layout

- **[ARCHITECTURE.md](ARCHITECTURE.md)**: the model spec, from the `needle`
  package's JAX `architecture.py`.
- `engine/needle.S`: the full engine (forward pass, confidence head, greedy
  decode).
- `engine/kernels.inc`: shared NEON fp32 kernels: matmul, conv taps,
  per-head ZCRMSNorm, RoPE (rotary position embedding), GQA attention core,
  softmax, vectorized exp (Cody-Waite argument reduction plus a degree-5
  polynomial), sigmoid/silu gates, Kronecker MLP stages.
- `engine/sys.inc`: no-libc Linux syscall helpers (openat/mmap/write/exit).
- `engine/test_zcrms.S`, `engine/test_attn.S`, `engine/test_mlp.S`:
  per-kernel harnesses.
- `reference/`: oracle capture (`capture_oracle.py`), golden exporters
  (`export_n0c.py`, `export_n3b.py`, `export_n4.py`, `export_n5.py`), and
  `numpy_ref.py`, the validated fp32 full-forward reference used for
  per-stage goldens.
- `compare.py`: fp32 comparator (absolute error < 1e-3, or relative to
  scale < 1e-5).

`build/`, `data/`, and `checkpoints/` are produced by the build and scripts
and are not checked into the repository.

## One-time setup

Fetch the weights with `scripts/get_weights.sh`; they land at
`checkpoints/needle3.safetensors` (fp16, unquantized; the engine computes in
fp32).

Then export the goldens and weights. Set `PY` to a Python that has the
reference dependencies; if `PY` is unset the scripts fall back to
`~/.venvs/whistle/bin/python`, which you will not have unless you create it.

```sh
export PY=/path/to/python

cd reference
$PY capture_oracle.py     # JAX oracle -> oracle.npz
$PY export_n0c.py         # embedding + zcrms goldens
$PY export_n3b.py         # attention goldens
$PY export_n4.py          # hadamard goldens
$PY export_n5.py          # all engine weights + traces
cd ..
```

## Build and verify

```sh
./verify.sh          # build + verify every stage
```

The Linux binary is written to `build/needle`.

## Running inference

```sh
./build/needle 0     # forward on the golden prompt: dumps logits/intermediates
./build/needle N     # greedy-decode N tokens -> data/gen_ids.i32

# arbitrary prompts, pre-tokenized fp32 ids, BOS-prefixed:
./build/needle N <plen> <prompt_ids.f32>
```

Positional arguments map to `argv[1] = N` (tokens to generate),
`argv[2] = plen` (prompt length), `argv[3] = prompt_ids.f32` (path). With no
prompt path the engine reads `data/trace_prompt_ids.f32`. Generation stops
early at EOS (id 1) and the EOS token is included in the output.

```sh
./scripts/test_prompt2.sh   # end-to-end test on a second prompt (Tokyo)
```

Decoding uses a KV-cached single-position path (`decode_step`) with per-layer
K/V caches and per-site engram caches. One measurement on the author's own
machine gave roughly 50 ms per token at a context of about 100 positions;
treat that as a single unrepresentative data point, not a benchmark.

## Bare-metal (QEMU)

The same engine builds as a bare-metal ELF (`build/needle.elf`) using
semihosting file I/O (`engine/sys_bare.inc`, `engine/boot_bare.S`,
`engine/needle.ld`):

```sh
make -f engine/Makefile needle-bare
make -f engine/Makefile run-bare     # qemu-system-aarch64 -M virt -cpu cortex-a57 ...
```

It boots on `-M virt`, loads the fp32 weights through ARM semihosting, decodes
32 tokens, writes `data/gen_ids.i32` back to the host, and exits. All 32
tokens matched the JAX oracle, in about 90 s under QEMU's TCG software
emulation on the author's machine.

`-cpu cortex-a57` (or any 64-bit CPU) is required: the virt machine's default
CPU is 32-bit and the ELF loader rejects the image. `verify.sh` runs this
stage automatically when `qemu-system-aarch64` is installed.

Two gotchas are encoded in the boot stub. CPACR_EL1.FPEN must be set, because
QEMU boots with floating point trapped. And all engine code must live in
`.text`: an include that leaves the assembler in `.rodata` misaligns
functions, and the linker silently truncates misaligned `bl` targets.

## Limitations

- Prompts are read as pre-tokenized fp32 ids. There is no tokenizer in the
  assembly; sentencepiece runs in the reference Python environment.
- Context is capped at TMAX=256 positions (RoPE tables plus KV caches). The
  golden prompt is 99 tokens, leaving about 157 tokens of generation.
- Compute is fp32 throughout, while the reference model is bf16. fp32 matches
  it to about 1e-6 relative, well within argmax tolerance.

## Reference runtime

The JAX reference comes from the `needle` package and runs on CPU with the
safetensors checkpoint at `checkpoints/needle3.safetensors`. See the model
card for its command-line interface.

## License

MIT, see [LICENSE](LICENSE). Needle 3 weights are downloaded separately and
are subject to their own license (see the
[model card](https://huggingface.co/Cactus-Compute/needle3)).

---

## Related book

**[The Plan 9 and 9front Book](https://leanpub.com/the-plan-9-and-9front-book)** by Andrew White: using the system and developing native applications on Plan 9 and 9front, from install and namespaces to rio, acme, and building native apps.

Read the free sample and details on [Leanpub](https://leanpub.com/the-plan-9-and-9front-book). Launch coupon link ($15): https://leanpub.com/the-plan-9-and-9front-book/c/P915
