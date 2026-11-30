#!/bin/sh
# Second-prompt end-to-end test: different prompt text + length than the
# golden, exercising the runtime plen/path args and the EOS early-stop.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-/home/andrewh/.venvs/whistle/bin/python}

$PY reference/make_prompt2.py
PLEN=$($PY -c "import numpy as np; print(len(np.fromfile('data/prompt2_ids.f32', np.float32)))")
echo "prompt2 length: $PLEN"
./build/needle 16 "$PLEN" data/prompt2_ids.f32
$PY - <<'EOF'
import numpy as np, sys
gen = np.fromfile("data/gen_ids.i32", np.int32)
exp = np.fromfile("data/prompt2_expected.i32", np.int32)
n = min(len(gen), len(exp))
ok = (gen[:n] == exp[:n]).all() and len(gen) == len(exp)
print("prompt2:", "MATCH" if ok else "MISMATCH", f"(asm {len(gen)} vs expected {len(exp)} tokens)")
if not ok:
    print("asm:", gen.tolist())
    print("exp:", exp.tolist())
sys.exit(0 if ok else 1)
EOF
