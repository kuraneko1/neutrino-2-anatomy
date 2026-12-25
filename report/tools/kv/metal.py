"""Inspect the selected Apple AIR kernels in a local metallib with llvmlite."""

import re
import sys
from pathlib import Path

import llvmlite.binding as llvm


def kernels():
    b = Path(sys.argv[1]).read_bytes()
    for m in re.finditer(b"BC\xc0\xde", b):
        j = m.start()
        if b[j - 20 : j - 16] != b"\xde\xc0\x17\x0b":
            continue
        code = b[j : j + int.from_bytes(b[j - 8 : j - 4], "little")]
        if not any(
            x in code
            for x in [
                b"fv51_kv_seal_blk",
                b"fv51_attn_splitk_k3v2P",
                b"fv51_attn_splitk_k2v2P",
                b"fv51_attn_splitk_k4v3P",
                b"fv51_kv_qkv_prep_tiered",
                b"fv51_attn_splitk_k4v2P",
            ]
        ):
            continue
        ir = str(llvm.parse_bitcode(code))
        yield ir.split('"')[1], ir


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("metal.py PATH_TO_METALLIB [KERNEL_SUBSTRING]")
    for name, ir in kernels():
        if len(sys.argv) > 2 and sys.argv[2] in name:
            print(ir)
        else:
            print(name, len(ir), file=sys.stderr)
