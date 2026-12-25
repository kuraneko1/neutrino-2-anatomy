"""Opt-in GPU regression test for the integrated CUDA headers and patched codec."""

import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import torch
from fermion_kv import pack


CAPACITY = 1024
LAYER = 17
WRAPPER = r"""
#include "fermion_kv_attn.cuh"

extern "C" size_t bank_bytes(int d, int heads, int capacity, int bits, int hold) {
    return fermion_kv::bytes(d, heads, capacity, bits, hold);
}

extern "C" int expand(unsigned char * bank, const float * x, const int64_t * pos, half * view,
                      int heads, int n, int rows, int streams, int d, int bits, int hold, int sqrt_whiten,
                      cudaStream_t stream) {
    const size_t stride = bank_bytes(d, heads, rows, bits, hold);
    fermion_kv::Args a{bank, stride, x, pos, view, heads, n, rows, rows, streams, 17, hold, sqrt_whiten};
    fermion_kv::launch(a, d, bits, stream);
    return cudaGetLastError();
}

extern "C" int fused(unsigned char * k, unsigned char * v, const float * q, const float * kc,
                     const float * vc, const int64_t * pos, float * out, float * scratch,
                     int hq, int hkv, int n, int rows, int streams, int d, int kb, int vb, int hold, int sqw,
                     int splits, cudaStream_t stream) {
    const size_t ks = bank_bytes(d, hkv, rows, kb, hold);
    const size_t vs = bank_bytes(d, hkv, rows, vb, hold);
    fermion_kv::append_and_attend(k, ks, v, vs, q, kc, vc, pos, out, scratch, nullptr,
        hq, hkv, n, rows, streams, d, kb, vb, 17, hold, splits, 1.f / sqrtf(float(d)), 0.f, sqw, stream);
    return cudaGetLastError();
}
"""


def build(directory):
    patch = Path(__file__).resolve().parents[1] / "llama.cpp.patch"
    subprocess.run([
        "git", "apply",
        "--include=ggml/include/fermion_kv.h",
        "--include=ggml/src/ggml-cuda/fermion_kv.cuh",
        "--include=ggml/src/ggml-cuda/fermion_kv_attn.cuh",
        str(patch),
    ], cwd=directory, check=True)
    src = directory / "test.cu"
    src.write_text(WRAPPER)
    so = src.with_suffix(".so")
    subprocess.run([
        "nvcc", "-std=c++17", "--use_fast_math", "-O3", "--shared", "-Xcompiler=-fPIC",
        "-arch=sm_%d%d" % torch.cuda.get_device_capability(),
        "-I" + str(directory / "ggml/include"),
        "-I" + str(directory / "ggml/src/ggml-cuda"), str(src), "-o", str(so),
    ], check=True)
    lib = ct.CDLL(str(so))
    ptr, num = ct.c_void_p, ct.c_int
    lib.bank_bytes.argtypes = [num] * 5
    lib.bank_bytes.restype = ct.c_size_t
    lib.expand.argtypes = [ptr] * 4 + [num] * 8 + [ptr]
    lib.fused.argtypes = [ptr] * 8 + [num] * 11 + [ptr]
    return lib


def check_case(lib, pack, heads, d, bits, hold, sqw):
    ns = 2
    stride = lib.bank_bytes(d, heads, CAPACITY, bits, hold)
    banks = torch.zeros(2, ns, stride, dtype=torch.uint8, device="cuda")
    views = torch.empty(2, ns, CAPACITY, heads, d, dtype=torch.float16, device="cuda")
    data = torch.randn(2, ns, CAPACITY, heads, d, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream

    def step(start, n, splits=0):
        pos = (torch.arange(ns, device="cuda", dtype=torch.int64)[:, None] * CAPACITY
               + torch.arange(n, device="cuda", dtype=torch.int64)[None, :] + start).reshape(-1)
        cur = data[:, :, start:start + n].contiguous()
        args = (heads, n, CAPACITY, ns, d, bits, hold, sqw)
        if splits:
            shadow = banks.clone()
            q = torch.randn(ns, n, heads, d, device="cuda")
            out = torch.empty_like(q)
            scratch = torch.empty(ns, n, heads, splits, d + 2, device="cuda")
            tensors = (shadow[0], shadow[1], q, cur[0], cur[1], pos, out, scratch)
            rc = lib.fused(*(t.data_ptr() for t in tensors), heads, heads, n, CAPACITY, ns, d, bits, bits, hold, sqw, splits, stream)
            if rc:
                raise RuntimeError(f"fused launch failed: {rc}")
        for b, x, view in zip(banks, cur, views):
            rc = lib.expand(b.data_ptr(), x.data_ptr(), pos.data_ptr(), view.data_ptr(), *args, stream)
            if rc:
                raise RuntimeError(f"materialize launch failed: {rc}")
            if n:
                torch.testing.assert_close(view[:, start:start + n], x.clamp(-65504, 65504).half(),
                                           rtol=0, atol=0, equal_nan=True)
                assert not view[:, start + n:].count_nonzero()
        if splits:
            assert torch.equal(banks, shadow)
            for iq in range(n):
                k, v = views[:, :, :start + iq + 1].float()
                scores = torch.einsum("shd,sthd->sht", q[:, iq], k) / d**0.5
                probs = scores.masked_fill(~scores.isfinite(), -torch.inf).softmax(-1)
                gold = torch.einsum("sht,sthd->shd", probs.nan_to_num(), v)
                torch.testing.assert_close(out[:, iq], gold, rtol=0.003, atol=0.001)

    step(0, 0, 2)
    assert not banks.count_nonzero()
    boundary = 4 + 128 + hold
    step(0, boundary - 1)
    step(boundary - 1, 1, 1)
    step(boundary - 2, 1, 2)
    assert torch.equal(views[:, :, :boundary - 1], data[:, :, :boundary - 1].half())
    step(boundary - 1, min(hold + 1, 16), 2)
    step(boundary, 800 - boundary)
    step(800, 1, 2)
    stop = 4 + ((800 - 4 - hold) // 128) * 128
    for x, view in zip(data, views):
        ref = pack(x[:, 4:stop].transpose(1, 2), bits, layer=LAYER, alpha=0.5 if sqw else 1.0)
        gold = ref.unpack().transpose(1, 2)
        delta = (view[:, 4:stop].float() - gold).norm() / gold.norm()
        assert torch.isfinite(view).all() and float(delta) < 0.01, delta
    step(88, 2, 2)  # repair an evicted partial block
    data[:, :, :400].sign_().mul_(65520)
    step(0, 400)
    step(400, 1)
    assert torch.isfinite(views).all()
    data[0, :, 0, :, 0] = torch.nan
    step(0, 4, 2)
    assert torch.isnan(views[0, :, 0, :, 0]).all()
    print("PASS", heads, d, bits, hold, sqw)


def check_asymmetric_gqa_and_long_rollback(lib):
    # Regression 1: long rollback 800 -> 150 -> 151 -> 196 must NOT double-quantize block 0
    # Regression 2: asymmetric K4/V2 & K3/V2 with GQA (hq=16, hkv=8, d=128, hold=64)
    hq, hkv, d, hold, ns = 16, 8, 128, 64, 2
    stream = torch.cuda.current_stream().cuda_stream
    for kb, vb in ((4, 2), (3, 2)):
        ks = lib.bank_bytes(d, hkv, CAPACITY, kb, hold)
        vs = lib.bank_bytes(d, hkv, CAPACITY, vb, hold)
        kb_buf = torch.zeros(ns, ks, dtype=torch.uint8, device="cuda")
        vb_buf = torch.zeros(ns, vs, dtype=torch.uint8, device="cuda")
        kv_view = torch.empty(ns, CAPACITY, hkv, d, dtype=torch.float16, device="cuda")
        vv_view = torch.empty(ns, CAPACITY, hkv, d, dtype=torch.float16, device="cuda")
        kd = torch.randn(ns, CAPACITY, hkv, d, device="cuda")
        vd = torch.randn(ns, CAPACITY, hkv, d, device="cuda")

        def mkpos(start, n):
            return (torch.arange(ns, device="cuda", dtype=torch.int64)[:, None] * CAPACITY
                    + torch.arange(n, device="cuda", dtype=torch.int64)[None, :] + start).reshape(-1)

        def run_exp(start, n):
            pos = mkpos(start, n)
            kc, vc = kd[:, start:start + n].contiguous(), vd[:, start:start + n].contiguous()
            assert lib.expand(kb_buf.data_ptr(), kc.data_ptr(), pos.data_ptr(), kv_view.data_ptr(),
                              hkv, n, CAPACITY, ns, d, kb, hold, 0, stream) == 0
            assert lib.expand(vb_buf.data_ptr(), vc.data_ptr(), pos.data_ptr(), vv_view.data_ptr(),
                              hkv, n, CAPACITY, ns, d, vb, hold, 0, stream) == 0

        # Long rollback sequence from Audit 2: 0->800, save sealed block 0 bytes, rewind to 150, +1, +1, grow to 200
        run_exp(0, 800)
        hdr_off = 16 + (4 + 128 + 2 * hold) * hkv * d * 2
        blk0_k_stride = (4 * d + 2 * 128 + (128 * d * kb) // 8) * hkv
        blk0_orig = kb_buf[:, hdr_off:hdr_off + blk0_k_stride].clone()
        run_exp(150, 1)
        run_exp(151, 1)
        run_exp(152, 48)  # reaches 200 (> 196 seal boundary)
        assert torch.equal(kb_buf[:, hdr_off:hdr_off + blk0_k_stride], blk0_orig), "Block 0 double-quantized after long rollback!"

        # GQA fused attention parity at position 200 (n=2, splits=2)
        ks_sh, vs_sh = kb_buf.clone(), vb_buf.clone()
        n, splits = 2, 2
        pos = mkpos(200, n)
        kc, vc = kd[:, 200:200 + n].contiguous(), vd[:, 200:200 + n].contiguous()
        q = torch.randn(ns, n, hq, d, device="cuda")
        out = torch.empty_like(q)
        scratch = torch.empty(ns, n, hq, splits, d + 2, device="cuda")
        assert lib.fused(ks_sh.data_ptr(), vs_sh.data_ptr(), q.data_ptr(), kc.data_ptr(), vc.data_ptr(),
                         pos.data_ptr(), out.data_ptr(), scratch.data_ptr(),
                         hq, hkv, n, CAPACITY, ns, d, kb, vb, hold, 0, splits, stream) == 0
        run_exp(200, n)
        assert torch.equal(kb_buf, ks_sh) and torch.equal(vb_buf, vs_sh)
        for iq in range(n):
            k_ref = kv_view[:, :200 + iq + 1].float().repeat_interleave(hq // hkv, dim=2)
            v_ref = vv_view[:, :200 + iq + 1].float().repeat_interleave(hq // hkv, dim=2)
            scores = torch.einsum("shd,sthd->sht", q[:, iq], k_ref) / d**0.5
            probs = scores.softmax(-1)
            gold = torch.einsum("sht,sthd->shd", probs, v_ref)
            torch.testing.assert_close(out[:, iq], gold, rtol=0.003, atol=0.001)
        print(f"PASS GQA+long-rollback K{kb}/V{vb} hq={hq} hkv={hkv}")


def main():
    torch.manual_seed(4070)
    torch.backends.cuda.matmul.allow_tf32 = False
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        lib = build(directory)
        for heads, d, hold in [(3, 64, 8), (8, 128, 64), (1, 256, 128)]:
            for bits in (2, 3, 4):
                for sqw in (0, 1):
                    check_case(lib, pack, heads, d, bits, hold, sqw)
        check_asymmetric_gqa_and_long_rollback(lib)


if __name__ == "__main__":
    main()
