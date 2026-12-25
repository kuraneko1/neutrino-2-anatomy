"""Compile the same CUDA header used by the patch and compare it with PyTorch."""

import ctypes
import subprocess
import tempfile
from pathlib import Path

import torch
from fermion_kv import pack


def main():
    patch = Path(__file__).resolve().parents[1] / "llama.cpp.patch"
    torch.manual_seed(4070)
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(
            [
                "git",
                "apply",
                "--include=ggml/include/fermion_kv.h",
                "--include=ggml/src/ggml-cuda/fermion_kv.cuh",
                str(patch),
            ],
            cwd=directory,
            check=True,
        )
        path = Path(directory) / "test.cu"
        path.write_text("""
#include "fermion_kv.cuh"
extern "C" int invoke(void *bank, const float *x, const int64_t *pos,half *view,
                      int heads,int n,int dim,int bits,void *stream){
    fermion_kv::Args a={(unsigned char *)bank,x,pos,view,heads,n,17};
    fermion_kv::launch(a,1024,dim,bits,(cudaStream_t)stream);
    return cudaGetLastError();
}
""")
        so = path.with_suffix(".so")
        arch = "sm_%d%d" % torch.cuda.get_device_capability()
        subprocess.run(
            [
                "nvcc",
                "-std=c++17",
                "--use_fast_math",
                "-O3",
                "--shared",
                "-Xcompiler=-fPIC",
                "-arch=" + arch,
                "-I" + str(path.parent / "ggml/include"),
                "-I" + str(path.parent / "ggml/src/ggml-cuda"),
                str(path),
                "-o",
                str(so),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so))
        run = lib.invoke
        run.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        run.restype = ctypes.c_int
        for heads, d in [(3, 64), (8, 128), (1, 256)]:
            for bits in [2, 3, 4]:
                size = 16 + heads * (148 * d * 2 + 8 * (4 * d + 256 + 16 * d * bits))
                bank = torch.zeros(size, device="cuda", dtype=torch.uint8)
                view = torch.empty(1024, heads, d, device="cuda", dtype=torch.float16)
                x = torch.randn(1024, heads, d, device="cuda")
                pos = torch.zeros(1, device="cuda", dtype=torch.int64)

                def step(start, end):
                    pos.fill_(start)
                    rc = run(
                        bank.data_ptr(),
                        x[start:].data_ptr(),
                        pos.data_ptr(),
                        view.data_ptr(),
                        heads,
                        end - start,
                        d,
                        bits,
                        torch.cuda.current_stream().cuda_stream,
                    )
                    if rc:
                        raise RuntimeError(rc)
                    assert torch.equal(view[start:end], x[start:end].half())
                    assert not view[end:].count_nonzero()

                # The last eight rows of this verification batch are rejected.
                step(0, 139)
                step(139, 148)
                x[140:148].normal_()
                step(140, 141)
                step(141, 600)
                step(600, 601)
                ref = pack(x[4:516].transpose(0, 1).unsqueeze(0), bits, layer=17)
                gold = ref.unpack()[0].transpose(0, 1)
                delta = (view[4:516].float() - gold).norm() / gold.norm()
                assert torch.isfinite(view).all() and float(delta) < 0.01
                assert torch.equal(view[:4], x[:4].half())
                assert torch.equal(view[516:601], x[516:601].half())
                step(0, 15)
                step(15, 16)
                assert torch.equal(view[:16], x[:16].half())
                print(heads, d, bits, float(delta))


if __name__ == "__main__":
    main()
