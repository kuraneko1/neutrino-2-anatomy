"""CPU cross-check against the installed fermion-research codec, without GPU calls."""

import numpy as np
import torch
from n2 import DEFAULT, Weights, check, expert, states, table
from runtime import locate

locate()
from _gpu import _codec as codec
from _gpu._model import Neutrino2Config

torch.set_num_threads(2)
w = Weights(DEFAULT)
print(Neutrino2Config())
for name in ("exp_lut_i8", "vocab_lut_i8"):
    base = w.array("lut", name).copy()
    ref = codec.expand_hyb_l16_table(base)
    np.testing.assert_array_equal(table(base), ref.numpy())
    print(name, "all 65536 x 4 values match", flush=True)
data = codec.load_packed_weights(
    DEFAULT, device="cpu", memory_mode="compact", verify_chunks=True
)
print("Loaded all compact weights", flush=True)
for side in ("gu", "dn"):
    obj = data["experts_compact"][0][side]
    for rate in range(4, 9):
        ids = (obj.exp_rates == rate).nonzero().flatten()
        eid = int(ids[-1])
        start = int(obj.exp_byte_off[eid])
        n = obj.R * obj.C * rate // 32
        p = obj.packed_all.reshape(-1)[start : start + n].numpy().reshape(-1, 18 * rate)
        u = codec.unpack_trellis_tb_np(p, rate)
        np.testing.assert_array_equal(states(p, rate), u)
        ref = data["exp_cb"][torch.from_numpy(u).long()].view(obj.R, obj.C)
        ref *= obj.alpha[eid].float().clamp(min=1e-6).view(-1, 1)
        check(torch.equal(expert(w, 0, side, eid, True), ref), "rotated")
        ref = codec.rot_apply(ref, 0, side, inv=True)
        y = expert(w, 0, side, eid)
        print(
            side,
            rate,
            eid,
            y.shape,
            "max_abs_diff",
            (ref - y).abs().max().item(),
            flush=True,
        )
        torch.testing.assert_close(y, ref, atol=1e-6, rtol=1e-5)
