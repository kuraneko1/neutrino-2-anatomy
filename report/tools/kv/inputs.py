"""Identify the original layer-0 experiment inputs without loading the model."""

import hashlib
import sys
from pathlib import Path

REVISION = "e87d1b65e4c7826f1b94d3e6a7d904edee421da0"
DIGESTS = {
    "README.md": "7d93704fec8e99d0088398d9140e0ac7926fce7aeab721004b6dd1e7f10681e2",
    "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
}


def check_inputs(weights):
    # Preserve symlinks into the Hugging Face blob cache. The companion
    # files are neighbors of the link, not of its target.
    checkpoint = Path(weights).expanduser().absolute()
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Set N2_WEIGHTS to the server file. Missing {checkpoint}"
        )
    for name, expected in DIGESTS.items():
        path = checkpoint.with_name(name)
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(
                f"Missing or different {path}. Use FermionResearch/Neutrino-2 "
                f"at {REVISION} for the published probe."
            )
    return checkpoint


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 tools/kv/inputs.py PATH_TO_WEIGHTS")
    check_inputs(sys.argv[1])
    print("README.md and tokenizer.json match the layer-0 probe.")
