"""CPU check for the 910B3 decoder packing. Requires Torch, no weights or NPU."""
from pathlib import Path
import sys
import importlib.util
import torch


def check(source):
    name = "cube19core"
    spec = importlib.util.spec_from_file_location(name, source)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    generator = torch.Generator().manual_seed(1217)
    for kind, width in (("up", 256), ("qkv", 192)):
        n, k = core.geom[kind]
        weight = torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=generator)
        activation = torch.randn((16, k), generator=generator).round()
        reference = activation @ weight.float().T
        for tile in (core.tile[kind], width):
            packed = core.stripes(weight, tile)
            count = (n + tile - 1) // tile
            assert packed.is_contiguous() and packed.shape == (count, k // 32, tile, 32)
            if tile == width:
                assert count == 20 and n == count * tile
            # Read exactly what a block at offset i * tile * k would consume.
            blocks = []
            flat = packed.flatten()
            for i in range(count):
                stripe = flat.narrow(0, i * tile * k, tile * k).view(k // 32, tile, 32)
                unpacked = stripe.permute(1, 0, 2).reshape(tile, k)
                blocks.append(activation @ unpacked.float().T)
            got = torch.cat(blocks, dim=1)
            assert torch.equal(got[:, :n], reference) and not got[:, n:].any()
            print(kind, tile, count, "CPU packing and integer dot products OK")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        raise SystemExit("Supply the optional assembled stage directory")
    root = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).resolve().parents[1]
    check(root / "app/live812/c288/engine/b2_round2/v11/cube19core.py")
