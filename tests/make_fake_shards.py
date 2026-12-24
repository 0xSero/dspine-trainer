"""Write small random shards, to check the training loop without a capture server."""
import argparse
import json
import os
import random

import torch
from safetensors.torch import save_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", help="output directory for synthetic shards")
    p.add_argument("count", nargs="?", type=int, default=40, help="number of shards to write")
    p.add_argument("--config", default="", help="optional config JSON; defaults to GLM-5.3-Flash geometry")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)
        draft = cfg["draft"]
        vocab = int(draft["vocab_size"])
        hidden = int(draft["hidden_size"])
        n_taps = len(draft["dflash_config"]["target_layer_ids"])
        from dspine_trainer.common import token_ids

        assistant, _ = token_ids(cfg)
        marker = [assistant] if isinstance(assistant, int) else list(assistant)
        max_id = min(vocab - 1, max(1000, min(marker) - 1))
    else:
        hidden, n_taps, max_id, marker = 4096, 5, 154000, [154828]

    os.makedirs(args.out, exist_ok=True)
    for i in range(args.count):
        T = rng.randint(300, 900)
        ids = torch.randint(0, max_id, (T,), dtype=torch.int32)
        ids[20 : 20 + len(marker)] = torch.tensor(marker, dtype=torch.int32)
        save_file(
            {
                "input_ids": ids,
                "hidden_states": torch.randn(T, n_taps * hidden, dtype=torch.bfloat16),
                "target_last_hidden_states": torch.randn(T, hidden, dtype=torch.bfloat16),
            },
            f"{args.out}/shard-{i:06d}.safetensors",
        )


if __name__ == "__main__":
    main()
