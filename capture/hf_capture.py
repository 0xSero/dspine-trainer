"""Capture target hidden-state shards directly with Hugging Face Transformers.

Writes one `.safetensors` shard per tokenized sequence in `--data` (as produced by
`python -m dspine_trainer.prep`), matching the schema in `capture/README.md`:
  - `input_ids`: `[T]` int32
  - `hidden_states`: `[T, len(target_layer_ids) * hidden_size]` bfloat16
  - `target_last_hidden_states`: `[T, hidden_size]` bfloat16 (post final RMSNorm)

Follows SpecForge's `extract_context_feature` convention: in Hugging Face `output_hidden_states=True`,
`hidden_states[0]` is the embedding output and `hidden_states[layer_id + 1]` is the output of decoder
layer `layer_id`.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

from dspine_trainer.common import load_config


def extract_shard_tensors(
    input_ids: torch.Tensor,
    all_hidden_states: tuple[torch.Tensor, ...],
    target_layer_ids: list[int],
) -> dict[str, torch.Tensor]:
    """Pack a single batch-1 forward pass into the dspine-trainer shard schema."""
    if input_ids.ndim == 2:
        if input_ids.shape[0] != 1:
            raise ValueError(f"expected batch size 1, got {tuple(input_ids.shape)}")
        ids_1d = input_ids[0]
    else:
        ids_1d = input_ids
    taps = [all_hidden_states[layer_id + 1][0].detach().to("cpu", dtype=torch.bfloat16) for layer_id in target_layer_ids]
    last_hidden = all_hidden_states[-1][0].detach().to("cpu", dtype=torch.bfloat16)
    return {
        "input_ids": ids_1d.detach().to("cpu", dtype=torch.int32).contiguous(),
        "hidden_states": torch.cat(taps, dim=-1).contiguous(),
        "target_last_hidden_states": last_hidden.contiguous(),
    }


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--config", required=True, help="target/drafter config JSON (e.g. configs/qwen3-4b.json)")
    a.add_argument("--data", required=True, help="tokenized JSONL from dspine_trainer.prep")
    a.add_argument("--out", required=True, help="output directory for .safetensors shards")
    a.add_argument("--offset-file", default="", help="optional line-offset resume file")
    a.add_argument("--model-path", default="", help="optional local model directory override for target.repo")
    a.add_argument("--tokens", type=int, default=8_000_000, help="stop after capturing this many tokens")
    a.add_argument("--max-seqs", type=int, default=0, help="optional cap on sequences captured (0 = unlimited)")
    a.add_argument("--device", default="cuda")
    a.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16"))
    args = a.parse_args()

    cfg = load_config(args.config)
    layer_ids = list(cfg["draft"]["dflash_config"]["target_layer_ids"])
    hidden_size = int(cfg["draft"]["hidden_size"])
    torch_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16

    repo = args.model_path or cfg["target"]["repo"]
    load_kwargs = {"dtype": torch_dtype}
    if not os.path.isdir(repo) and cfg["target"].get("revision"):
        load_kwargs["revision"] = cfg["target"]["revision"]

    print(f"loading target {repo} ({args.dtype}) on {args.device}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(repo, **load_kwargs).to(args.device).eval()
    backbone = getattr(model, "model", model)

    os.makedirs(args.out, exist_ok=True)
    start = int(open(args.offset_file).read()) if args.offset_file and os.path.exists(args.offset_file) else 0
    boot = int(time.time())
    done = tokens = 0
    started = time.time()

    with open(args.data) as f, torch.inference_mode():
        for i, line in enumerate(f):
            if i < start:
                continue
            ids_list = json.loads(line)["tokens"]
            if not ids_list:
                continue
            ids = torch.tensor([ids_list], dtype=torch.long, device=args.device)
            out = backbone(input_ids=ids, use_cache=False, output_hidden_states=True)
            shard = extract_shard_tensors(ids, out.hidden_states, layer_ids)
            assert shard["hidden_states"].shape == (len(ids_list), len(layer_ids) * hidden_size)
            assert shard["target_last_hidden_states"].shape == (len(ids_list), hidden_size)
            tmp = os.path.join(args.out, f".tmp-{os.getpid()}.safetensors")
            dst = os.path.join(args.out, f"cap-{boot}-{i:09d}.safetensors")
            save_file(shard, tmp)
            os.replace(tmp, dst)

            done += 1
            tokens += len(ids_list)
            if args.offset_file:
                os.makedirs(os.path.dirname(os.path.abspath(args.offset_file)), exist_ok=True)
                with open(args.offset_file + ".tmp", "w") as o:
                    o.write(str(i + 1))
                os.replace(args.offset_file + ".tmp", args.offset_file)
            if done % 10 == 0 or done == 1:
                elapsed = max(time.time() - started, 1e-6)
                print(f"{done} sequences, {tokens} tokens, {tokens / elapsed:.0f} tok/s", flush=True)
            if tokens >= args.tokens or (args.max_seqs > 0 and done >= args.max_seqs):
                break
    print(f"done: {done} sequences, {tokens} tokens -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
