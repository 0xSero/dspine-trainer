"""Shared helpers: config, target weights, shards and the DSpine model."""
import glob
import json
import os
import zlib

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer


def load_config(path):
    with open(path) as f:
        return json.load(f)


def tokenizer(cfg):
    t = cfg["target"]
    if os.path.isdir(t["repo"]):
        return AutoTokenizer.from_pretrained(t["repo"])
    return AutoTokenizer.from_pretrained(t["repo"], revision=t.get("revision"))


def _resolve_marker(tok, marker):
    """Resolve a role marker (single special token or multi-token string/list) to a non-empty tuple of token ids."""
    if isinstance(marker, list):
        ids = []
        for piece in marker:
            ids.extend(_resolve_marker(tok, piece))
        if not ids:
            raise ValueError(f"empty token marker: {marker!r}")
        return tuple(ids)
    single = tok.convert_tokens_to_ids(marker)
    if isinstance(single, int) and single >= 0:
        return (single,)
    encoded = tok.encode(marker, add_special_tokens=False)
    if not encoded:
        raise ValueError(f"token marker produced no ids in the target tokenizer: {marker!r}")
    return tuple(int(i) for i in encoded)


def token_ids(cfg):
    """Return (assistant id or tuple of ids, set of ids that end an assistant span)."""
    tok = tokenizer(cfg)
    assistant_seq = _resolve_marker(tok, cfg["tokens"]["assistant"])
    assistant = assistant_seq[0] if len(assistant_seq) == 1 else assistant_seq
    ends = set()
    missing = []
    for t in cfg["tokens"]["end_of_assistant"]:
        tid = tok.convert_tokens_to_ids(t)
        if tid is None or (isinstance(tid, int) and tid < 0):
            missing.append(t)
        else:
            ends.add(int(tid))
    if missing:
        raise ValueError(f"tokens not found in the target tokenizer: {missing}")
    return assistant, ends


def supervised_mask(tokens, assistant, ends):
    """1 for tokens inside assistant turns, 0 elsewhere. Assistant role-marker tokens are not supervised.

    `assistant` may be either a single token id (int) or a multi-token sequence (tuple/list of ints, e.g. ChatML
    `<|im_start|>assistant\\n`).
    """
    seq = (assistant,) if isinstance(assistant, int) else tuple(assistant)
    k = len(seq)
    n = len(tokens)
    mask, on, i = [], False, 0
    while i < n:
        if k > 0 and i + k <= n and tuple(tokens[i : i + k]) == seq:
            on = True
            mask.extend([0] * k)
            i += k
            continue
        if tokens[i] in ends:
            on = False
        mask.append(1 if on else 0)
        i += 1
    return mask


def draft_model(cfg, device, dtype=torch.bfloat16):
    from specforge.modeling.draft.dspine import DSpineDraftModel

    values = {k: v for k, v in cfg["draft"].items() if k != "architectures"}
    config = AutoConfig.for_model(**values)
    config.architectures = ["DSpineDraftModel"]
    return DSpineDraftModel(config).to(device, dtype=dtype)


def _resolve_file(target, filename):
    repo = target["repo"]
    if os.path.isdir(repo):
        path = os.path.join(repo, filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        return path
    return hf_hub_download(repo, filename, revision=target.get("revision"))


def target_tensor(cfg, key):
    t = cfg["target"]
    try:
        index = _resolve_file(t, "model.safetensors.index.json")
        with open(index) as f:
            weight_map = json.load(f)["weight_map"]
        shard = _resolve_file(t, weight_map[key])
    except Exception:
        shard = _resolve_file(t, "model.safetensors")
    with safe_open(shard, "pt") as f:
        return f.get_tensor(key)


def target_modules(cfg, device, dtype=torch.bfloat16):
    """The target's lm_head and token embeddings. Both stay frozen."""
    lm = target_tensor(cfg, cfg["target"]["lm_head"])
    em = target_tensor(cfg, cfg["target"]["embed_tokens"])
    head = torch.nn.Linear(lm.shape[1], lm.shape[0], bias=False).to(device, dtype=dtype)
    head.weight.data.copy_(lm.to(device, dtype=dtype))
    embed = torch.nn.Embedding(em.shape[0], em.shape[1]).to(device, dtype=dtype)
    embed.weight.data.copy_(em.to(device, dtype=dtype))
    return head, embed


def online_model(cfg, draft, head, embed, anchors):
    from specforge.algorithms.dspine.model import OnlineDSpineModel

    return OnlineDSpineModel(
        draft_model=draft,
        target_lm_head=head,
        target_embed_tokens=embed,
        mask_token_id=cfg["draft"]["dflash_config"]["mask_token_id"],
        block_size=cfg["block_size"],
        attention_backend="sdpa",
        num_anchors=anchors,
        objective_chunk_blocks=16,
        warmup_ratio=0.04,
    )


def shard_files(data):
    return sorted(glob.glob(os.path.join(data, "**", "*.safetensors"), recursive=True))


def is_heldout(path, every):
    """Stable split by file name, so adding shards never moves an existing one across the split."""
    return every > 0 and zlib.crc32(os.path.basename(path).encode()) % every == 0


def load_shard(path, assistant, ends):
    t = load_file(path)
    ids = t["input_ids"].long()
    mask = t.get("loss_mask")
    if mask is None:
        mask = torch.tensor(supervised_mask(ids.tolist(), assistant, ends))
    return ids, t["hidden_states"], t["target_last_hidden_states"], mask.float()
