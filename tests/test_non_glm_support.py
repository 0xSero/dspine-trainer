"""Unit tests for multi-target config validation, ChatML role masking, weight loading, and HF shard capture."""
from __future__ import annotations

import glob
import json
import os
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from capture.hf_capture import extract_shard_tensors
from dspine_trainer.common import (
    _resolve_marker,
    is_heldout,
    load_config,
    load_shard,
    supervised_mask,
    target_tensor,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _FakeTokenizer:
    def __init__(self, specials: dict[str, int], encoded: dict[str, list[int]]):
        self._specials = specials
        self._encoded = encoded

    def convert_tokens_to_ids(self, token: str):
        return self._specials.get(token)

    def encode(self, text: str, add_special_tokens: bool = False):
        return list(self._encoded.get(text, []))


class TestNonGlmSupport(unittest.TestCase):
    def test_all_configs_match_dspine_invariants(self):
        configs = sorted(glob.glob(os.path.join(REPO_ROOT, "configs", "*.json")))
        self.assertGreaterEqual(len(configs), 2)
        for path in configs:
            cfg = load_config(path)
            with self.subTest(config=os.path.basename(path)):
                self.assertIn("target", cfg)
                self.assertIn("tokens", cfg)
                self.assertIn("draft", cfg)
                d = cfg["draft"]
                df = d["dflash_config"]
                ds = d["dspine_config"]
                self.assertEqual(cfg["block_size"], d["block_size"])
                self.assertEqual(len(df["target_layer_ids"]), d["num_hidden_layers"])
                self.assertEqual(df["target_layer_ids"], sorted(set(df["target_layer_ids"])))
                for lid in df["target_layer_ids"]:
                    self.assertGreaterEqual(lid, 0)
                    self.assertLess(lid, d["num_target_layers"])
                self.assertGreaterEqual(df["mask_token_id"], 0)
                self.assertLess(df["mask_token_id"], d["vocab_size"])
                self.assertGreater(ds["transfer_rank"], 0)
                self.assertLessEqual(ds["transfer_rank"], min(d["hidden_size"], d["vocab_size"] - 1))
                self.assertGreater(ds["message_size"], 0)
                self.assertGreaterEqual(ds["top_k"], 1)
                self.assertLessEqual(ds["top_k"], d["vocab_size"])

    def test_supervised_mask_single_token_glm(self):
        # <|user|> u1 u2 <|assistant|> a1 a2 <|user|> u3 <|assistant|> a3 <|endoftext|>
        tokens = [10, 1, 2, 20, 3, 4, 10, 5, 20, 6, 99]
        mask = supervised_mask(tokens, 20, {10, 99})
        self.assertEqual(mask, [0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0])

    def test_supervised_mask_multitoken_chatml_qwen3(self):
        # ChatML: <|im_start|> (151644), assistant (77091), \n (198), <|im_end|> (151645)
        assistant = (151644, 77091, 198)
        ends = {151645, 151643}
        tokens = [
            151644, 872, 198, 42, 43, 151645, 198,             # user turn
            151644, 77091, 198, 100, 101, 102, 151645, 198,    # assistant turn 1
            151644, 872, 198, 44, 151645, 198,                 # user turn 2
            151644, 77091, 198, 200, 151645,                   # assistant turn 2
        ]
        mask = supervised_mask(tokens, assistant, ends)
        expected = [
            0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 1, 1, 1, 0, 0,
            0, 0, 0, 0, 0, 0,
            0, 0, 0, 1, 0,
        ]
        self.assertEqual(mask, expected)

    def test_resolve_marker_single_and_multitoken(self):
        tok = _FakeTokenizer(
            specials={"<|assistant|>": 154828},
            encoded={"<|im_start|>assistant\n": [151644, 77091, 198]},
        )
        self.assertEqual(_resolve_marker(tok, "<|assistant|>"), (154828,))
        self.assertEqual(_resolve_marker(tok, "<|im_start|>assistant\n"), (151644, 77091, 198))

    def test_target_tensor_local_sharded_and_single_file_tied(self):
        with tempfile.TemporaryDirectory() as td:
            # 1) Sharded checkpoint with tied embeddings (lm_head == embed_tokens)
            sharded = os.path.join(td, "sharded")
            os.makedirs(sharded)
            emb = torch.randn(32, 16, dtype=torch.bfloat16)
            save_file({"model.embed_tokens.weight": emb}, os.path.join(sharded, "model-00001-of-00001.safetensors"))
            with open(os.path.join(sharded, "model.safetensors.index.json"), "w") as f:
                json.dump({"weight_map": {"model.embed_tokens.weight": "model-00001-of-00001.safetensors"}}, f)
            cfg = {"target": {"repo": sharded, "lm_head": "model.embed_tokens.weight", "embed_tokens": "model.embed_tokens.weight"}}
            self.assertTrue(torch.equal(target_tensor(cfg, cfg["target"]["lm_head"]), emb))

            # 2) Single-file checkpoint (no index.json)
            single = os.path.join(td, "single")
            os.makedirs(single)
            save_file({"model.embed_tokens.weight": emb}, os.path.join(single, "model.safetensors"))
            cfg_single = {"target": {"repo": single, "lm_head": "model.embed_tokens.weight", "embed_tokens": "model.embed_tokens.weight"}}
            self.assertTrue(torch.equal(target_tensor(cfg_single, cfg_single["target"]["embed_tokens"]), emb))

    def test_hf_capture_shard_roundtrip(self):
        # 36 target layers -> HF output_hidden_states has 37 entries: [emb, L0, ..., L35(normed)]
        T, H = 48, 32
        layer_ids = [1, 9, 17, 25, 33]
        all_hs = tuple(torch.full((1, T, H), float(i), dtype=torch.bfloat16) for i in range(37))
        ids = torch.arange(T, dtype=torch.long).unsqueeze(0)
        ids[0, 5:8] = torch.tensor([151644, 77091, 198])
        ids[0, 20] = 151645

        shard = extract_shard_tensors(ids, all_hs, layer_ids)
        self.assertEqual(shard["input_ids"].dtype, torch.int32)
        self.assertEqual(tuple(shard["input_ids"].shape), (T,))
        self.assertEqual(shard["hidden_states"].dtype, torch.bfloat16)
        self.assertEqual(tuple(shard["hidden_states"].shape), (T, len(layer_ids) * H))
        self.assertEqual(shard["target_last_hidden_states"].dtype, torch.bfloat16)
        self.assertEqual(tuple(shard["target_last_hidden_states"].shape), (T, H))

        # Verify offset+1 alignment (SpecForge extract_context_feature convention)
        for idx, lid in enumerate(layer_ids):
            chunk = shard["hidden_states"][:, idx * H : (idx + 1) * H]
            self.assertTrue(torch.all(chunk == float(lid + 1)))
        self.assertTrue(torch.all(shard["target_last_hidden_states"] == 36.0))

        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "cap-000001.safetensors")
            save_file(shard, path)
            r_ids, r_hs, r_last, r_mask = load_shard(path, (151644, 77091, 198), {151645})
            self.assertEqual(len(r_ids), T)
            self.assertEqual(tuple(r_hs.shape), (T, len(layer_ids) * H))
            self.assertEqual(tuple(r_last.shape), (T, H))
            self.assertEqual(int(r_mask.sum().item()), 12)  # positions 8..19 inclusive
            self.assertIsInstance(is_heldout(path, 20), bool)


if __name__ == "__main__":
    unittest.main()
