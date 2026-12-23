"""Rank-local Kimi prefill under routed expert DWDP."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.layers.layer_boundary import layout
from sglang.srt.layers.moe.dwdp import dwdp_manager
from sglang.srt.models import kimi_k3 as k3
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestKimiExpertDwdp(CustomTestCase):
    def test_collect_layers_from_wrapped_and_plain_decoders(self):
        expert = nn.Linear(1, 1)
        decoder = nn.Module()
        decoder.layers = nn.ModuleList([nn.Identity(), nn.Sequential(expert)])
        lm = nn.Module()
        lm.model = decoder
        wrapper = nn.Module()
        wrapper.language_model = lm
        with patch.object(dwdp_manager, "FusedMoE", nn.Linear):
            for model in (decoder, lm, wrapper):
                self.assertEqual(
                    dwdp_manager.DwdpManager._collect_moe_layers(model), [(1, expert)]
                )

    def test_rank_local_experts_do_not_sum_unrelated_rows(self):
        parallel = SimpleNamespace(
            dwdp_size=8,
            shared_experts_tp_size=None,
            enable_dense_mlp_attn_tp=False,
            attn_cp_size=1,
        )
        owner = SimpleNamespace(
            use_latent_moe=True,
            _latent_dwdp=False,
            tp_size=8,
            moe_a2a_backend=SimpleNamespace(is_none=lambda: True),
        )
        config = SimpleNamespace(attn_res_block_size=4)
        with (
            patch.object(k3, "get_parallel", return_value=parallel),
            patch.object(k3, "is_dp_attention_enabled", return_value=True),
            patch.object(k3, "_uses_ep_a2a", return_value=False),
            patch.object(k3, "_is_moe_layer", return_value=True),
            patch.object(k3, "_uses_latent_moe", return_value=True),
        ):
            self.assertEqual(k3._dense_mlp_parallel_group(), "attn_tp")
            self.assertTrue(k3._replicates_shared_experts())
            self.assertTrue(k3._latent_moe_writes_stream(config, 1))
            k3.KimiK3MoE._merge_front_weights(owner)
            needs_reduce = k3.KimiK3MoE._routed_needs_reduce.func
            self.assertFalse(needs_reduce(owner))
            parallel.dwdp_size = 1
            self.assertEqual(k3._dense_mlp_parallel_group(), "tp")
            self.assertFalse(k3._replicates_shared_experts())
            self.assertFalse(k3._latent_moe_writes_stream(config, 1))
            self.assertTrue(needs_reduce(owner))

    def test_dwdp_uses_local_token_count(self):
        parallel = SimpleNamespace(dwdp_size=16)
        batch = SimpleNamespace(input_ids=torch.arange(2), global_dp_buffer_len=0)
        with (
            patch.object(layout, "get_parallel", return_value=parallel),
            patch.object(layout, "is_dp_attention_enabled", return_value=True),
        ):
            self.assertTrue(layout._ffn_has_tokens(batch))
            batch.input_ids = torch.arange(0)
            batch.global_dp_buffer_len = 8
            self.assertFalse(layout._ffn_has_tokens(batch))
            parallel.dwdp_size = 1
            self.assertTrue(layout._ffn_has_tokens(batch))


if __name__ == "__main__":
    unittest.main()
