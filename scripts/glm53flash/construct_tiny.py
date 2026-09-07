#!/usr/bin/env python3
"""Construct a tiny Glm5Next on 1 GPU. No checkpoint load, no forward."""

from __future__ import annotations

import os

os.environ.setdefault("SGLANG_GLM53_LANGUAGE_ONLY", "1")
os.environ.setdefault("SGLANG_GLM53_DENSE_MLA", "1")

import torch

from sglang.srt.configs.glm5_next import Glm5NextConfig, Glm5NextTextConfig
from sglang.srt.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler


def main():
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "35621")
    torch.cuda.set_device(0)
    init_distributed_environment(
        world_size=1,
        rank=0,
        distributed_init_method="tcp://127.0.0.1:35621",
        local_rank=0,
        backend="nccl",
    )
    initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    args = ServerArgs(model_path="dummy", disable_cuda_graph=True)
    set_global_server_args_for_scheduler(args)
    import sglang.srt.layers.dp_attention as dpa

    dpa._ATTN_DP_SIZE = 1
    dpa._LOCAL_ATTN_DP_SIZE = 1
    dpa._ATTN_DP_RANK = 0
    dpa._LOCAL_ATTN_DP_RANK = 0
    dpa._ENABLE_DP_ATTENTION_FLAG = False

    text = Glm5NextTextConfig(
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=8,
        vocab_size=1024,
        first_k_dense_replace=1,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        q_lora_rank=64,
        kv_lora_rank=32,
        qk_nope_head_dim=32,
        qk_rope_head_dim=0,
        v_head_dim=32,
        index_topk=16,
        index_n_heads=4,
        index_head_dim=32,
        mla_use_nope=True,
        linear_head_dim=32,
        linear_num_heads=8,
        linear_conv_kernel_dim=4,
        linear_lower_bound=-5.0,
        mhc=False,
        hc_mult=4,
        eos_token_id=[1, 2, 3],
    )
    cfg = Glm5NextConfig(text_config=text, vision_config=None, language_only=True)
    model = Glm5NextForConditionalGeneration(cfg, quant_config=None)
    nparam = sum(p.numel() for p in model.parameters())
    names = [n for n, _ in model.named_parameters()]
    print("constructed", type(model).__name__, "params", nparam, "tensors", len(names))
    print("sample", names[:12])
    print("language_only", model.language_only, "visual", model.visual)
    print("use_dsa", model.use_dsa)
    print("PASS construct")


if __name__ == "__main__":
    main()
