// SPDX-License-Identifier: Apache-2.0
// Private bindings for the LMDeploy TurboMind SM70 kernels carried by 1Cat-vLLM.

#include <torch/all.h>
#include <torch/library.h>

std::vector<torch::Tensor> awq_sm70_prepare(
    torch::Tensor, torch::Tensor, torch::Tensor, int64_t, bool);
std::vector<torch::Tensor> uint4_sm70_prepare(
    torch::Tensor, torch::Tensor, torch::Tensor, int64_t, bool);
std::vector<torch::Tensor> fp8_sm70_prepare(
    torch::Tensor, torch::Tensor, int64_t, bool);
torch::Tensor awq_gemm_sm70(
    torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);
void awq_gemm_sm70_out(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    int64_t, int64_t, int64_t, bool);
std::vector<torch::Tensor> sglang_sm70_f16_prepare(torch::Tensor);
void fp8_gemm_sm70_out(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    int64_t, int64_t, int64_t, bool);
std::vector<torch::Tensor> awq_moe_build_strided_ptrs(
    torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);
void awq_moe_gemm_sm70_out(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, int64_t, int64_t, int64_t, int64_t, bool);
std::vector<torch::Tensor> sm70_f16_moe_build_strided_ptrs(
    torch::Tensor, int64_t, int64_t);
void sm70_f16_moe_gemm_sm70_out(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t,
    int64_t, int64_t, bool);
int64_t moe_permute_sort_workspace_size(int64_t, int64_t);

// Grouped W8A16 block-FP8 expert GEMMs. The weights come from fp8_prepare and
// the per-expert pointer pairs from build_ptrs, so these reuse the AWQ MoE
// strided-pointer layout with an E4M3 converter.
void fp8_moe_gemm_sm70_out(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, int64_t, int64_t, int64_t, int64_t, bool);
void fp8_moe_gemm_sm70_per_expert_dispatch_out(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, int64_t, int64_t, int64_t, int64_t, bool);
void fp8_moe_dense_stage_sm70_out(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t);
void fp8_moe_single_token_dense_stage_sm70_out(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t);
void fp8_moe_single_token_indexed_dense_stage_sm70_out(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t);
void fp8_moe_single_token_dense_w13_sm70_out(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t);
void fp8_moe_single_token_indexed_dense_w13_sm70_out(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t);
void fp8_moe_single_token_compact_dense_w13_sm70_out(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    int64_t, int64_t, int64_t, int64_t);
// Routing helpers shared with the AWQ single-token path; both are quantization
// agnostic because they only move rows and reduce, never dequantize.
void awq_moe_single_token_exact_layout_prepare(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, int64_t);
void awq_moe_single_token_weighted_reduce_out(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t,
    int64_t);

TORCH_LIBRARY(sglang_sm70_turbomind, ops) {
  ops.def(
      "awq_prepare(Tensor qweight, Tensor scales, Tensor qzeros, "
      "int group_size, bool interleave) -> Tensor[]");
  ops.impl("awq_prepare", torch::kCUDA, &awq_sm70_prepare);
  ops.def(
      "uint4_prepare(Tensor qweight, Tensor scales, Tensor qzeros, "
      "int group_size, bool interleave) -> Tensor[]");
  ops.impl("uint4_prepare", torch::kCUDA, &uint4_sm70_prepare);
  ops.def(
      "fp8_prepare(Tensor qweight, Tensor scales, int group_size, "
      "bool interleave) -> Tensor[]");
  ops.impl("fp8_prepare", torch::kCUDA, &fp8_sm70_prepare);
  ops.def("f16_prepare(Tensor weight) -> Tensor[]");
  ops.impl("f16_prepare", torch::kCUDA, &sglang_sm70_f16_prepare);
  ops.def(
      "fp8_gemm(Tensor(a!) out, Tensor input, Tensor qweight, Tensor scales, "
      "int group_size, int k_ld, int q_ld, bool gated_silu) -> ()");
  ops.impl("fp8_gemm", torch::kCUDA, &fp8_gemm_sm70_out);
  ops.def(
      "awq_gemm(Tensor input, Tensor qweight, Tensor scales, int group_size, "
      "int k_ld, int q_ld) -> Tensor");
  ops.impl("awq_gemm", torch::kCUDA, &awq_gemm_sm70);
  ops.def(
      "awq_gemm_out(Tensor(a!) out, Tensor input, Tensor qweight, "
      "Tensor scales, int group_size, int k_ld, int q_ld, "
      "bool gated_silu) -> ()");
  ops.impl("awq_gemm_out", torch::kCUDA, &awq_gemm_sm70_out);
  ops.def(
      "build_ptrs(Tensor weights, Tensor scales, int k_ld, int q_ld, "
      "int num_experts) -> Tensor[]");
  ops.impl("build_ptrs", torch::kCUDA, &awq_moe_build_strided_ptrs);
  ops.def(
      "gemm(Tensor(a!) out, Tensor sorted_input, Tensor expert_offsets, "
      "Tensor strided_ptrs_w, Tensor strided_ptrs_s, int num_experts, "
      "int k, int n, int group_size, bool gated_silu) -> ()");
  ops.impl("gemm", torch::kCUDA, &awq_moe_gemm_sm70_out);
  ops.def(
      "f16_moe_build_ptrs(Tensor weights, int k_ld, int num_experts) "
      "-> Tensor[]");
  ops.impl(
      "f16_moe_build_ptrs", torch::kCUDA,
      &sm70_f16_moe_build_strided_ptrs);
  ops.def(
      "f16_moe_gemm(Tensor(a!) out, Tensor sorted_input, "
      "Tensor expert_offsets, Tensor strided_ptrs_w, int num_experts, "
      "int k, int n, bool gated_silu) -> ()");
  ops.impl("f16_moe_gemm", torch::kCUDA, &sm70_f16_moe_gemm_sm70_out);
  ops.def(
      "moe_permute_with_scratch(Tensor input, Tensor topk_ids, "
      "Tensor token_expert_indices, Tensor? expert_map, int n_expert, "
      "int n_local_expert, int topk, Tensor(a!) permuted_input, "
      "Tensor(b!) expert_first_token_offset, Tensor(c!) inv_permuted_idx, "
      "Tensor(d!) permuted_idx, Tensor(e!) sort_workspace, "
      "Tensor(f!) permuted_experts_id, Tensor(g!) sorted_row_idx, "
      "Tensor(h!) topk_ids_for_sort) -> ()");
  ops.def(
      "moe_unpermute(Tensor permuted_hidden_states, Tensor topk_weights, "
      "Tensor inv_permuted_idx, Tensor? expert_first_token_offset, "
      "int topk, Tensor(a!) hidden_states) -> ()");
  ops.def(
      "moe_permute_sort_workspace_size(int num_expanded_rows, "
      "int n_expert) -> int");
  ops.impl(
      "moe_permute_sort_workspace_size",
      &moe_permute_sort_workspace_size);

  ops.def(
      "fp8_moe_gemm(Tensor(a!) out, Tensor sorted_input, "
      "Tensor expert_offsets, Tensor strided_ptrs_w, Tensor strided_ptrs_s, "
      "int num_experts, int k, int n, int group_size, bool gated_silu) -> ()");
  ops.impl("fp8_moe_gemm", torch::kCUDA, &fp8_moe_gemm_sm70_out);
  ops.def(
      "fp8_moe_gemm_per_expert_dispatch(Tensor(a!) out, Tensor sorted_input, "
      "Tensor expert_offsets, Tensor strided_ptrs_w, Tensor strided_ptrs_s, "
      "int num_experts, int k, int n, int group_size, bool gated_silu) -> ()");
  ops.impl(
      "fp8_moe_gemm_per_expert_dispatch", torch::kCUDA,
      &fp8_moe_gemm_sm70_per_expert_dispatch_out);
  ops.def(
      "fp8_moe_dense_stage(Tensor(a!) out, Tensor input, "
      "Tensor expert_offsets, Tensor dense_expert_ids, Tensor ptrs_w, "
      "Tensor ptrs_s, int num_experts, int k, int n, int group_size) -> ()");
  ops.impl("fp8_moe_dense_stage", torch::kCUDA, &fp8_moe_dense_stage_sm70_out);
  ops.def(
      "fp8_moe_single_token_dense_stage(Tensor(a!) out, Tensor input, "
      "Tensor expert_offsets, Tensor sorted_expert_ids, Tensor ptrs_w, "
      "Tensor ptrs_s, int top_k, int k, int n, int group_size) -> ()");
  ops.impl(
      "fp8_moe_single_token_dense_stage", torch::kCUDA,
      &fp8_moe_single_token_dense_stage_sm70_out);
  ops.def(
      "fp8_moe_single_token_indexed_dense_stage(Tensor(a!) out, Tensor input, "
      "Tensor expert_offsets, Tensor sorted_expert_ids, Tensor ptrs_w, "
      "Tensor ptrs_s, int top_k, int k, int n, int group_size) -> ()");
  ops.impl(
      "fp8_moe_single_token_indexed_dense_stage", torch::kCUDA,
      &fp8_moe_single_token_indexed_dense_stage_sm70_out);
  ops.def(
      "fp8_moe_single_token_dense_w13(Tensor(a!) gate_up, "
      "Tensor(b!) compact_input, Tensor x, Tensor topk_ids, "
      "Tensor w13_ptrs_w, Tensor w13_ptrs_s, Tensor(c!) expert_offsets, "
      "Tensor(d!) expert_offsets64, Tensor(e!) inv_permuted_idx, "
      "Tensor(f!) sorted_expert_ids, int w13_k, int w13_n, int group_size, "
      "int hidden_logical_size) -> ()");
  ops.impl(
      "fp8_moe_single_token_dense_w13", torch::kCUDA,
      &fp8_moe_single_token_dense_w13_sm70_out);
  ops.def(
      "fp8_moe_single_token_indexed_dense_w13(Tensor(a!) gate_up, "
      "Tensor(b!) compact_input, Tensor x, Tensor topk_ids, "
      "Tensor w13_ptrs_w, Tensor w13_ptrs_s, Tensor(c!) expert_offsets, "
      "Tensor(d!) expert_offsets64, Tensor(e!) inv_permuted_idx, "
      "Tensor(f!) sorted_expert_ids, int w13_k, int w13_n, int group_size, "
      "int hidden_logical_size) -> ()");
  ops.impl(
      "fp8_moe_single_token_indexed_dense_w13", torch::kCUDA,
      &fp8_moe_single_token_indexed_dense_w13_sm70_out);
  ops.def(
      "fp8_moe_single_token_compact_dense_w13(Tensor(a!) gate_up, "
      "Tensor(b!) compact_input, Tensor x, Tensor topk_ids, "
      "Tensor w13_ptrs_w, Tensor w13_ptrs_s, Tensor(c!) compact_w13_ptrs_w, "
      "Tensor(d!) compact_w13_ptrs_s, Tensor(e!) expert_offsets, "
      "Tensor(f!) expert_offsets64, Tensor(g!) inv_permuted_idx, "
      "Tensor(h!) sorted_expert_ids, int w13_k, int w13_n, int group_size, "
      "int hidden_logical_size) -> ()");
  ops.impl(
      "fp8_moe_single_token_compact_dense_w13", torch::kCUDA,
      &fp8_moe_single_token_compact_dense_w13_sm70_out);
  ops.def(
      "moe_single_token_layout_prepare(Tensor topk_ids, Tensor x, "
      "Tensor(a!) compact_input, Tensor(b!) expert_offsets, "
      "Tensor(c!) expert_offsets64, Tensor(d!) inv_permuted_idx, "
      "int num_experts) -> ()");
  ops.impl(
      "moe_single_token_layout_prepare", torch::kCUDA,
      &awq_moe_single_token_exact_layout_prepare);
  ops.def(
      "moe_single_token_weighted_reduce(Tensor sorted_output, "
      "Tensor topk_weights, Tensor inv_permuted_idx, Tensor(a!) out, "
      "int top_k, int hidden_logical_size) -> ()");
  ops.impl(
      "moe_single_token_weighted_reduce", torch::kCUDA,
      &awq_moe_single_token_weighted_reduce_out);
}
