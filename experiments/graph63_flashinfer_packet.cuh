// Fixed FlashInfer 0.7.4 FA2 paged-prefill parameter ABI for Qwen3 BF16 TP4.
// Inputs are current-rank values, never representative graph parameter bytes.
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>
#include <flashinfer/page.cuh>

struct Graph63FlashinferInput {
  uint64_t q, k, v, qo_indptr, kv_indptr, kv_indices, kv_last_page_len;
  uint64_t o, lse, int_workspace, float_workspace;
  uint64_t int_workspace_nbytes, float_workspace_nbytes;
  // Generated FA2 specialization: custom mask, mask indptr, alibi slopes,
  // prefix, token position, max item length, K scale, V scale.
  uint64_t optional[8];
  int64_t plan[15];  // FlashInfer PrefillPlanInfo::ToVector order.
  int64_t k_strides[4], v_strides[4];
  uint32_t num_qo_heads, num_kv_heads, page_size, head_dim, batch_size;
  int32_t q_stride_n, q_stride_h, window_left, kv_layout;
  double logits_soft_cap, sm_scale, rope_rcp_scale, rope_rcp_theta;
  int64_t token_pos_in_items_len;
};

struct Graph63FlashinferPacket {
  using DTypeQ = __nv_bfloat16;
  using DTypeKV = __nv_bfloat16;
  using DTypeO = __nv_bfloat16;
  using IdType = int32_t;

  DTypeQ* q;
  flashinfer::paged_kv_t<DTypeKV, IdType> paged_kv;
  IdType* q_indptr;
  DTypeO* o;
  float* lse;
  flashinfer::uint_fastdiv group_size;
  uint8_t* maybe_custom_mask;
  int32_t* maybe_mask_indptr;
  float* maybe_alibi_slopes;
  uint32_t* maybe_prefix_len_ptr;
  uint16_t* maybe_token_pos_in_items_ptr;
  uint16_t* maybe_max_item_len_ptr;
  uint8_t* maybe_k_cache_sf;
  uint8_t* maybe_v_cache_sf;
  double logits_soft_cap, sm_scale, rope_rcp_scale, rope_rcp_theta;
  int64_t token_pos_in_items_len;
  uint32_t num_qo_heads;
  IdType q_stride_n, q_stride_h;
  uint32_t k_sf_stride_page, k_sf_stride_n, k_sf_stride_h;
  uint32_t v_sf_stride_page, v_sf_stride_n, v_sf_stride_h;
  int32_t window_left;
  IdType* request_indices;
  IdType* qo_tile_indices;
  IdType* kv_tile_indices;
  IdType* merge_indptr;
  IdType* o_indptr;
  bool* block_valid_mask;
  IdType* kv_chunk_size_ptr;
  uint32_t max_total_num_rows;
  uint32_t* total_num_rows;
  uint32_t padded_batch_size;
  bool partition_kv;
};

static_assert(sizeof(Graph63FlashinferPacket) == 384);
static_assert(offsetof(Graph63FlashinferPacket, paged_kv) == 8);
static_assert(offsetof(Graph63FlashinferPacket, maybe_custom_mask) == 160);
static_assert(offsetof(Graph63FlashinferPacket, request_indices) == 304);
static_assert(offsetof(Graph63FlashinferPacket, partition_kv) == 380);

// Returns 0 on success; nonzero rejects incomplete or out-of-range current
// values. The C ABI lets a Framework adapter call this after it has pinned the
// current FlashInfer wrapper, plan, storage and exact generated specialization.
extern "C" int ember_pack_graph63_flashinfer(const Graph63FlashinferInput* input,
                                               void* output, size_t output_nbytes);
