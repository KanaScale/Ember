#include "graph63_flashinfer_packet.cuh"

#include <cmath>
#include <cstring>
#include <limits>

namespace {
template <typename T>
T* ptr(uint64_t address) {
  return reinterpret_cast<T*>(static_cast<uintptr_t>(address));
}

bool valid_offset(uint64_t base, uint64_t extent, int64_t offset, size_t bytes,
                  size_t alignment) {
  if (!base || offset < 0 || static_cast<uint64_t>(offset) > extent ||
      bytes > extent - static_cast<uint64_t>(offset) ||
      base > std::numeric_limits<uint64_t>::max() - static_cast<uint64_t>(offset)) {
    return false;
  }
  return (base + static_cast<uint64_t>(offset)) % alignment == 0;
}

template <typename T>
T* at(uint64_t base, int64_t offset) {
  return ptr<T>(base + static_cast<uint64_t>(offset));
}
}  // namespace

extern "C" int ember_pack_graph63_flashinfer(const Graph63FlashinferInput* in,
                                               void* output, size_t output_nbytes) {
  if (!in || !output || output_nbytes != sizeof(Graph63FlashinferPacket)) return 1;
  if (!in->q || !in->k || !in->v || !in->qo_indptr || !in->kv_indptr ||
      !in->kv_indices || !in->kv_last_page_len || !in->o ||
      !in->int_workspace || !in->float_workspace ||
      in->num_qo_heads != 16 || in->num_kv_heads != 2 ||
      in->page_size != 1 ||
      in->head_dim != 128 || in->batch_size != 8 ||
      in->q_stride_n != 2048 || in->q_stride_h != 128 ||
      !std::isfinite(in->sm_scale) || in->sm_scale <= 0 ||
      !std::isfinite(in->logits_soft_cap) ||
      !std::isfinite(in->rope_rcp_scale) ||
      !std::isfinite(in->rope_rcp_theta)) return 2;
  const auto layout = static_cast<flashinfer::QKVLayout>(in->kv_layout);
  if (layout != flashinfer::QKVLayout::kNHD) return 3;
  constexpr int64_t kExpectedStrides[4] = {256, 256, 128, 1};
  for (int i = 0; i < 4; ++i) {
    if (in->k_strides[i] != kExpectedStrides[i] ||
        in->v_strides[i] != kExpectedStrides[i]) return 4;
  }
  const int64_t* p = in->plan;
  if (p[0] <= 0 || p[0] > UINT32_MAX || p[1] <= 0 || p[1] > UINT32_MAX ||
      p[13] != 1 || (p[14] != 0 && p[14] != 1)) return 5;
  // Offsets match the installed PrefillPlanInfo::FromVector and are checked
  // before pointer construction. All kernel-visible workspace fields are live.
  for (int i : {4, 5, 6, 8, 9}) {
    if (!valid_offset(in->int_workspace, in->int_workspace_nbytes,
                      p[i], sizeof(int32_t), alignof(int32_t))) return 6;
  }
  if (!valid_offset(in->int_workspace, in->int_workspace_nbytes,
                    p[12], sizeof(bool), alignof(bool)) ||
      !valid_offset(in->int_workspace, in->int_workspace_nbytes,
                    p[2], sizeof(uint32_t), alignof(uint32_t))) return 7;
  if (p[14] && (!valid_offset(in->int_workspace, in->int_workspace_nbytes,
                             p[7], sizeof(int32_t), alignof(int32_t)) ||
                !valid_offset(in->float_workspace, in->float_workspace_nbytes,
                             p[10], sizeof(__nv_bfloat16), alignof(__nv_bfloat16)) ||
                !valid_offset(in->float_workspace, in->float_workspace_nbytes,
                             p[11], sizeof(float), alignof(float)))) return 8;

  Graph63FlashinferPacket params{};
  params.q = ptr<__nv_bfloat16>(in->q);
  params.paged_kv = flashinfer::paged_kv_t<__nv_bfloat16, int32_t>(
      in->num_kv_heads, in->page_size, in->head_dim, in->batch_size,
      layout, ptr<__nv_bfloat16>(in->k), ptr<__nv_bfloat16>(in->v),
      in->k_strides, in->v_strides, ptr<int32_t>(in->kv_indices),
      ptr<int32_t>(in->kv_indptr), ptr<int32_t>(in->kv_last_page_len));
  params.q_indptr = ptr<int32_t>(in->qo_indptr);
  params.o = p[14] ? at<__nv_bfloat16>(in->float_workspace, p[10])
                   : ptr<__nv_bfloat16>(in->o);
  params.lse = p[14] ? at<float>(in->float_workspace, p[11]) : ptr<float>(in->lse);
  params.group_size = flashinfer::uint_fastdiv(in->num_qo_heads / in->num_kv_heads);
  params.maybe_custom_mask = ptr<uint8_t>(in->optional[0]);
  params.maybe_mask_indptr = ptr<int32_t>(in->optional[1]);
  params.maybe_alibi_slopes = ptr<float>(in->optional[2]);
  params.maybe_prefix_len_ptr = ptr<uint32_t>(in->optional[3]);
  params.maybe_token_pos_in_items_ptr = ptr<uint16_t>(in->optional[4]);
  params.maybe_max_item_len_ptr = ptr<uint16_t>(in->optional[5]);
  params.maybe_k_cache_sf = ptr<uint8_t>(in->optional[6]);
  params.maybe_v_cache_sf = ptr<uint8_t>(in->optional[7]);
  params.logits_soft_cap = in->logits_soft_cap;
  params.sm_scale = in->sm_scale;
  params.rope_rcp_scale = in->rope_rcp_scale;
  params.rope_rcp_theta = in->rope_rcp_theta;
  params.token_pos_in_items_len = in->token_pos_in_items_len;
  params.num_qo_heads = in->num_qo_heads;
  params.q_stride_n = in->q_stride_n;
  params.q_stride_h = in->q_stride_h;
  params.k_sf_stride_page = params.k_sf_stride_n = params.k_sf_stride_h = 0;
  params.v_sf_stride_page = params.v_sf_stride_n = params.v_sf_stride_h = 0;
  params.window_left = in->window_left;
  params.request_indices = at<int32_t>(in->int_workspace, p[4]);
  params.qo_tile_indices = at<int32_t>(in->int_workspace, p[5]);
  params.kv_tile_indices = at<int32_t>(in->int_workspace, p[6]);
  params.o_indptr = at<int32_t>(in->int_workspace, p[8]);
  params.kv_chunk_size_ptr = at<int32_t>(in->int_workspace, p[9]);
  params.merge_indptr = p[14] ? at<int32_t>(in->int_workspace, p[7]) : nullptr;
  params.block_valid_mask = at<bool>(in->int_workspace, p[12]);
  params.total_num_rows = at<uint32_t>(in->int_workspace, p[2]);
  params.max_total_num_rows = static_cast<uint32_t>(p[1]);
  params.padded_batch_size = static_cast<uint32_t>(p[0]);
  params.partition_kv = p[14] != 0;
  std::memcpy(output, &params, sizeof(params));
  return 0;
}
