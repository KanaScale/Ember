// Host-only layout probe for the pinned FlashInfer 0.7.4 paged-prefill ABI.
// Build with the installed CUDA toolkit and the wheel's include directory.
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include <cuda_bf16.h>
#include <flashinfer/page.cuh>

struct PagedParamsGraph63 {
  __nv_bfloat16* q;
  flashinfer::paged_kv_t<__nv_bfloat16, int32_t> paged_kv;
  int32_t* q_indptr;
  __nv_bfloat16* o;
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
  double logits_soft_cap;
  double sm_scale;
  double rope_rcp_scale;
  double rope_rcp_theta;
  int64_t token_pos_in_items_len;
  uint32_t num_qo_heads;
  int32_t q_stride_n;
  int32_t q_stride_h;
  uint32_t k_sf_stride_page;
  uint32_t k_sf_stride_n;
  uint32_t k_sf_stride_h;
  uint32_t v_sf_stride_page;
  uint32_t v_sf_stride_n;
  uint32_t v_sf_stride_h;
  int32_t window_left;
  int32_t* request_indices;
  int32_t* qo_tile_indices;
  int32_t* kv_tile_indices;
  int32_t* merge_indptr;
  int32_t* o_indptr;
  bool* block_valid_mask;
  int32_t* kv_chunk_size_ptr;
  uint32_t max_total_num_rows;
  uint32_t* total_num_rows;
  uint32_t padded_batch_size;
  bool partition_kv;
};

#define PRINT_OFFSET(field) std::printf("%s %zu\n", #field, offsetof(PagedParamsGraph63, field))
int main() {
  std::printf("sizeof_uint_fastdiv %zu\n", sizeof(flashinfer::uint_fastdiv));
  std::printf("sizeof_paged_kv %zu\n", sizeof(flashinfer::paged_kv_t<__nv_bfloat16, int32_t>));
  std::printf("sizeof_params %zu\n", sizeof(PagedParamsGraph63));
  PRINT_OFFSET(q);
  PRINT_OFFSET(paged_kv);
  PRINT_OFFSET(q_indptr);
  PRINT_OFFSET(o);
  PRINT_OFFSET(lse);
  PRINT_OFFSET(group_size);
  PRINT_OFFSET(maybe_custom_mask);
  PRINT_OFFSET(logits_soft_cap);
  PRINT_OFFSET(num_qo_heads);
  PRINT_OFFSET(window_left);
  PRINT_OFFSET(request_indices);
  PRINT_OFFSET(max_total_num_rows);
  PRINT_OFFSET(total_num_rows);
  PRINT_OFFSET(padded_batch_size);
  PRINT_OFFSET(partition_kv);
}
