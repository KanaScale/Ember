#include "graph63_flashinfer_packet.cuh"
#include <cstdio>
int main() {
  std::printf("sm_scale=%zu rope_rcp_scale=%zu max_total_num_rows=%zu padded_batch_size=%zu partition_kv=%zu\n",
      offsetof(Graph63FlashinferPacket, sm_scale),
      offsetof(Graph63FlashinferPacket, rope_rcp_scale),
      offsetof(Graph63FlashinferPacket, max_total_num_rows),
      offsetof(Graph63FlashinferPacket, padded_batch_size),
      offsetof(Graph63FlashinferPacket, partition_kv));
}
