// Known ABI for the cross-rank declarative template proof, not a tuned collective.
extern "C" __global__ void peer_sum(const float* left, const float* right,
                                    float* temporary, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) temporary[i] = left[i] + right[i];
}

extern "C" __global__ void rank_scale(const float* temporary, float* output,
                                      unsigned scale, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = temporary[i] * scale;
}
