"""Static frequencies: eager prefill and captured decode share an FP32 buffer."""
import math
import torch


def rope_frequencies(config, *, device=None):
    frequencies = 1.0 / (config.rope_theta ** (
        torch.arange(0, config.head_dim, 2, device=device).float() / config.head_dim))
    scaling = config.rope_scaling
    if scaling is None:
        return frequencies
    factor = scaling['factor']
    low, high = scaling['low_freq_factor'], scaling['high_freq_factor']
    original = scaling['original_max_position_embeddings']
    if not (factor > 0 and high > low > 0 and original > 0):
        raise ValueError('invalid Llama 3.1 frequency scaling')
    # Llama 3.1 scales wavelength bands independently of live sequence length.
    wavelength = 2 * math.pi / frequencies
    blend = ((original / wavelength - low) / (high - low)).clamp(0, 1)
    return (1 - blend) * (frequencies / factor) + blend * frequencies
