"""CPU inference for the original three-dimensional CUDA hash grid."""

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True, nogil=True, fastmath={"contract"})
def encode(inputs, embeddings, offsets, base_resolution):
    levels = len(offsets) - 1
    channels = embeddings.shape[1]
    output = np.empty((len(inputs), levels * channels), dtype=np.float32)
    uint32_mask = 0xFFFFFFFF
    one = np.float32(1)
    half = np.float32(0.5)

    for level in range(levels):
        start, stop = int(offsets[level]), int(offsets[level + 1])
        table_size = stop - start
        resolution = base_resolution << level
        width = resolution + 1
        scale = np.float32(resolution - 1)

        # The CUDA kernel selects linear indexing with a uint32 stride.
        # Preserve its wraparound at the largest levels of published checkpoints.
        stride = 1
        for _ in range(3):
            if stride > table_size:
                break
            stride = (stride * width) & uint32_mask
        dense = stride <= table_size
        channel_offset = level * channels

        for row in prange(len(inputs)):
            x = inputs[row, 0] * scale + half
            y = inputs[row, 1] * scale + half
            z = inputs[row, 2] * scale + half
            ix, iy, iz = int(x), int(y), int(z)
            fx, fy, fz = x - np.float32(ix), y - np.float32(iy), z - np.float32(iz)

            for channel in range(channels):
                output[row, channel_offset + channel] = np.float32(0)

            for corner in range(8):
                dx, dy, dz = corner & 1, (corner >> 1) & 1, (corner >> 2) & 1
                gx, gy, gz = ix + dx, iy + dy, iz + dz
                if dense:
                    index = gx + width * (gy + width * gz)
                else:
                    index = gx ^ (gy * 19349663) ^ (gz * 83492791)
                entry = start + ((index & uint32_mask) % table_size)
                weight = (fx if dx else one - fx) * (fy if dy else one - fy) * (fz if dz else one - fz)
                for channel in range(channels):
                    column = channel_offset + channel
                    output[row, column] += weight * embeddings[entry, channel]

    return output
