"""Pure-NumPy NES screen compressor (240x256x3 -> 13x16 tile grid + 4-frame stack)."""

from collections import deque
import numpy as np

ASCII_CHARS = " .:-=+*#%@"


def downsample_frame(rgb_frame):
    """
    Crops the 32px HUD and block-pools the 208x256 playable screen
    into the exact 13x16 NES metatile grid in [0.0, 1.0].
    """
    cropped = rgb_frame[32:240, :, :]  # Shape: (208, 256, 3)

    # Fast luminance grayscale conversion in [0.0, 1.0]
    gray = (
        0.299 * cropped[:, :, 0]
        + 0.587 * cropped[:, :, 1]
        + 0.114 * cropped[:, :, 2]
    ) / 255.0

    # Exact 16x16 tile average pooling via 4D NumPy reshape (zero loops!)
    grid_13x16 = gray.reshape(13, 16, 16, 16).mean(axis=(1, 3))
    return grid_13x16.astype(np.float32)


def grid_to_ascii(grid_13x16):
    """Renders a 13x16 float grid in as crisp terminal ASCII art."""
    lines = ["+" + "-" * 16 + "+"]
    scaled = np.clip((grid_13x16 * (len(ASCII_CHARS) - 1)).astype(int), 0, len(ASCII_CHARS) - 1)
    for row in scaled:
        lines.append("|" + "".join(ASCII_CHARS[val] for val in row) + "|")
    lines.append("+" + "-" * 16 + "+")
    return "\n".join(lines)


class FrameStacker:
    """Stacks the last `num_stack` (13, 16) grids into a flat zero-centered vector (832,)."""

    def __init__(self, num_stack=4):
        self.num_stack = num_stack
        self.frames = deque(maxlen=num_stack)

    def reset(self, rgb_frame):
        grid = downsample_frame(rgb_frame)
        self.frames.clear()
        for _ in range(self.num_stack):
            self.frames.append(grid)
        return self._get_obs(), grid

    def step(self, rgb_frame):
        grid = downsample_frame(rgb_frame)
        self.frames.append(grid)
        return self._get_obs(), grid

    def _get_obs(self):
        stacked = np.stack(self.frames, axis=0)  # Shape: (4, 13, 16)
        # Map [0.0, 1.0] -> [-1.0, +1.0] so ReLU gradients stay well-centered
        normalized = (stacked - 0.5) * 2.0
        return normalized.reshape(-1)            # Flat shape: (832,)
