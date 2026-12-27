from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.color import rgb2gray
from skimage.feature import canny
from scipy.ndimage import uniform_filter


def save_diagnostic_map(rgb: np.ndarray, output_path: str | Path) -> None:
    """Save descriptive luminance, edge and local-contrast maps for manual QC."""
    gray = rgb2gray(rgb)
    mean = uniform_filter(gray, size=max(3, min(gray.shape)//24), mode='reflect')
    mean_sq = uniform_filter(gray * gray, size=max(3, min(gray.shape)//24), mode='reflect')
    contrast = np.sqrt(np.maximum(mean_sq - mean * mean, 0))
    edges = canny(gray, sigma=1.0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    panels = [(gray, 'Luminance'), (edges, 'Canny edges'), (contrast, 'Local contrast')]
    for ax, (arr, title) in zip(axes, panels):
        ax.imshow(arr, cmap='gray', vmin=0)
        ax.set_title(title)
        ax.axis('off')
    fig.savefig(output_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
