from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps
from scipy.stats import entropy
from skimage.feature import graycomatrix, graycoprops, canny
from skimage.color import rgb2gray
from skimage.filters import laplace
from skimage.transform import resize


def load_rgb(path: str, max_side: int = 1600) -> tuple[np.ndarray, tuple[int, int]]:
    """Load with EXIF orientation applied; return float RGB [0,1] and original (w,h)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        original_size = im.size
        # Composite transparency on neutral white; document this policy in the manifest.
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            im = im.convert("RGB")
        if max(im.size) > max_side:
            scale = max_side / max(im.size)
            im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return arr, original_size


def _shannon(values: np.ndarray, bins: int = 256) -> float:
    hist, _ = np.histogram(values, bins=bins, range=(0, 1))
    p = hist.astype(float)
    p = p[p > 0]
    return float(entropy(p, base=2))


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(np.uint8(np.clip(rgb, 0, 1) * 255)).convert("HSV"), dtype=np.float32) / 255.0


def difference_hash(rgb: np.ndarray, hash_size: int = 8) -> str:
    gray = Image.fromarray(np.uint8(np.clip(rgb, 0, 1) * 255)).convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    a = np.asarray(gray, dtype=np.int16)
    bits = a[:, 1:] > a[:, :-1]
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return f"{value:0{(hash_size * hash_size + 3)//4}x}"


def hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def extract_features(rgb: np.ndarray, original_size: tuple[int, int]) -> dict[str, float | int | str]:
    h, w, _ = rgb.shape
    hsv = _rgb_to_hsv(rgb)
    gray = rgb2gray(rgb)
    # GLCM is computed on a reduced 64-level image for bounded runtime.
    gray_u8 = np.uint8(np.clip(gray * 63, 0, 63))
    glcm = graycomatrix(gray_u8, distances=[1, 3], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], levels=64, symmetric=True, normed=True)
    feats: dict[str, float | int | str] = {
        "width_original": int(original_size[0]), "height_original": int(original_size[1]),
        "width_processed": int(w), "height_processed": int(h),
        "aspect_ratio": float(original_size[0] / original_size[1]),
        "pixel_count_original": int(original_size[0] * original_size[1]),
    }
    for i, channel in enumerate("rgb"):
        feats[f"{channel}_mean"] = float(rgb[:, :, i].mean())
        feats[f"{channel}_std"] = float(rgb[:, :, i].std())
        feats[f"{channel}_entropy"] = _shannon(rgb[:, :, i])
    # Hue is circular: an arithmetic mean is misleading near the 0/1 wrap-around.
    # Use saturation-weighted circular statistics; low-saturation pixels contribute little.
    hue = hsv[:, :, 0] * (2 * np.pi)
    saturation = hsv[:, :, 1]
    sin_sum = float((np.sin(hue) * saturation).sum())
    cos_sum = float((np.cos(hue) * saturation).sum())
    weight_sum = float(saturation.sum())
    if weight_sum > 0:
        feats["hue_circular_mean"] = float((np.arctan2(sin_sum, cos_sum) / (2 * np.pi)) % 1.0)
        feats["hue_circular_concentration"] = float(np.sqrt(sin_sum**2 + cos_sum**2) / weight_sum)
    else:
        feats["hue_circular_mean"] = float("nan")
        feats["hue_circular_concentration"] = float("nan")
    feats["s_mean"] = float(hsv[:, :, 1].mean())
    feats["s_std"] = float(hsv[:, :, 1].std())
    feats["v_mean"] = float(hsv[:, :, 2].mean())
    feats["v_std"] = float(hsv[:, :, 2].std())
    # Hasler & Süsstrunk: retain signed opponent-colour differences for their SD,
    # while using absolute means for the second term (not abs-valued maps before SD).
    R, G, B = [rgb[:, :, i] * 255 for i in range(3)]
    rg = R - G
    yb = 0.5 * (R + G) - B
    feats["colorfulness_hasler"] = float(np.sqrt(rg.std()**2 + yb.std()**2) + 0.3 * np.sqrt(rg.mean()**2 + yb.mean()**2))
    feats["gray_entropy"] = _shannon(gray)
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        feats[f"glcm_{prop}"] = float(graycoprops(glcm, prop).mean())
    edges = canny(gray, sigma=1.0)
    feats["edge_density_canny"] = float(edges.mean())
    feats["laplacian_variance"] = float(laplace(gray).var())
    # Grid entropy describes how unevenly mean luminance is distributed over 4x4 regions.
    cells = np.array([gray[y*h//4:(y+1)*h//4, x*w//4:(x+1)*w//4].mean() for y in range(4) for x in range(4)])
    hist, _ = np.histogram(cells, bins=8, range=(0, 1))
    p = hist[hist > 0].astype(float)
    feats["grid_luminance_entropy_4x4"] = float(entropy(p, base=2))
    feats["horizontal_mirror_difference"] = float(np.abs(gray - gray[:, ::-1]).mean())
    feats["vertical_mirror_difference"] = float(np.abs(gray - gray[::-1, :]).mean())

    # Spatial organization: region-wise summaries are descriptive, not eye-tracking measures.
    edge_map = edges.astype(np.float32)
    local_contrast = np.zeros_like(gray, dtype=np.float32)
    # A compact 9x9 local standard-deviation map, upsampled to image size.
    small = resize(gray, (max(9, min(72, h)), max(9, min(72, w))), anti_aliasing=True)
    from scipy.ndimage import uniform_filter
    mean = uniform_filter(small, size=9, mode="reflect")
    mean_sq = uniform_filter(small * small, size=9, mode="reflect")
    std_map = np.sqrt(np.maximum(mean_sq - mean * mean, 0))
    local_contrast = resize(std_map, gray.shape, anti_aliasing=False).astype(np.float32)
    for grid in (2, 4):
        edge_cells, contrast_cells, luminance_cells = [], [], []
        for gy in range(grid):
            for gx in range(grid):
                ys = slice(gy*h//grid, (gy+1)*h//grid)
                xs = slice(gx*w//grid, (gx+1)*w//grid)
                edge_cells.append(float(edge_map[ys, xs].mean()))
                contrast_cells.append(float(local_contrast[ys, xs].mean()))
                luminance_cells.append(float(gray[ys, xs].mean()))
        for name, vals in (("edge_density", edge_cells), ("local_contrast", contrast_cells), ("mean_luminance", luminance_cells)):
            feats[f"spatial_{name}_mean_{grid}x{grid}"] = float(np.mean(vals))
            feats[f"spatial_{name}_std_{grid}x{grid}"] = float(np.std(vals))
            feats[f"spatial_{name}_cv_{grid}x{grid}"] = float(np.std(vals) / (np.mean(vals) + 1e-8))
    # Coarse-to-fine edge density at fixed relative resolutions.
    for side in (64, 128, 256):
        scaled = resize(gray, (side, side), anti_aliasing=True)
        feats[f"edge_density_scale_{side}"] = float(canny(scaled, sigma=1.0).mean())
    # Center/periphery contrast uses a centered elliptical mask; report both means and difference.
    yy, xx = np.ogrid[:h, :w]
    ellipse = ((xx - (w-1)/2) / max(w*0.25, 1))**2 + ((yy - (h-1)/2) / max(h*0.25, 1))**2 <= 1
    center_mean = float(gray[ellipse].mean()) if ellipse.any() else float(gray.mean())
    feats["center_luminance_mean"] = center_mean
    feats["periphery_luminance_mean"] = float(gray[~ellipse].mean()) if (~ellipse).any() else center_mean
    feats["center_periphery_luminance_difference"] = center_mean - feats["periphery_luminance_mean"]
    feats["difference_hash"] = difference_hash(rgb)
    return feats
