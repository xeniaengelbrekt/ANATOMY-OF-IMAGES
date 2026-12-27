from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageCms, ImageEnhance, ImageFilter, ImageOps
from scipy.ndimage import uniform_filter
from scipy.stats import entropy
from skimage.color import rgb2gray
from skimage.feature import canny, graycomatrix, graycoprops
from skimage.filters import laplace
from skimage.transform import resize

SUPPORTED_FORMATS = {"JPG", "JPEG", "PNG", "WEBP", "TIFF", "TIF", "BMP"}
MAX_DECODED_PIXELS = 40_000_000
DEFAULT_MAX_SIDE = 1200


def _shannon(values: np.ndarray, bins: int = 256) -> float:
    hist, _ = np.histogram(values, bins=bins, range=(0, 1))
    p = hist[hist > 0].astype(float)
    return float(entropy(p, base=2))


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(np.uint8(np.rint(np.clip(rgb, 0, 1) * 255))).convert("HSV"), dtype=np.float32) / 255.0


def resize_preserving_aspect(image: np.ndarray, longest_side: int) -> np.ndarray:
    """Resize a 2-D image so its longest side matches a target length.

    Aspect ratio is preserved; rounding can make the longest side differ by
    at most one pixel from the requested length.
    """
    if image.ndim != 2:
        raise ValueError("Ожидается двумерное изображение в градациях серого.")
    if longest_side < 1:
        raise ValueError("longest_side должен быть положительным.")
    height, width = image.shape
    scale = longest_side / max(height, width)
    output_shape = (
        max(1, int(round(height * scale))),
        max(1, int(round(width * scale))),
    )
    return resize(image, output_shape, anti_aliasing=True).astype(np.float32)


def local_contrast_map(gray: np.ndarray, max_side: int = 72, window_size: int = 9) -> np.ndarray:
    """Estimate local standard deviation without distorting image geometry.

    Large images are reduced proportionally to max_side before filtering.
    Smaller images are not upscaled. The local window is clipped to the
    reduced image dimensions for extreme aspect ratios and tiny inputs.
    """
    if gray.ndim != 2:
        raise ValueError("Ожидается двумерное изображение в градациях серого.")
    if max_side < 1 or window_size < 1:
        raise ValueError("max_side и window_size должны быть положительными.")
    if max(gray.shape) > max_side:
        reduced = resize_preserving_aspect(gray, max_side)
    else:
        reduced = gray.astype(np.float32, copy=False)
    window = (
        max(1, min(window_size, reduced.shape[0])),
        max(1, min(window_size, reduced.shape[1])),
    )
    mean = uniform_filter(reduced, size=window, mode="reflect")
    mean_sq = uniform_filter(reduced * reduced, size=window, mode="reflect")
    contrast = np.sqrt(np.maximum(mean_sq - mean * mean, 0)).astype(np.float32)
    if contrast.shape != gray.shape:
        contrast = resize(contrast, gray.shape, anti_aliasing=False).astype(np.float32)
    return contrast


def _difference_hash(rgb: np.ndarray, hash_size: int = 8) -> str:
    gray = Image.fromarray(np.uint8(np.rint(np.clip(rgb, 0, 1) * 255))).convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    bits = arr[:, 1:] > arr[:, :-1]
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return f"{value:0{(hash_size * hash_size + 3)//4}x}"


def extract_features(rgb: np.ndarray, original_size: tuple[int, int]) -> dict[str, float | int | str]:
    """Compute the documented, classical image descriptors for pipeline 0.5.0."""
    h, w, _ = rgb.shape
    hsv = _rgb_to_hsv(rgb)
    gray = rgb2gray(rgb)
    gray_u8 = np.uint8(np.rint(np.clip(gray * 63, 0, 63)))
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
    hue = hsv[:, :, 0].astype(np.float64) * (2.0 * np.pi)
    saturation = hsv[:, :, 1].astype(np.float64)
    sin_sum = float((np.sin(hue) * saturation).sum())
    cos_sum = float((np.cos(hue) * saturation).sum())
    weight_sum = float(saturation.sum())
    resultant_length = float(np.hypot(sin_sum, cos_sum))
    if weight_sum > 0:
        # A direction is treated as undefined when its relative resultant length is <= 1e-6.
        if resultant_length > weight_sum * 1e-6:
            feats["hue_circular_mean"] = float((np.arctan2(sin_sum, cos_sum) / (2 * np.pi)) % 1.0)
        else:
            feats["hue_circular_mean"] = float("nan")
        feats["hue_circular_concentration"] = float(resultant_length / weight_sum)
    else:
        feats["hue_circular_mean"] = float("nan")
        feats["hue_circular_concentration"] = float("nan")
    feats["s_mean"] = float(hsv[:, :, 1].mean())
    feats["s_std"] = float(hsv[:, :, 1].std())
    feats["v_mean"] = float(hsv[:, :, 2].mean())
    feats["v_std"] = float(hsv[:, :, 2].std())
    red, green, blue = [rgb[:, :, i] * 255 for i in range(3)]
    rg = red - green
    yb = 0.5 * (red + green) - blue
    feats["colorfulness_hasler"] = float(np.sqrt(rg.std()**2 + yb.std()**2) + 0.3 * np.sqrt(rg.mean()**2 + yb.mean()**2))
    feats["gray_entropy"] = _shannon(gray)
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        feats[f"glcm_{prop}"] = float(graycoprops(glcm, prop).mean())
    edges = canny(gray, sigma=1.0)
    feats["edge_density_canny"] = float(edges.mean())
    feats["laplacian_variance"] = float(laplace(gray).var())
    cells = np.array([gray[y*h//4:(y+1)*h//4, x*w//4:(x+1)*w//4].mean() for y in range(4) for x in range(4)])
    hist, _ = np.histogram(cells, bins=8, range=(0, 1))
    p = hist[hist > 0].astype(float)
    feats["grid_luminance_entropy_4x4"] = float(entropy(p, base=2))
    feats["horizontal_mirror_difference"] = float(np.abs(gray - gray[:, ::-1]).mean())
    feats["vertical_mirror_difference"] = float(np.abs(gray - gray[::-1, :]).mean())
    local_contrast = local_contrast_map(gray, max_side=72, window_size=9)
    for grid in (2, 4):
        edge_cells, contrast_cells, luminance_cells = [], [], []
        for gy in range(grid):
            for gx in range(grid):
                ys = slice(gy*h//grid, (gy+1)*h//grid)
                xs = slice(gx*w//grid, (gx+1)*w//grid)
                edge_cells.append(float(edges[ys, xs].mean()))
                contrast_cells.append(float(local_contrast[ys, xs].mean()))
                luminance_cells.append(float(gray[ys, xs].mean()))
        for name, vals in (("edge_density", edge_cells), ("local_contrast", contrast_cells), ("mean_luminance", luminance_cells)):
            feats[f"spatial_{name}_mean_{grid}x{grid}"] = float(np.mean(vals))
            feats[f"spatial_{name}_std_{grid}x{grid}"] = float(np.std(vals))
            feats[f"spatial_{name}_cv_{grid}x{grid}"] = float(np.std(vals) / (np.mean(vals) + 1e-8))
    for side in (64, 128, 256):
        scaled = resize_preserving_aspect(gray, side)
        feats[f"edge_density_scale_{side}"] = float(canny(scaled, sigma=1.0).mean())
    yy, xx = np.ogrid[:h, :w]
    ellipse = ((xx - (w-1)/2) / max(w*0.25, 1))**2 + ((yy - (h-1)/2) / max(h*0.25, 1))**2 <= 1
    center_mean = float(gray[ellipse].mean()) if ellipse.any() else float(gray.mean())
    periphery_mean = float(gray[~ellipse].mean()) if (~ellipse).any() else center_mean
    feats["center_luminance_mean"] = center_mean
    feats["periphery_luminance_mean"] = periphery_mean
    feats["center_periphery_luminance_difference"] = center_mean - periphery_mean
    feats["difference_hash"] = _difference_hash(rgb)
    return feats


def _convert_to_srgb(image: Image.Image) -> tuple[Image.Image, dict[str, str]]:
    """Convert embedded-profile images to sRGB; assume sRGB for untagged RGB-like files.

    Untagged CMYK is rejected because there is no reliable colourimetric mapping
    to sRGB without a source profile. Alpha is preserved for subsequent
    linear-light compositing on white.
    """
    embedded_profile = image.info.get("icc_profile")
    has_alpha = image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    )
    alpha = image.convert("RGBA").getchannel("A") if has_alpha else None

    if not embedded_profile:
        if image.mode == "CMYK":
            raise ValueError(
                "Изображение CMYK не содержит ICC-профиля. "
                "Без профиля нельзя надёжно преобразовать его в sRGB; "
                "экспортируйте файл с встроенным профилем."
            )
        color_image = image.convert("RGB")
        if alpha is not None:
            color_image.putalpha(alpha)
        return color_image, {
            "status": "assumed_srgb_no_embedded_profile",
            "source_profile_name": "",
            "source_color_space": image.mode,
            "profile_sha256": "",
            "rendering_intent": "assumed_srgb",
        }

    try:
        source_profile = ImageCms.ImageCmsProfile(BytesIO(embedded_profile))
        source_space = source_profile.profile.xcolor_space.strip().upper()

        if source_space == "RGB":
            if image.mode not in ("RGB", "RGBA", "P"):
                raise ValueError(
                    f"Режим {image.mode} несовместим с ICC-профилем RGB."
                )
            color_image = image.convert("RGB")
        elif source_space == "CMYK":
            if image.mode != "CMYK":
                raise ValueError(
                    f"Режим {image.mode} несовместим с ICC-профилем CMYK."
                )
            color_image = image.copy()
        elif source_space == "GRAY":
            if image.mode not in ("1", "L", "LA"):
                raise ValueError(
                    f"Режим {image.mode} несовместим с ICC-профилем Gray."
                )
            color_image = image.convert("L")
        else:
            raise ValueError(
                f"Цветовое пространство ICC-профиля {source_space!r} "
                "не поддерживается; поддерживаются RGB, CMYK и Gray."
            )

        converted = ImageCms.profileToProfile(
            color_image,
            source_profile,
            ImageCms.createProfile("sRGB"),
            renderingIntent=ImageCms.Intent.PERCEPTUAL,
            outputMode="RGB",
        )
        profile_name = ImageCms.getProfileName(source_profile).strip()
        profile_hash = sha256(embedded_profile).hexdigest()
    except (ImageCms.PyCMSError, OSError, TypeError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith(
            ("Режим ", "Цветовое пространство ICC")
        ):
            raise
        raise ValueError(
            f"Не удалось преобразовать встроенный ICC-профиль в sRGB: {exc}"
        ) from exc

    if alpha is not None:
        converted.putalpha(alpha)

    return converted, {
        "status": "converted_embedded_icc_to_srgb",
        "source_profile_name": profile_name,
        "source_color_space": source_space,
        "profile_sha256": profile_hash,
        "rendering_intent": "perceptual",
    }


def _composite_alpha_on_white_linear_srgb(image: Image.Image) -> Image.Image:
    """Composite RGBA over white in linear-light sRGB."""
    rgba = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255.0
    srgb = np.clip(rgba[:, :, :3], 0.0, 1.0)
    alpha = np.clip(rgba[:, :, 3:4], 0.0, 1.0)

    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        ((srgb + 0.055) / 1.055) ** 2.4,
    )
    composited_linear = linear * alpha + (1.0 - alpha)
    composited_srgb = np.where(
        composited_linear <= 0.0031308,
        composited_linear * 12.92,
        1.055 * np.power(composited_linear, 1.0 / 2.4) - 0.055,
    )
    pixels = np.uint8(np.rint(np.clip(composited_srgb, 0.0, 1.0) * 255.0))
    return Image.fromarray(pixels, mode="RGB")


def decode_image(data: bytes, max_side: int = DEFAULT_MAX_SIDE) -> tuple[np.ndarray, tuple[int, int], Image.Image, dict[str, str]]:
    """Decode an image using explicit orientation, alpha, and resize policies.

    Returns float sRGB in [0, 1], the original oriented (width, height), the
    processed RGB PIL image, and colour-profile handling metadata.
    """
    if not data:
        raise ValueError("Файл пустой.")
    try:
        with Image.open(BytesIO(data)) as opened:
            if (opened.format or "").upper() not in SUPPORTED_FORMATS:
                raise ValueError(f"Формат {opened.format!r} не поддерживается.")
            image = ImageOps.exif_transpose(opened)
            original_size = image.size
            if image.width < 16 or image.height < 16:
                raise ValueError("Минимальный размер изображения для этого набора показателей — 16 × 16 пикселей.")
            if image.width * image.height > MAX_DECODED_PIXELS:
                raise ValueError("Изображение слишком большое для демо-версии (более 40 млн пикселей).")
            image, color_profile = _convert_to_srgb(image)
            if "A" in image.getbands():
                image = _composite_alpha_on_white_linear_srgb(image)
            else:
                image = image.convert("RGB")
            if max(image.size) > max_side:
                scale = max_side / max(image.size)
                new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
                image = image.resize(new_size, Image.Resampling.LANCZOS)
            image = image.copy()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Не удалось безопасно прочитать изображение: {exc}") from exc

    rgb = np.asarray(image, dtype=np.float32) / 255.0
    return rgb, original_size, image, color_profile


def analyze_image_bytes(data: bytes, max_side: int = DEFAULT_MAX_SIDE) -> dict[str, Any]:
    """Decode and describe one uploaded image with classical image features."""
    rgb, original_size, preview, color_profile = decode_image(data, max_side=max_side)
    features = extract_features(rgb, original_size)
    return {
        "features": features,
        "rgb": rgb,
        "preview": preview,
        "sha256": sha256(data).hexdigest(),
        "original_size": original_size,
        "processed_size": preview.size,
        "color_profile": color_profile,
    }


def diagnostic_maps(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Create descriptive diagnostic maps; they are not perceptual ground truth."""
    gray = rgb2gray(rgb)
    edges = canny(gray, sigma=1.0)
    window = max(3, min(gray.shape) // 24)
    local_mean = uniform_filter(gray, size=window, mode="reflect")
    local_mean_sq = uniform_filter(gray * gray, size=window, mode="reflect")
    local_contrast = np.sqrt(np.maximum(local_mean_sq - local_mean * local_mean, 0))
    return {"Яркость": gray, "Границы Canny": edges, "Локальный контраст": local_contrast}


def transform_image(
    image: Image.Image,
    brightness: float = 1.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
    blur_radius: float = 0.0,
) -> Image.Image:
    """Return a transformed copy; the source image is never modified."""
    result = image.copy().convert("RGB")
    result = ImageEnhance.Brightness(result).enhance(float(brightness))
    result = ImageEnhance.Contrast(result).enhance(float(contrast))
    result = ImageEnhance.Color(result).enhance(float(saturation))
    if blur_radius > 0:
        result = result.filter(ImageFilter.GaussianBlur(radius=float(blur_radius)))
    return result


def analyze_pil_image(image: Image.Image, original_size: tuple[int, int] | None = None) -> dict[str, float | int | str]:
    """Analyze an in-memory PIL image, mainly for controlled experiments."""
    rgb_image = image.convert("RGB")
    rgb = np.asarray(rgb_image, dtype=np.float32) / 255.0
    return extract_features(rgb, original_size or rgb_image.size)
