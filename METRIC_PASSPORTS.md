# Metric passports — ANATOMY OF IMAGES

**Passport schema:** 1.0.0  
**Feature pipeline:** 0.5.0  
**Application:** preview 0.5.0  
**Status:** operational definitions documented; external reference checks and empirical sensitivity validation are still in progress.

This file describes the implementation currently used by `src/anatomy_images/engine.py`. The interactive registry is exposed in the application under **«Паспорта метрик»**. The code registry in `src/anatomy_images/metric_passports.py` is the structured source of truth for the UI and tests.

A passport is not a certificate of validity. It records what the software computes, the choices made in code, expected units/ranges, sensitivities, and interpretation limits. A metric may have a well-known formula and still be unsuitable for a particular corpus or research question.

## Cross-cutting preprocessing

- EXIF orientation is applied before original dimensions are recorded.
- Embedded ICC profiles for RGB, CMYK and Gray source spaces are converted to sRGB through LittleCMS with perceptual rendering intent.
- Untagged RGB-like files are assumed to be sRGB; unprofiled CMYK files are rejected rather than guessed.
- Transparent images are composited onto white in linear-light sRGB after profile conversion.
- Images are converted to RGB with Pillow and represented as float values in [0, 1] for the core analysis.
- If the longest side exceeds the selected `max_side`, the image is reduced proportionally with LANCZOS.
- The source profile name, source colour space and SHA-256 fingerprint of an embedded ICC profile are recorded per image. The JSON manifest retains this information.
- Untagged images carry an explicit `assumed_srgb_no_embedded_profile` status; this assumption cannot be independently verified from pixel data.
- The grayscale signal is produced by scikit-image `rgb2gray`, using the documented weighted sum `0.2125 R + 0.7154 G + 0.0721 B`. In this pipeline it is a processing intensity signal, not a calibrated photometric luminance measurement.
- The feature pipeline version and metric passport version are written into the JSON export manifest, along with runtime library versions, including Pillow and LittleCMS.

## Registered metric groups

### IMG_GEOMETRY
Original width and height after EXIF orientation, processed width and height, original pixel count, and original aspect ratio. These are file properties, not measures of visual balance.

### RGB_CHANNEL_STATS
Per-channel arithmetic mean, population standard deviation (ddof=0), and Shannon entropy. Entropy is calculated from 256 equal-width histogram bins over [0, 1] and is measured in bits. RGB channel statistics are not perceptually uniform. Embedded ICC profiles are converted to sRGB; untagged RGB-like files are assumed to be sRGB.

### HSV_SV_STATS
Mean and population standard deviation for HSV saturation (S) and value (V). The conversion is performed on 8-bit RGB values through Pillow. V is the maximum encoded HSV channel, not physical luminance; HSV is not perceptually uniform.

### HUE_CIRCULAR_STATS
Saturation-weighted circular mean hue and mean resultant concentration. Hue is represented as an angle on [0, 2π). When the total saturation weight is zero, both outputs are undefined. When the weighted resultant direction has relative length ≤ 1e−6, the mean direction is treated as numerically undefined and is returned as NaN; concentration remains available.

### HASLER_COLORFULNESS
The Hasler–Süsstrunk opponent-colour statistic:
`rg = R − G`, `yb = 0.5(R + G) − B`, and
`M = sqrt(std(rg)^2 + std(yb)^2) + 0.3 × sqrt(mean(rg)^2 + mean(yb)^2)`.
Input channel values are scaled to the 8-bit code-value range. The original paper assumes sRGB input and developed this metric for colourfulness ratings of natural images. Embedded ICC profiles are converted to sRGB; untagged RGB-like files are assumed to be sRGB. It is not a universal measure of image quality or preference.

### SHANNON_HIST_ENTROPY
Shannon entropy of an intensity or colour-channel histogram:
`H = −Σ p_b log₂(p_b)`.
The histogram binning is fixed at 256 bins over [0, 1]. Histogram entropy does not retain pixel positions: different spatial arrangements can have the same value.

### GLCM_TEXTURE
A symmetric, normalized gray-level co-occurrence matrix is calculated after quantizing the grayscale signal to 64 levels. Distances are 1 and 3 pixels; angles are 0, π/4, π/2, and 3π/4 radians. For each of the eight matrices the application calculates contrast, dissimilarity, homogeneity, energy, and correlation, then takes the arithmetic mean across all distance/angle combinations.

The definitions follow the scikit-image `graycoprops` implementation and the GLCM literature. Because distances are in processed-image pixels, resizing changes the spatial scale represented by a one-pixel or three-pixel offset. Directional averaging also hides anisotropy.

### CANNY_EDGE_DENSITY
The binary edge map is calculated with Canny, `sigma=1.0`, default low/high thresholds, no mask, and `use_quantiles=False`. For floating-point grayscale input in [0, 1], the library defaults correspond to 10% and 20% of the dtype range. Edge density is the proportion of True pixels.

The 64/128/256 variants resize the image so its longest side matches the target length while preserving aspect ratio, then apply the same Canny parameters. They are multi-resolution summaries, not scale invariance.

### LAPLACIAN_RESPONSE_VARIANCE
Population variance of the response from `skimage.filters.laplace` using its default 3×3 discrete operator. It is a content-dependent sharpness proxy and is sensitive to texture, noise, contrast, scale, and resampling. It is not a calibrated blur or photographic quality measure.

### GRID_INTENSITY_ENTROPY
The grayscale image is partitioned into 4×4 cells. The mean value for each of the 16 cells is assigned to one of eight equal-width bins on [0, 1], and Shannon entropy is calculated over the cell-bin frequencies (at most 3 bits for 8 bins). It does not retain the spatial arrangement of the 16 cells.

### MIRROR_DIFFERENCE
Mean absolute difference between the grayscale image and its horizontal or vertical reflection. This tests exact pixelwise agreement under a chosen reflection, without registration or object alignment. It is not a complete measure of perceptual or semantic symmetry.

### SPATIAL_GRID_SUMMARIES
For grids of 2×2 and 4×4, the implementation summarizes cell-level edge density, local contrast, and grayscale intensity using their mean, population standard deviation, and coefficient of variation. The local-contrast map is built by proportionally reducing images whose longest side exceeds 72 px (smaller images are not upscaled), applying a uniform filter with a window no larger than 9×9 and clipped to the reduced image dimensions for extreme aspect ratios, and resizing that map back to the processed image size. The aspect ratio is preserved during reduction. The coefficient of variation is `std / (mean + 1e-8)`.

The grid is an explicit analytical choice. Cell boundaries, crop, aspect ratio, and the low-mean denominator of CV affect results.

### CENTER_PERIPHERY_INTENSITY
Mean grayscale intensity inside a centered ellipse and outside it, plus centre-minus-periphery difference. The ellipse has semi-axes of approximately one quarter of image width and height. This is a geometric partition chosen by the implementation; it is not a model of the fovea, field of view, fixation, or attention.

### DIFFERENCE_HASH_TECHNICAL
A 64-bit dHash is generated by converting to grayscale, resizing to 9×8, and comparing horizontally adjacent pixels. It is a technical candidate-generation descriptor used by the corpus audit. It is not a scientific image metric and does not confirm visual identity. Exact file duplicates are detected separately with SHA-256.

## Open validation work

1. Compare every implementation with a reference implementation or independently calculated synthetic examples.
2. Run parameter sweeps for GLCM levels/distances/angles and Canny thresholds/sigma.
3. Test sensitivity to image size, resizing, aspect ratio, compression, colour profile, gamma, noise, and crop.
4. Validate ICC conversion across a broader fixture corpus (RGB, CMYK and Gray profiles), and test behaviour for unsupported or malformed profiles.
5. Evaluate whether the existing gray conversion is appropriate for the intended scientific use; retain accurate terminology if it remains an encoded-value processing signal.
6. Add full runtime and dependency lock information for archival reproducibility.
7. Validate behaviour across varied content, not only synthetic flat fields.

## References

- Canny, J. (1986). A Computational Approach to Edge Detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-8(6), 679–698. [https://doi.org/10.1109/TPAMI.1986.4767851](https://doi.org/10.1109/TPAMI.1986.4767851)
- Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural Features for Image Classification. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-3(6), 610–621. [https://doi.org/10.1109/TSMC.1973.4309314](https://doi.org/10.1109/TSMC.1973.4309314)
- Hasler, D., & Süsstrunk, S. E. (2003). Measuring Colorfulness in Natural Images. *Proceedings of SPIE 5007*, 87–95. [https://doi.org/10.1117/12.477378](https://doi.org/10.1117/12.477378)
- Mardia, K. V., & Jupp, P. E. (2000). *Directional Statistics*. Wiley.
- Shannon, C. E. (1948). A Mathematical Theory of Communication. *Bell System Technical Journal*, 27, 379–423 and 623–656.
- scikit-image API documentation (0.26): [feature](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html), [color](https://scikit-image.org/docs/0.26.x/api/skimage.color.html), [filters](https://scikit-image.org/docs/0.26.x/api/skimage.filters.html).
- IEC 61966-2-1:1999, sRGB colour space specification: [IEC publication page](https://webstore.iec.ch/en/publication/6169).
- Pillow ImageCms documentation: [ICC profile transforms](https://pillow.readthedocs.io/en/stable/reference/ImageCms.html).
