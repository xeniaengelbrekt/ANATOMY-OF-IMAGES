import numpy as np
from aesthetic_lab.features import extract_features, difference_hash, hamming_hex


def test_feature_extraction_returns_expected_fields():
    image = np.zeros((64, 80, 3), dtype=np.float32)
    image[:, :40] = 1.0
    result = extract_features(image, (80, 64))
    assert result["width_original"] == 80
    assert result["height_original"] == 64
    assert "gray_entropy" in result
    assert "glcm_contrast" in result
    assert "edge_density_canny" in result
    assert len(result["difference_hash"]) == 16


def test_dhash_distance():
    assert hamming_hex("00", "00") == 0
    assert hamming_hex("00", "0f") == 4


def test_stability_pipeline_smoke(tmp_path):
    from PIL import Image
    from aesthetic_lab.stability import run_stability
    images = tmp_path / "images"
    images.mkdir()
    arr = np.zeros((48, 64, 3), dtype=np.uint8)
    arr[:, :32] = (180, 90, 40)
    arr[:, 32:] = (20, 140, 180)
    Image.fromarray(arr).save(images / "sample.png")
    values, summary = run_stability(str(images), str(tmp_path / "out"))
    assert not values.empty
    assert set(values["variant"]) >= {"baseline", "resize_75", "jpeg_q85"}
    assert not summary.empty
    assert (tmp_path / "out" / "stability_manifest.json").exists()


def test_hue_statistics_are_circular_and_gray_is_undefined():
    # Red hues straddling the hue wrap-around should have high concentration.
    from aesthetic_lab.features import extract_features
    red = np.zeros((20, 20, 3), dtype=np.float32)
    red[:, :10] = (1.0, 0.0, 0.02)
    red[:, 10:] = (1.0, 0.02, 0.0)
    result = extract_features(red, (20, 20))
    assert result["hue_circular_concentration"] > 0.95
    gray = np.full((20, 20, 3), 0.5, dtype=np.float32)
    gray_result = extract_features(gray, (20, 20))
    assert np.isnan(gray_result["hue_circular_mean"])
    assert np.isnan(gray_result["hue_circular_concentration"])


def test_spatial_features_present_and_finite():
    import numpy as np
    from aesthetic_lab.features import extract_features
    y, x = np.mgrid[0:128, 0:128]
    image = np.stack([x / 127, y / 127, np.zeros_like(x)], axis=-1).astype(np.float32)
    result = extract_features(image, (128, 128))
    expected = [
        "spatial_edge_density_std_4x4",
        "spatial_local_contrast_cv_4x4",
        "edge_density_scale_64",
        "edge_density_scale_128",
        "edge_density_scale_256",
        "center_periphery_luminance_difference",
    ]
    for key in expected:
        assert key in result
        assert np.isfinite(result[key])


def test_corpus_analysis_outputs(tmp_path):
    import pandas as pd
    from aesthetic_lab.corpus import run_corpus_analysis
    src = tmp_path / 'features.csv'
    pd.DataFrame({
        'image_id': ['a1','a2','b1','b2'],
        'aesthetic': ['A','A','B','B'],
        'file_path': ['a1.png','a2.png','b1.png','b2.png'],
        'rgb_mean': [0.2,0.3,0.7,0.8],
        'gray_entropy': [2.0,2.2,4.0,4.2],
        'edge_density_canny': [0.1,0.2,0.4,0.5],
        'difference_hash': ['a','b','c','d'],
    }).to_csv(src, index=False)
    out = tmp_path / 'out'
    result = run_corpus_analysis(str(src), str(out))
    assert result['n_images'] == 4
    assert result['n_features'] == 3
    assert (out / 'report.html').exists()
    assert (out / 'pca_scores.csv').exists()
    assert (out / 'aesthetic_profiles_z.csv').exists()
