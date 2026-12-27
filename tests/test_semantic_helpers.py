from aesthetic_lab.semantic import _norm_path


def test_normalize_metadata_paths():
    assert _norm_path("./folder\\\\image.jpg") == "folder/image.jpg"
    assert _norm_path("folder/image.jpg") == "folder/image.jpg"
