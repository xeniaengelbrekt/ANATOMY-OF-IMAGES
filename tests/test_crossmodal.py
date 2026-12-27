import numpy as np
import pandas as pd
from aesthetic_lab.crossmodal import run_crossmodal_analysis


def test_crossmodal_analysis_reports_geometry_and_neighbors(tmp_path):
    ids = [f"i{i}" for i in range(6)]
    features = pd.DataFrame({
        "image_id": ids,
        "mean_luma": [0, .1, .2, .8, .9, 1.0],
        "edge_density": [0, .2, .1, .8, .9, 1.0],
    })
    fp = tmp_path / "features.csv"
    features.to_csv(fp, index=False)
    index = pd.DataFrame({"image_id": ids, "aesthetic": ["A"]*3+["B"]*3,
                          "file_path": [f"{i}.png" for i in ids]})
    ip = tmp_path / "semantic_index.csv"
    index.to_csv(ip, index=False)
    # Construct two compact semantic clusters with small within-cluster variation.
    emb = np.array([[1,0],[.99,.01],[.98,.02],[0,1],[.01,.99],[.02,.98]], dtype=np.float32)
    ep = tmp_path / "embeddings.npy"
    np.save(ep, emb)
    out = tmp_path / "out"
    result = run_crossmodal_analysis(str(fp), str(ip), str(ep), str(out), max_pairs=20)
    assert result["n_images_common"] == 6
    assert result["n_pairs_analyzed"] == 15
    pairs = pd.read_csv(out / "crossmodal_pair_distances.csv")
    assert {"semantic_cosine_similarity", "low_level_z_euclidean_distance"} <= set(pairs.columns)
    neighbors = pd.read_csv(out / "crossmodal_nearest_neighbors.csv")
    assert len(neighbors) == 6
    assert (out / "crossmodal_manifest.json").exists()


def test_crossmodal_requires_unique_ids(tmp_path):
    fp = tmp_path / "features.csv"
    ip = tmp_path / "index.csv"
    ep = tmp_path / "emb.npy"
    pd.DataFrame({"image_id":["x","x","y"],"v":[1,2,3]}).to_csv(fp,index=False)
    pd.DataFrame({"image_id":["x","y","z"],"aesthetic":["A","A","B"]}).to_csv(ip,index=False)
    np.save(ep,np.eye(3))
    try:
        run_crossmodal_analysis(str(fp),str(ip),str(ep),str(tmp_path/"out"))
    except ValueError as exc:
        assert "unique" in str(exc)
    else:
        raise AssertionError("Expected duplicate ID validation")
