"""Apply the fixed 768 -> 16 linear projection (fitted on the training years) to the DINOv3 region vectors.

Inputs: the output folder of extract_dino_region_embeddings.py (region_dino_embeddings.csv and
raw_region_embeddings.npy, one raw vector per table row) and the projection file (matrix A,
768 x 16, and offset b). Output: the region table with dino_emb_000..dino_emb_015 set to the
projected values, the input of pooled_visual_features.py.

    python project_region_embeddings.py --embeddings-dir embeddings --out-csv reduce/region_dino_embeddings.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COLUMNS = [f"dino_emb_{i:03d}" for i in range(16)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Project the raw DINOv3 region vectors to 16 values.")
    parser.add_argument("--embeddings-dir", type=Path, required=True,
                        help="output folder of extract_dino_region_embeddings.py")
    parser.add_argument("--projection", type=Path, default=HERE / "region_projection.npz",
                        help="npz file with the projection matrix A and offset b")
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args()

    projection = np.load(args.projection)
    regions = pd.read_csv(args.embeddings_dir / "region_dino_embeddings.csv")
    raw = np.load(args.embeddings_dir / "raw_region_embeddings.npy").astype(np.float64)
    if len(raw) != len(regions):
        raise SystemExit(f"{len(raw)} raw vectors against {len(regions)} regions")
    regions[COLUMNS] = raw @ projection["A"] + projection["b"]
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    regions.to_csv(args.out_csv, index=False)
    print(args.out_csv)


if __name__ == "__main__":
    main()
