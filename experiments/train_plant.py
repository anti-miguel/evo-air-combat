"""Fit the exported dynamics architecture to an explicit folder of lab CSVs."""

import argparse
from pathlib import Path

import numpy as np
import torch

from evo.learning.plant_training import load_lab, seg_dataset, train
from evo.models.plant import FEATURES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    paths = sorted(args.data_dir.glob("*.csv"))
    if len(paths) < 2:
        parser.error("Need at least two whole lab files for a file-level split")
    order = np.random.default_rng(0).permutation(len(paths))
    held = max(1, len(paths) // 5)
    training_paths = [paths[i] for i in order[held:]]
    arrays = [seg_dataset(segment) for path in training_paths for segment in load_lab(path)]
    if not arrays:
        parser.error("No usable training segments")
    x, y = (np.concatenate(values) for values in zip(*arrays))
    model = train(x, y, epochs=args.epochs, device="cpu")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), features=FEATURES), args.output)
    print(
        f"Fitted {len(x)} rows; withheld {held} entire files; accuracy not measured by this command"
    )


if __name__ == "__main__":
    main()
