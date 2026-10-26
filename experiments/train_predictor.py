"""Fit and cross-check a causal trajectory predictor from explicit fight CSVs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pig.learning.predictor_training import dataset, fit, grouped_predictions
from pig.models.predictor import FEATURE_VERSION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--use-controls", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    x, y, base, groups = dataset(sorted(args.data_dir.glob("*.csv")), not args.use_controls)
    count = len(np.unique(groups))
    if count < 2:
        parser.error("Need at least two valid whole fights")
    prediction = grouped_predictions(x, y, base, groups, folds=min(5, count), epochs=args.epochs)
    metrics = {"fights": count, "samples": len(x), "epochs": args.epochs}
    for name, value in [("model", prediction), ("constant_turn", base)]:
        metrics[name] = [
            float(np.median(np.linalg.norm((value - y - base)[:, sl], axis=1)))
            for sl in [slice(0, 3), slice(3, 6)]
        ]
    net, mu, sd, ys = fit(x, y, seed=100, epochs=args.epochs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            state_dict=net.state_dict(),
            mu=torch.as_tensor(mu),
            sd=torch.as_tensor(sd),
            ys=torch.as_tensor(ys),
            n_in=x.shape[1],
            no_stick=not args.use_controls,
            feature_version=FEATURE_VERSION,
            trained_on_fights=count,
            samples=len(x),
        ),
        args.output,
    )
    args.output.with_suffix(".json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
