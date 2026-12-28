"""Train one pilot against scripted rivals and earlier copies of itself."""

import argparse
from pathlib import Path

from . import PLANES, Settings, Trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--plane", choices=PLANES)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--schedule", type=int, help="updates over which to decay the learning rate"
    )
    parser.add_argument("--updates", type=int, default=2, help="additional PPO updates")
    parser.add_argument(
        "--checkpoint", type=Path, help="resume if present and save after each update"
    )
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    options = {
        k: v for k, v in vars(args).items() if k in Settings.__dataclass_fields__ and v is not None
    }
    if args.checkpoint and args.checkpoint.exists():
        trainer = Trainer.resume(args.checkpoint, args.device)
        if any(getattr(trainer.config, k) != v for k, v in options.items()):
            parser.error("Training settings differ from the checkpoint")
    else:
        trainer = Trainer(Settings(**options), args.device)
    print(f"{trainer.config.plane} on {args.device}, {trainer.config.batch} parallel fights")
    for _ in range(args.updates):
        row = trainer.update()
        if args.checkpoint:
            trainer.save(args.checkpoint)
        print(
            "update {update}  decisions {decisions}  loss {loss:.5f}  KL {kl:.5f}".format(**row),
            flush=True,
        )


if __name__ == "__main__":
    main()
