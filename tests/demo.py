"""Demo runs to try the explorer on: ``python demo.py <root> [--live]``.

Writes a baseline, a learning-rate sweep with one run that fails, and a finetune from the
baseline's best checkpoint; then ``biased tui --root <root>``. ``--live`` writes one slow run
instead (about 5 minutes): Ctrl-C leaves it interrupted, ``kill -9`` dead after the heartbeat
timeout. The runs print their validations, which the Logs view shows.
"""

import argparse
import math
import random
import time

import biased

DIRECTIONS = {"val/loss": "min", "val/acc": "max"}
STEPS = 600
STEPS_PER_EPOCH = 100
VALIDATE_EVERY = 50
BASELINE_LR = 1e-3
SWEEP_LRS = (3e-4, 3e-3)
FAILING_LR = 1e-2
FAIL_AT_STEP = 220
FINETUNE_LR = 1e-4
LIVE_SECONDS_PER_STEP = 0.5


def train(
    root: str,
    lr: float,
    *,
    tags: list[str],
    kind: str = "train",
    parents: list[biased.Parent] | None = None,
    fail_at: int | None = None,
    seconds_per_step: float = 0.0,
) -> str:
    """Record one fake training run under ``root``; returns its id.

    Raises ``RuntimeError`` at step ``fail_at``, if given.
    """
    config = {"lr": lr, "batch_size": 64, "model": {"width": 128, "depth": 4}}
    rng = random.Random(lr)
    with biased.start(
        root, kind=kind, parents=parents or [], tags=tags, config=config, directions=DIRECTIONS
    ) as run:
        print(f"{kind} lr={lr} id={run.id}", flush=True)
        for step in range(1, STEPS + 1):
            # A noisy exponential decay towards 0.1, faster for a larger lr
            loss = 2.5 * math.exp(-step * lr * 15) + 0.1 + rng.gauss(0, 0.02)
            schedule = lr * 0.5 * (1 + math.cos(math.pi * step / STEPS))
            values = {"train/loss": loss, "lr": schedule, "epoch": step // STEPS_PER_EPOCH}
            run.log(values, step=step)
            if step % VALIDATE_EVERY == 0:
                val = loss + 0.08 + rng.gauss(0, 0.01)
                run.log({"val/loss": val, "val/acc": 1 - val / 3}, step=step)
                path = run.staging(f"step-{step}.pt")
                path.write_bytes(b"weights")
                run.save_checkpoint(path, monitor="val/loss", move=True)
                print(f"step {step}: val/loss {val:.3f}", flush=True)
            if step == fail_at:
                raise RuntimeError("CUDA out of memory (simulated)")
            time.sleep(seconds_per_step)
        return run.id


def main() -> None:
    parser = argparse.ArgumentParser(description="Write demo runs to try the explorer on.")
    parser.add_argument("root", help="the directory of run directories")
    parser.add_argument("--live", action="store_true", help="write one slow run to watch")
    args = parser.parse_args()

    if args.live:
        train(args.root, BASELINE_LR, tags=["live"], seconds_per_step=LIVE_SECONDS_PER_STEP)
        return
    baseline = train(args.root, BASELINE_LR, tags=["baseline"])
    for lr in SWEEP_LRS:
        train(args.root, lr, tags=["sweep"])
    try:
        train(args.root, FAILING_LR, tags=["sweep"], fail_at=FAIL_AT_STEP)
    except RuntimeError as error:
        print(f"failed as planned: {error}", flush=True)
    parents = [biased.Parent(baseline, "best")]
    train(args.root, FINETUNE_LR, tags=["finetune"], kind="finetune", parents=parents)


if __name__ == "__main__":
    main()
