"""A toy training script for the tests: ``python toy.py <root> <id> <steps> <mode> [resume]``.

``mode`` is ``finish``, ``raise`` (an exception at the last step) or ``hang`` (sleep after the
last step until killed). Stores a checkpoint every 5 steps; with ``resume``, resumes from the
latest checkpoint.
"""

import sys
import time

import biased

CHECKPOINT_EVERY = 5


def main() -> None:
    root, run_id, steps, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    start = 0
    if len(sys.argv) > 5:
        latest = biased.load(run_id, root).latest_file("checkpoint")
        start = latest["step"] if latest else 0

    config = {"lr": 1e-3, "model": {"width": 8, "depth": 2}}
    with biased.Run(
        root, run_id=run_id, config=config, directions={"loss": "min"}, resumed_from=start
    ) as run:
        print(f"segment {run.segment} from step {start}", flush=True)
        # A step counts completed updates, so a checkpoint at step k matches the records <= k
        for step in range(start + 1, steps + 1):
            run.log({"loss": 1.0 / step, "epoch": step // 10}, step=step)
            if step % CHECKPOINT_EVERY == 0:
                path = run.staging(f"step-{step}.txt")
                path.write_text(f"weights at {step}\n")
                run.store(path, "checkpoint", move=True)
        if mode == "raise":
            raise RuntimeError("toy failure")
        if mode == "hang":
            print("hanging", flush=True)
            time.sleep(600)


if __name__ == "__main__":
    main()
