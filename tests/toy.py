"""A toy training script for the tests: ``python toy.py <root> <id> <steps> <mode>``.

``mode`` is ``finish``, ``raise`` (an exception at the last step), ``hang`` (sleep after the
last step until killed) or ``stop`` (wait after the last step for a stop request, then save a
checkpoint). Saves a checkpoint every 5 steps; an existing run resumes from its
latest checkpoint.
"""

import sys
import time

import biased

CHECKPOINT_EVERY = 5
# Seconds between checks of a stop request
STOP_POLL = 0.05


def main() -> None:
    root, run_id, steps, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    config = {"lr": 1e-3, "model": {"width": 8, "depth": 2}}
    with biased.start(root, run_id=run_id, config=config, directions={"loss": "min"}) as run:
        start = run.step
        print(f"segment {run.segment} from step {start}", flush=True)
        # A step counts completed updates, so a checkpoint at step k matches the records <= k
        for step in range(start + 1, steps + 1):
            run.log({"loss": 1.0 / step, "epoch": step // 10}, step=step)
            if step % CHECKPOINT_EVERY == 0:
                path = run.staging(f"step-{step}.txt")
                path.write_text(f"weights at {step}\n")
                run.save_checkpoint(path, move=True)
        if mode == "raise":
            raise RuntimeError("toy failure")
        if mode == "hang":
            print("hanging", flush=True)
            time.sleep(600)
        if mode == "stop":
            print("waiting", flush=True)
            while not run.stop_requested:
                time.sleep(STOP_POLL)
            path = run.staging(f"step-{run.step}.txt")
            path.write_text(f"weights at {run.step}\n")
            run.save_checkpoint(path, move=True)


if __name__ == "__main__":
    main()
