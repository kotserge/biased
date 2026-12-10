# biased

A local, file-based run logger for machine learning projects, with a terminal explorer.

Note, this is a proof of concept tool mostly trimmed for my personal, hacky, use. 

## Installation

```bash
uv add "biased[tui] @ git+ssh://git@gitlab.kotchourko.space:2222/machine-learning/biased.git@v0.7.1"
```

Extras: `tui` (the terminal explorer), `lightning` (the Lightning adapter), `nvidia` (GPU samples through NVML).

## Usage

### Recording a run

```python
import biased

with biased.start(config=config, tags=["baseline"], directions={"val/loss": "min"}) as run:
    for step, batch in enumerate(loader, 1):
        run.log({"loss": loss}, step=step)
        if step % 1000 == 0:
            run.log({"val/loss": validate()}, step=step)
            run.save_checkpoint(checkpoint_path, monitor="val/loss")
    run.save_artifact("confusion.png")
```

A run is a directory `./runs/<id>/` (`$BIASED_ROOT` moves the root).
Besides metrics, checkpoints and artifacts, it records the config, provenance (process, git, packages, lock files), system samples and console output.
The git provenance holds a patch of the uncommitted changes; untracked files larger than `[collect.git] max_untracked_bytes` are only listed.
A root that biased creates holds a `.gitignore` that keeps it out of git; add a root that existed before to your own `.gitignore`.

A new checkpoint removes the older ones except the latest and, with `monitor`, the best; `keep=[biased.Keep.ALL]` keeps every one.
`save_checkpoint` copies its source; to save a large checkpoint without a copy, write it to `run.staging(name)` and pass `move=True`.

### Selecting a checkpoint

`at` selects a checkpoint everywhere: `"latest"` (the default), `"best"` (by the `monitor` value), or a step.
A checkpoint that does not exist raises `LookupError`.

```python
with biased.start(run_id=run_id, resume="best") as run:  # an existing id resumes
    model.load(run.resume_checkpoint)

with biased.start(kind="finetune", parents=[biased.Parent(run_id, at=5000)]) as child:
    model.load(child.parents[run_id])
```

Without `run_id`, a run takes its id from `$BIASED_RUN_ID`, else a new one, so a restarted job with the same variable resumes its run:

```bash
BIASED_RUN_ID=$(biased id) sbatch --requeue train.sh
```

`SIGTERM` ends a run `interrupted` at once, without a checkpoint.
To checkpoint before a time limit, have the scheduler send `SIGUSR1` (`[sdk] stop_signal`) ahead of it: `run.stop_requested` turns true, and the run ends `interrupted` once you save and leave the `with` block.
`session.checkpoint` of the Lightning adapter does this after the current batch; as the run holds the signal, Lightning's SLURM auto-requeue does not fire.

```python
for step in range(run.step + 1, steps + 1):
    train_step()
    if run.stop_requested:
        run.save_checkpoint(save(model), step=step)
        break
```

A job reaching its time limit is not requeued by `--requeue`; the job script requeues an interrupted run:

```bash
#SBATCH --signal=USR1@120  # to the job steps (srun), 2 minutes ahead; B:USR1 signals the batch shell only
srun python train.py
python -c 'import biased, os, sys; sys.exit(biased.load(os.environ["BIASED_RUN_ID"]).state != "interrupted")' \
  && scontrol requeue "$SLURM_JOB_ID"
```

### Lightning

```python
from biased.adapters import lightning

with lightning.start(run_id=run_id, config=config, directions={"val/loss": "min"}) as session:
    trainer = Trainer(logger=session.logger, callbacks=[session.checkpoint(monitor="val/loss")])
    trainer.fit(module, ckpt_path=session.run.resume_checkpoint)
```

`lightning.start` takes the arguments of `biased.start`; `session.checkpoint(every=1000)` saves by steps instead of after each validation.

### Reading runs

```python
biased.runs()  # a DataFrame, one row per run: identity, config, summary
run = biased.load("a23cf3")  # the id, or a unique part of it
run.metrics()  # a DataFrame, one row per log call
run.checkpoint(at="best").path  # the checkpoint's path; .step and .value too
run.artifact("confusion.png").path
run.summary(), run.config(), run.provenance(), run.system(), run.logs()
run.state, run.reason, run.tags, run.note, run.parents, run.children()
```

### Command line

```bash
biased id                  # a new run id
biased ls                  # one line per run under ./runs; filter with -w, sort with -s (-r: largest first)
biased show <id>           # state, lineage, provenance, summary, files and config
biased rm <id>...          # delete runs, after a confirmation (-y skips it, -f allows orphaning children)
biased tree [<id>]         # runs as trees of parents and children; with an id, only its trees
biased tag <id> <tag>...   # add tags to a run (-d removes them)
biased note <id> "<text>"  # set the note of a run ("" clears it)
biased reproduce <id>      # a git worktree at the run's commit with its uncommitted changes applied
biased sync host:runs      # copy new and changed runs from another root with rsync (--no-files: no checkpoints)
biased du [<id>...]        # disk usage per run: checkpoints, artifacts, logs and the rest
biased gc                  # delete staged and orphaned files of runs not running (--failed: failed runs' checkpoints too)
biased tui                 # browse and plot the runs
```

### Filtering runs

`biased ls -w` and the explorer's run filter (`/`) take the same query: words of the form `key<op>value` are terms every run must pass, the other words a regex over id, kind, tags and note.

```bash
biased ls -w "config.lr<1e-3 state=finished tags=sweep" -s summary.val/loss.best
```

Keys are `id`, `kind`, `state`, `created`, `tags`, `note`, `parents`, `config.<key>` and `summary.<metric>.<last|best|last_step|best_step>`, as `biased.runs()` names its columns.
Operators are `=`, `!=`, `<`, `<=`, `>`, `>=` and `~` (regex search); two numbers compare as numbers, anything else as text, case ignored.
A list such as `tags` passes when an item does, and `!=` when none equals; a run without the key fails the term.

### Runs on another machine

`biased sync` copies runs from a cluster's root into the local one and never deletes; run it again to update them.
A copied run that is still running shows as dead once its last copied heartbeat is older than the heartbeat timeout; the next sync revives it.

### Settings

The packaged `src/biased/defaults.toml`, shadowed by the file `$BIASED_SETTINGS` names, else `~/.config/biased/settings.toml`:

```toml
[store]
keep_checkpoints = ["all"]   # keep every checkpoint
```

## Testing

For testing:

```sh
uv run python tests/demo.py runs-demo
uv run biased tui --root runs-demo
uv run python tests/demo.py runs-demo --live   # in a second terminal
```

## Structure

```
src/biased/
├── core/       # the run directory format: layout, schema, rules, settings, plugin lookup
├── collect/    # provenance providers, system probes and console captures (biased.collect.api)
├── store/      # recording a run directory (RunWriter) and reading it back (RunReader, Index)
├── sdk/        # the Python API: Run, and load, find, runs as pandas
├── adapters/   # framework adapters: Lightning
├── tui/        # the terminal explorer
└── cli/        # the biased command
```
