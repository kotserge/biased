# biased

## Installation

```bash
uv add "biased[tui] @ git+ssh://git@gitlab.kotchourko.space:2222/machine-learning/biased.git@v0.2.0"
```

Extras: `tui` (the terminal explorer), `lightning` (the Lightning adapter), `nvidia` (GPU samples through NVML).

## Usage

```python
import biased

with biased.Run(config=config, tags=["baseline"], directions={"loss": "min"}) as run:
    for step, batch in enumerate(loader, 1):
        run.log({"loss": loss}, step=step)
    run.store(checkpoint, "checkpoint")

biased.load(run.id).metrics()  # a DataFrame; biased.runs() has one row per run
```

```bash
biased ls              # one line per run under ./runs
biased show <id>       # state, lineage, provenance, summary, files and config
biased tui             # browse and plot the runs
```

Settings are the packaged `src/biased/defaults.toml`, shadowed by the file `$BIASED_SETTINGS` names, else `~/.config/biased/settings.toml`.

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
