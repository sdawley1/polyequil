# Logging and debugging

## Logging

`polyequil` logs through the standard `logging` module. Each module asks for
its own logger, `logging.getLogger(__name__)`, so every logger name starts
with `polyequil.`. The library never configures logging and never prints.
Importing `polyequil` adds only a `NullHandler` to the `polyequil` logger and
leaves the root logger alone. Until an application configures logging, the
records go nowhere.

| Logger | Level | Record |
|---|---|---|
| `polyequil.ensemble` | DEBUG | the plan of an evaluation (observable, task count, replicas × slices, execution mode); one line per time slice when it has been reduced across replicas |
| `polyequil.reference` | INFO | the folder whose copy of a reference set was found and verified; each file downloaded |
| `polyequil.io.lammps` | INFO | the frames `convert_lammps` wrote, and where the image flags came from |

### From the console commands

Every `polyequil-*` command takes `-v`/`--verbose`, and the flag may be
repeated. Without it, the command shows WARNING and above. `-v` adds INFO and
`-vv` adds DEBUG. Records go to stderr, formatted as
`LEVEL logger: message`. The progress lines a command prints still go to
stdout. In `polyequil-study` the flag comes before the subcommand:
`polyequil-study -v plan study.toml`.

```bash
polyequil-artifacts-analyse -vv runs/artifacts --window 10 100 --k-fit 1.0
```

### From a script or a notebook

Configure logging in your own code:

```python
import logging

logging.basicConfig(level=logging.WARNING)            # everything else quiet
logging.getLogger("polyequil").setLevel(logging.DEBUG)  # polyequil in detail
```

To see only one module, set the level of that module's logger, for example
`logging.getLogger("polyequil.reference").setLevel(logging.INFO)`.

## Debugging

- **Drop into the debugger on a failure.** `uv run pytest --pdb` stops at the
  first failing assertion or exception. `uv run pytest -x --pdb -k name` runs
  one test. Inside your own code, `breakpoint()` stops at that line. Never
  commit it.
- **See the log records of a test.** pytest captures log records and shows
  them with a failure. To watch them live, use
  `uv run pytest --log-cli-level=DEBUG -k name`. A test that checks a record
  uses the `caplog` fixture:
  `caplog.set_level(logging.DEBUG, logger="polyequil")` and then
  `caplog.records`, as in `tests/test_ensemble.py`.
- **Reproduce a Hypothesis failure.** Hypothesis prints the falsifying
  example. Pin it with `@example(...)` (`testing.md` §4) and debug that case
  alone.
- **Worker processes.** Under `ExecutionPolicy("outer")`, observables run in
  spawned processes, where `pdb` cannot reach. Reproduce with the default
  serial policy first. Serial and outer results are bit-identical, so a bug
  in an observable shows up in both.
