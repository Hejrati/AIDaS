# Tests

Run commands from the repository root, using the same Python environment as the
application:

```powershell
python -m unittest discover -s tests -t . -v
```

The `-t .` option gives tests their full package names, such as
`tests.ui.test_ui_splash`, and keeps shared fixture imports consistent. The
release workflow uses the same discovery and assertions. Its runner collects
cyclic garbage on the main thread between tests, so stale Tk objects from a
previous test cannot be finalized by a later test's background worker.

## Organization

| Folder | Coverage |
| --- | --- |
| `ai/` | Inference, worker commands, and worker integration |
| `app/` | Application composition, interface switching, startup, and status |
| `canvas/` | Image canvas zoom and redraw behavior |
| `core/` | Configuration, display geometry, filesystem, process cancellation, and instance locking |
| `data/` | Analyze export and SDB parsing/metadata |
| `processing/` | Bright-pixel detection and retinal cropping |
| `release/` | Packaging, installer, version, and release workflow contracts |
| `services/` | Measurement compilation, R package/script helpers, and updates |
| `steps/step1/` ... `steps/step5/` | Workflow behavior and handoffs for each step |
| `ui/` | Shared controls, menus, dialogs, tabs, themes, and rendering |
| `support/` | Shared synthetic data, headless fixtures, paths, and runtime discovery |
| `r/` | Standalone R numerical and output regression scripts |

Group by the behavior under test. Import reusable fixtures from `tests.support`,
not from another `test_*.py` module. `tests.support.paths.PROJECT_ROOT` locates
assets and subprocess working directories independently of test nesting.

## Shared UI and workflow checks

Pull requests and pushes to main run Ruff on the shared UI, workflow steps, and their tests.
To reproduce that check locally, use Ruff in a development environment.

```powershell
python -m pip install ruff==0.12.0
python -m ruff check --isolated --target-version py311 aidas/ui aidas/steps tests/ui tests/steps
```

Run the suites one at a time on a desktop.

```powershell
python -m unittest discover -s tests/ui -t .
python -m unittest discover -s tests/steps -t .
```

Keep other GUI tests idle while they run so keyboard focus stays in the test window.

## Focused runs

```powershell
python -m unittest tests.ui.test_ui_splash -v
python -m unittest discover -s tests/steps/step2 -t . -v
python -m unittest discover -s tests/processing -t . -v
```

Folders describe features, not execution requirements. Some modules combine
headless checks with GUI or integration tests. GUI cases require a working Tk
installation and desktop; Windows caption tests additionally require Windows.
Tests with unavailable optional runtimes may skip, as reported by unittest.

## Debugging a Step 1 scan in VS Code

In **Run and Debug → Breakpoints**, keep **Uncaught Exceptions** enabled.
Enable **User Uncaught Exceptions** to catch failures that escape into Tk.
**Raised Exceptions** pauses before Python runs a matching handler. Turn it
off for routine debugging or press **F5** to continue through a handled event.

| Event | What to check |
| --- | --- |
| `FileNotFoundError` for `.aidas-crop.json` | A new SDB folder has no crop record. Step 1 skips verification until the record and both Light files are present. If a saved crop lost its record, restore the matching files together or use **Crop & Scale** again. Back up any previous outputs before replacing them. |
| `queue.Empty` in a worker poll | The UI checked before the worker posted its result. The next poll retries. If the UI reports a failed scan, inspect `_sdb_scan_error` in `_poll_sdb_scan`. |
| `GeneratorExit` in a generator expression | A search such as `any()` or `next()` finished early. Python closes the generator automatically. No action is needed. |
| Tk `invalid command name` in an `after` script | A timer outlived its widget. Cancel pending layout work before destroying the widget. Only CustomTkinter windows need a second icon or caption update. |
| `TclError` loading `init.tcl` or `tk.tcl` | Check that the selected Python environment can load Tk from the desktop with `python -m tkinter`. If this works, compare the failing test runner's interpreter and access to the Tcl/Tk library directories. |

Check `~/.aidas/diagnostics/session.log` for uncaught errors and error dialogs.
Run `python -m unittest tests.steps.step1.test_crop_metadata -v` to check
missing, incomplete and changed crops without modifying the example folders.

## R integration

The Python R integration checks use R 3.3.1. They respect an explicit
`R_LIBS_USER` override; otherwise they use AIDaS's configured managed package
library, following the same default and legacy-path policy as the application.
These checks do not install packages or change application preferences.
Set `AIDAS_R331_PATH` when R is not
installed in the usual Windows location or available through `PATH`:

```powershell
$env:AIDAS_R331_PATH = 'C:\Program Files\R\R-3.3.1\bin\x64\Rscript.exe'
python -m unittest tests.steps.step3.test_step3_r331_integration -v
```

The release workflow sets `AIDAS_REQUIRE_R331_INTEGRATION=1` after installing the
required R packages, so missing integration prerequisites fail the release check
instead of silently skipping it.

The following R scripts are separate regression checks and are not discovered
by Python's unittest runner. Run them from the repository root with the required
R packages installed:

```powershell
$env:AIDAS_R331_PATH = 'C:\Program Files\R\R-3.3.1\bin\x64\Rscript.exe'
& $env:AIDAS_R331_PATH --vanilla tests/r/step3_optimization_kernels.R
& $env:AIDAS_R331_PATH --vanilla tests/r/step3_lateral_registration.R
& $env:AIDAS_R331_PATH --vanilla tests/r/step3_output_optimization.R
```

Generated `__pycache__` directories and `.pyc` files are disposable. Optional or
platform-specific regression sources should be retained when they still cover
supported application behavior.
