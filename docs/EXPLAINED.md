# How Tokenling works — explained simply

## 1. What this project is

Tokenling is a tiny version of the kind of AI behind ChatGPT, built from scratch. It reads Shakespeare and learns one skill: guessing the next character of text. Do that guess over and over, and it "writes". We build it one piece at a time so every part is understood. Right now (Phase 0) only the workshop is set up: tools, tests and GitHub. The model itself starts in Phase 3.

## 2. The big picture

```
 your code (src/tokenling)  ──►  tests (tests/)  ──►  git (history)  ──►  GitHub (public copy + automatic checks)
          ▲
          │ uses
 libraries (PyTorch, NumPy, ...) installed by uv into .venv/
```

- **The code** (`src/tokenling/`) is the project itself. Today it's just a `tokenling` command with one subcommand, `info`. *Analogy:* the workshop bench where things get built.
- **The libraries** are code other people wrote that we reuse. PyTorch does the heavy math; NumPy handles arrays of numbers; matplotlib draws charts. *Analogy:* power tools you buy instead of building your own drill.
- **uv** installs Python and the libraries, and keeps them in a private folder, `.venv/`, inside the project. *Analogy:* a toolbox that belongs to this project only, so tools from other projects never get mixed in.
- **Tests** (`tests/`) are small programs that check our code does what we expect. *Analogy:* a checklist a pilot runs before take-off.
- **git** saves snapshots of the project ("commits"), so any version can be brought back. *Analogy:* save points in a video game.
- **GitHub** stores a copy online, shows it to the world and runs the tests automatically on every change.

## 3. How information flows

What happens when you type `uv run tokenling info`:
1. **uv** checks that `.venv/` matches `uv.lock` (installing anything missing), then runs the command inside it.
2. The command `tokenling` is defined in `pyproject.toml` (`[project.scripts]`) to call the function `main()` in `src/tokenling/cli.py`.
3. `main()` reads what you typed (`info`) and calls `cmd_info()`.
4. `cmd_info()` loads PyTorch and prints the versions and the number of CPU threads.

## 4. Tools we chose and why

| Tool | What it does, in plain words | Why we picked it | Not picked, and why |
|---|---|---|---|
| Python 3.13 | The programming language | All our libraries support it | 3.14/3.15: newer, but not every library lists them as supported yet |
| uv | Installs Python libraries and locks their exact versions | One fast tool; reproducible installs | pip + venv: more manual steps |
| PyTorch (CPU) | Math on big arrays + automatic calculus | The standard for learning and research | TensorFlow/JAX: less common for learning this |
| NumPy | Arrays of numbers | Used in the warm-up phases | — |
| matplotlib | Draws charts | Loss charts, heatmaps | — |
| pytest | Runs tests | Simplest, most popular | unittest: more boilerplate |
| ruff | Spots mistakes and tidies formatting | Very fast; one tool for both | flake8 + black: two tools |
| GitHub Actions | Runs the checks on GitHub's computers | Free for public repos | — |

## 5. What was built in each phase

### Phase 0 — Setup
**What it does now:** `uv run tokenling info` prints the Python and PyTorch versions. Tests check that PyTorch can multiply matrices and compute a gradient. GitHub runs these checks automatically.

**How it works, file by file:**

| File | Purpose |
|---|---|
| `pyproject.toml` | The project's "ID card": name, Python version, libraries, the `tokenling` command, settings for pytest and ruff |
| `uv.lock` | The exact version of every library (and of their libraries). Same lock → same install everywhere |
| `.python-version` | Tells uv to use Python 3.13 |
| `src/tokenling/__init__.py` | Marks the folder as a Python package; holds the version number |
| `src/tokenling/cli.py` | The `tokenling` command. New subcommands get registered in `build_parser()` |
| `tests/test_setup.py` | Checks PyTorch math and the `info` command |
| `.gitignore` | Things git must never save: the `.venv/`, data, training output, secrets |
| `.github/workflows/ci.yml` | The automatic checks GitHub runs |
| `.github/dependabot.yml` | Asks GitHub to suggest library updates |
| `CLAUDE.md`, `docs/*.md`, `.claude/commands/` | The project's memory and the `/start`, `/wrap-up`, `/explain` commands |

**Why it's built this way:**
- **The `src/` layout:** Python code inside `src/` can only be imported after it is installed. Tests use the code exactly the way a real user would, which catches packaging mistakes early.
- **CPU-only PyTorch:** your laptop has no NVIDIA GPU. The GPU version would be a multi-GB download for nothing.
- **Smart App Control:** this is a Windows 11 feature that blocks programs without a trusted digital signature. It blocked uv's own Python download, so we installed the official, signed Python from python.org instead. It also blocks PyTorch's main file; that decision is still open (see `docs/DECISIONS.md`, D-008).

**Try it yourself:**
```powershell
uv run tokenling --help
uv run ruff check .
uv run python -m pytest
```

## 6. How to make common changes

- **Add a library:** `uv add <name>` (this updates `pyproject.toml` and `uv.lock` together). Never edit versions by hand.
- **Add a `tokenling` subcommand:** in `src/tokenling/cli.py`, write a `cmd_<name>(args)` function and add a block for it in `build_parser()`. Add a test.
- **Remove a subcommand:** delete its block and function, delete its tests, run the tests.

## 7. If something goes wrong

| Problem | What it means | Fix |
|---|---|---|
| `An Application Control policy has blocked this file` | Smart App Control blocked an unsigned file | For `pytest.exe`: use `uv run python -m pytest`. For PyTorch: see D-008 |
| `uv` is not recognised | The terminal was opened before uv was installed | Close the terminal and open a new one |
| Red ✗ on GitHub | A check failed | Click the ✗, then "Details", and read the first red line |

## 8. Glossary

- **Branch:** a separate line of work in git. You experiment on it without touching `main`.
- **CI (Continuous Integration):** automatic checks that run every time code is pushed.
- **CLI (Command-Line Interface):** a program you use by typing commands, like `tokenling info`.
- **Commit:** a saved snapshot of the project in git, with a message saying what changed.
- **CPU / GPU:** the computer's general-purpose processor / a graphics chip that is much faster at the kind of math neural networks do.
- **Dependency:** a library our project needs.
- **Gradient:** how much an output changes when you nudge an input a little. Training uses gradients to know which way to adjust.
- **Library / package:** reusable code someone else wrote, installed with uv.
- **Lock file (`uv.lock`):** a list of the exact versions of every library, so installs are identical everywhere.
- **Pull request (PR):** a request to merge a branch into `main`, where changes are reviewed.
- **Repository (repo):** a project folder tracked by git; on GitHub it's the online copy.
- **Smart App Control:** a Windows 11 security feature that blocks programs that aren't signed or known to be safe.
- **Tensor:** PyTorch's name for an array of numbers with any number of dimensions (a number, a list, a table, a stack of tables…).
- **Test:** a small program that checks a piece of code gives the expected answer.
- **Virtual environment (`.venv/`):** a private folder of libraries for one project.
