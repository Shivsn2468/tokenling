# Project rules — Tokenling
@docs/GUARDRAILS.md
@docs/MEMORY.md

- Read docs/PLAN.md only for the phase being worked on.
- Tech stack: Python 3.13, PyTorch (CPU build), NumPy, matplotlib, tqdm, pytest, ruff, managed with uv.
  Library versions only from `uv.lock`. Add libraries with `uv add`, never by hand-editing versions.
- The user is learning. Explain every new idea once, in plain words; go deeper only when asked.
- Tasks marked 🧑 in PLAN.md are typed by the user: guide step by step and review, don't write the code for them.
- Tokenizers, models and CLI commands each register in one place (see PLAN.md §5). They depend only on
  shared core code (`config.py`, `data.py`), never on each other.
- Never commit secrets, data/, runs/, checkpoints or real personal data. Check `git status` before every commit.
- Load checkpoints only with `torch.load(..., weights_only=True)`.
- Commits use the GitHub noreply email (set in this repo's local git config), never a personal email.
- Default configs must train in about 30 minutes or less on the user's laptop CPU.
- After every task, update docs/EXPLAINED.md in beginner language.
- Before calling anything done: `uv run ruff check .`, `uv run ruff format --check .` and the tests must pass.
- Windows: run tests as `uv run python -m pytest` (Smart App Control blocks unsigned .exe launchers
  like `pytest.exe`). CI on Linux uses `uv run pytest`.
- Branches: `main` always works. Each phase gets a branch `phase-N-name`, merged by PR, then tagged `phase-N`.
