# Decisions

## D-001 — Project name, license, credits (2026-12-21)
Decision: The project is called **Tokenling** (repo and package `tokenling`), uses the **MIT** license, and credits Karpathy's "Let's build GPT" and "Attention Is All You Need" in the README.
Why: The user chose the name. MIT is the simplest permissive license for a public learning project.
Alternatives considered: Apache 2.0 (extra patent text not needed), GPL (forces reusers to open-source their code, stricter than needed).

## D-002 — uv for Python and libraries (2026-12-21)
Decision: Use uv (0.14.0, installed with winget) to manage the environment and lock versions in `uv.lock`.
Why: One tool, fast, keeps everything inside the project, exact versions are reproducible.
Alternatives considered: python.org + pip + venv (more steps, no lock file by default).

## D-003 — Python from python.org, not uv's own download (2026-12-21)
Decision: Use the official, signed Python 3.13 from python.org (installed with `winget install Python.Python.3.13`). uv finds and uses it.
Why: Windows **Smart App Control** is on and blocked the unsigned Python build that `uv python install` downloads (error 0xc0e90002).
Alternatives considered: turning off Smart App Control (weakens security, possibly hard to turn back on).

## D-004 — CPU-only PyTorch from the PyTorch index (2026-12-21)
Decision: `pyproject.toml` points `torch` at `https://download.pytorch.org/whl/cpu`.
Why: The laptop has no NVIDIA GPU, and the default Linux build used by CI is several GB of GPU code we don't need.
Alternatives considered: default PyPI torch (huge download on CI). For the Colab phase we'll revisit.

## D-005 — Commits use the GitHub noreply email (2026-12-21)
Decision: This repo's local git config uses `Shivsn2468 <369564706+Shivsn2468@users.noreply.github.com>`.
Why: The repo is public; commit emails are visible to everyone. The noreply address keeps the personal email private.
Alternatives considered: personal email (would be public).

## D-006 — Phase 0 goes straight to `main` (2026-12-21)
Decision: Phase 0's first commit goes directly on `main`. From Phase 1 on, each phase has its own branch and PR.
Why: A branch needs a `main` to branch from, and there is nothing to review before the first commit exists.
Alternatives considered: none.

## D-007 — Run tests with `python -m pytest` on Windows (2026-12-21)
Decision: On this laptop, run `uv run python -m pytest` instead of `uv run pytest`.
Why: Smart App Control blocks the small unsigned `pytest.exe` launcher that uv creates. `python -m` runs the same thing through the signed `python.exe`.
Alternatives considered: none needed. CI (Linux) uses `uv run pytest`.

## D-008 — How to run PyTorch with Smart App Control on (2026-12-21) — **OPEN**
Problem: Smart App Control also blocks PyTorch's main library file (`torch/_C.cp313-win_amd64.pyd`), so PyTorch can't run on Windows directly. NumPy and matplotlib load fine.
Options: (a) WSL2 (Linux inside Windows), keeping Smart App Control on; (b) turn off Smart App Control; (c) work fully in the cloud.
Decision: waiting for the user.
