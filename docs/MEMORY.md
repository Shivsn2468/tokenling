# Memory — last updated 2026-12-21

## Current phase and task
Phase 0 — Setup. Almost done. Blocked on decision D-008 (how to run PyTorch with Smart App Control on).

## Working now
- uv 0.14.0 (winget) and Python 3.13.17 (python.org, signed) are installed.
- `uv sync` installs everything; versions locked in `uv.lock` (torch 2.16.0+cpu, numpy 2.5.5, matplotlib 3.11.2).
- `tokenling` package in `src/tokenling/` with a CLI (`cli.py`) and one command: `info`.
- Tests in `tests/test_setup.py`. ruff check and format pass.
- NumPy and matplotlib import fine on the laptop.
- Public repo https://github.com/Shivsn2468/tokenling, branch `main`. CI is green (ruff + 4 tests on Linux).
- Dependabot version updates run (uv + github-actions, monthly). Labels bug/feature/idea exist.

## Half-done
- User must switch on Dependabot alerts in the GitHub repo settings.
- Tag `phase-0` once the tests pass on the laptop too.

## Known bugs / blockers
- **Smart App Control blocks PyTorch** on Windows (`torch/_C.cp313-win_amd64.pyd`), so `tokenling info`
  and the torch tests fail locally. Options: WSL2, turn off SAC, or the cloud (D-008).
- SAC also blocks uv's `.exe` launchers (e.g. `pytest.exe`): use `uv run python -m pytest`.
- In Claude's own shell, PATH may need refreshing after installs. uv lives at
  `%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe`.

## Next step
User decides D-008. Then make the tests pass on the laptop, confirm the green CI check, and tag `phase-0`.

## Later (ideas, not now)
- (none yet)
