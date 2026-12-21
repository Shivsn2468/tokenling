1. Tick finished tasks in docs/PROGRESS.md.
2. Rewrite docs/MEMORY.md (under 150 lines) to match the code as it is now.
3. Add any new decisions to docs/DECISIONS.md.
4. Update docs/EXPLAINED.md for everything built this session.
5. Add one dated line to docs/SESSION_LOG.md.
6. Run the checks: `uv run ruff check .`, `uv run ruff format --check .` and
   `uv run python -m pytest`. If any fail, tell me instead of committing.
7. Run `git status` and make sure nothing secret or large (data/, runs/, checkpoints) is staged.
8. Commit with a clear message and push to GitHub.
9. Tell me in 3 lines what was saved and what the next task is.
