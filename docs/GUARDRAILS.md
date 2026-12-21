# Guardrails
1. Open and read a file before editing it. Never edit from memory.
2. Never invent functions, APIs, library versions, file paths or commands. If unsure, check the docs or the code, or ask.
3. If docs/MEMORY.md disagrees with the code, the code wins. Say so and fix MEMORY.md.
4. Work only on the task agreed at /start. Note other ideas under "Later" in MEMORY.md.
5. Write tests first for anything with rules or edge cases, then the code.
6. Done = tests pass + style checks pass + the user has confirmed it works.
7. Never delete or rewrite working code outside the task without asking.
8. Say "I'm not sure" instead of guessing.
9. Keep changes small. One task = one commit.
10. When the session gets long or you notice drift, suggest /wrap-up and a fresh session.
