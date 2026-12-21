# Progress

## Phase 0 — Setup
- [x] Install uv
- [x] Install Python 3.13 (official python.org build; see D-003)
- [x] Project skeleton (`pyproject.toml`, `src/tokenling/`, `tests/`)
- [x] Add PyTorch (CPU), NumPy, matplotlib, tqdm, pytest, ruff; lock versions
- [ ] "Hello" tests that prove PyTorch works (IN PROGRESS: written; blocked on the laptop by Smart App Control, see D-008)
- [x] `.gitignore`, `LICENSE`, starter `README.md`
- [x] Memory files: `CLAUDE.md`, PROGRESS, MEMORY, DECISIONS, GUARDRAILS, SESSION_LOG, EXPLAINED
- [x] Slash commands: `/start`, `/wrap-up`, `/explain`
- [x] `git init`, first commit
- [x] `gh auth login` (already signed in as Shivsn2468)
- [x] Create the public repo with `gh repo create` and push (https://github.com/Shivsn2468/tokenling)
- [x] GitHub Actions workflow (ruff + pytest), read-only permissions: green, 4 tests pass
- [ ] Dependabot config (done) + user switches on Dependabot alerts in repo settings
- [x] Issue labels `bug`, `feature`, `idea`
- [ ] Decide how to run PyTorch locally (D-008), then tests pass on the laptop

## Phase 1 — Math and PyTorch warm-up
- [ ] `learn/01_tensors.py`
- [ ] `learn/02_matmul.py`
- [ ] `learn/03_softmax_and_loss.py`
- [ ] Math cheat-sheet in EXPLAINED.md

## Phase 2 — Gradients by hand
- [ ] `learn/04_gradients_by_hand.py`: `Value` class with backprop
- [ ] Train a tiny neuron with it
- [ ] Compare with PyTorch autograd
- [ ] Tests: gradients match PyTorch

## Phase 3 — Data and the character tokenizer
- [ ] Download and cache Tiny Shakespeare
- [ ] `CharTokenizer` + tokenizer registry
- [ ] Train/validation split
- [ ] `get_batch()`
- [ ] `tokenling data` command
- [ ] Tests: round-trip, shapes, shifted targets

## Phase 4 — Bigram baseline + training loop
- [ ] Settings files (`config.py`, `configs/bigram.toml`)
- [ ] `BigramModel`
- [ ] Training loop with validation loss
- [ ] Overfit-one-batch check
- [ ] Loss chart + saved settings and metrics
- [ ] Basic `tokenling generate`
- [ ] Tests: shapes, starting loss ≈ 4.17, overfit

## Phase 5 — Self-attention
- [ ] `learn/05_attention_step_by_step.py`
- [ ] One attention head
- [ ] "No peeking" test
- [ ] Single-head model beats bigram

## Phase 6 — The full transformer
- [ ] Multi-head attention
- [ ] Feed-forward layer
- [ ] Transformer block
- [ ] `GPT` model, registered as `gpt`
- [ ] `configs/tiny.toml`
- [ ] Tests: shapes, parameter count, no peeking

## Phase 7 — Training properly
- [ ] Checkpoints (every N steps + best)
- [ ] `--resume`
- [ ] Learning-rate warmup + cosine decay
- [ ] Gradient clipping
- [ ] Speed metrics + thread-count test
- [ ] `configs/small.toml` (~30 min)
- [ ] Experiments table in README
- [ ] Tests: checkpoint round-trip, resume step

## Phase 8 — Generating text
- [ ] `generate` options: prompt, length, temperature, top-k, seed
- [ ] Clear error messages
- [ ] Tests: length, seed, temperature → 0

## Phase 9 — Attention heatmap
- [ ] Capture attention weights
- [ ] `tokenling attention` command
- [ ] Heatmaps in README

## Phase 10 — Bigger run on Colab
- [ ] GPU-aware `device`
- [ ] `notebooks/colab_train.ipynb`
- [ ] `configs/colab.toml`
- [ ] Compare with laptop run

## Phase 11 — Own BPE tokenizer
- [ ] `BPETokenizer`
- [ ] Register as `bpe` + config
- [ ] Tests: round-trip on any text
- [ ] Compare with character model

## Phase 12 — Web page
- [ ] Re-check Gradio version
- [ ] `web` dependency group
- [ ] `tokenling web` command
- [ ] localhost only

## Phase 13 — Polish
- [ ] README: diagram, results, samples, learning journal
- [ ] Clean up comments and docstrings
- [ ] Final test run, tag `v1.0`
