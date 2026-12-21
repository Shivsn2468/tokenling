# Tokenling — Project plan

> Status: **APPROVED** on 2026-12-21. Changes since approval are recorded in `docs/DECISIONS.md`.
> Last updated: 2026-12-21

---

## 1. Overview

**Name:** **Tokenling**, a small creature made of tokens. The GitHub repository and the Python package are both called `tokenling`, and the command you type is `tokenling`.

**What we're building:** a small GPT-style language model written from scratch in Python. It reads a lot of text (Shakespeare), learns to guess the next character, and can then write new text in the same style. We build it in small phases. Each phase teaches one idea and ends with something you can run yourself.

**Why:** to learn how transformers really work, the design behind ChatGPT and other modern AI models, by building every part ourselves. The finished project goes on GitHub as a public portfolio piece.

**A note on scale:** real GPTs have billions of parameters and train for weeks on thousands of GPUs. Ours has about 1–10 million parameters and trains in minutes on your laptop. The ideas and the code structure are the same; only the size differs.

### Decisions made so far

| # | Topic | Decision |
|---|---|---|
| 1 | Your background | Knows Python well (incl. classes). Has seen matrix multiplication and most math, but needs a refresher. Explain once, go deeper on request. |
| 2 | Who writes code | **Mix.** Claude writes setup, plumbing and tests. **You type the core ideas** (attention, transformer block, training loop), with step-by-step guidance and review. |
| 3 | Library | **PyTorch**, plus one optional phase that builds "learning by gradients" by hand so you see what PyTorch does for you. |
| 4 | Where training runs | **Your laptop (CPU)** for everything. **Google Colab (free GPU)** for one bigger optional run later. |
| 5 | Python install | **uv** (installs Python and the libraries, kept inside this project). |
| 6 | Training text | **Tiny Shakespeare** (~1 MB, public domain). |
| 7 | How you use the model | **Terminal command** now; **small web page** in a later phase. |
| 8 | GitHub | **Public** repository. |
| 9 | Extra ideas | All 8 accepted: loss charts, "no peeking" tests, settings file, save/resume, overfit-one-batch check, attention heatmap, own BPE tokenizer, learning journal README. |
| 10 | Name | **Tokenling** (repo and package: `tokenling`) |
| 11 | License | **MIT** |
| 12 | Credit | README credits Andrej Karpathy's *"Let's build GPT"* and the paper *"Attention Is All You Need"* (Vaswani et al., 2017) |

### Your laptop (checked 2026-12-21)

| Item | Value |
|---|---|
| OS | Windows 11 Home |
| CPU | Intel Core i5-1135G7 (4 cores, 8 threads) |
| RAM | 16 GB |
| GPU | No NVIDIA GPU → training runs on the CPU |
| Git / GitHub CLI | Installed (git 2.56.1, gh 2.108.0) |
| Python | Not installed yet → uv installs it in Phase 0 |

---

## 2. Design principles

1. **Understand every line.** No black boxes. If we use a ready-made PyTorch piece (like `nn.Linear`), we first build or explain what it does.
2. **Small steps that work.** Each phase ends with something runnable. We never have a long stretch where "nothing works yet".
3. **Simple first, then better.** First a very simple model (bigram), then attention, then the full transformer. You see why each upgrade helps, because the loss goes down.
4. **Measure, don't guess.** Every training run saves a loss chart and its settings, so runs can be compared fairly.
5. **One change at a time.** Experiments change one setting in the settings file, so you know what caused the difference.
6. **Laptop-friendly.** Default settings train in under ~30 minutes on your CPU.
7. **Readable over clever.** Clear names, short functions, comments that explain *why*. This code is meant to be read and learned from.
8. **Modular.** Tokenizers, models and commands are separate pieces registered in one place, so one can be added or removed without breaking the rest.

---

## 3. Tech stack

Versions checked on PyPI on 2026-12-21. The exact versions get locked in `uv.lock` in Phase 0; that file is the source of truth after that.

| Layer | Choice | Current version | Why |
|---|---|---|---|
| Language | **Python 3.13** | 3.13.18 | Supported by every library we need, including Gradio (the later web page). 3.14/3.15 are newer, but not all of our libraries list them as supported yet. |
| Installer / environment | **uv** | 0.14.0 | One tool installs Python, creates the project's private environment and locks exact versions. Fast and beginner-friendly. |
| Neural networks | **PyTorch** (CPU build) | 2.16.0 | The standard library for research and learning. It does calculus automatically ("autograd"). |
| Number arrays | **NumPy** | 2.5.5 | Used in the math warm-up and the hand-built gradient phase. |
| Charts | **matplotlib** | 3.11.2 | Loss charts and attention heatmaps saved as PNG images. |
| Progress bars | **tqdm** | 4.70.2 | Shows training progress in the terminal. |
| Settings files | **TOML** (built into Python via `tomllib`) | — | Human-readable settings files; no extra library needed. |
| Tests | **pytest** | 9.2.0 | The most common Python test tool; simple to write tests with. |
| Code style checker | **ruff** | 0.17.8 | Catches mistakes and keeps formatting consistent, in one fast tool. |
| Automatic checks | **GitHub Actions** | — | Runs tests on every push, for free on public repos. |
| Later: web page | **Gradio** | 6.34.0 (re-check then) | Builds a simple web page around a Python function in a few lines. Added only in Phase 12, as an optional extra. |
| Later: big run | **Google Colab** | — | Free GPU in the browser. Needs a Google account. |

---

## 4. Architecture

### 4.1 How a GPT works, in one picture

```mermaid
flowchart LR
    A["Text<br/>'To be or not'"] --> B["Tokenizer<br/>text → numbers"]
    B --> C["Token IDs<br/>[20, 15, 1, 2, ...]"]
    C --> D["Embeddings<br/>each ID → a list of numbers<br/>(+ position info)"]
    D --> E["Transformer blocks × N<br/>attention: look at earlier tokens<br/>feed-forward: think about it"]
    E --> F["Output layer<br/>a score for every possible<br/>next token"]
    F --> G["Softmax<br/>scores → probabilities"]
    G -->|training| H["Loss<br/>how wrong was the guess?"]
    H --> I["Optimizer<br/>nudge the weights to be<br/>less wrong next time"]
    I -.-> D
    G -->|generating| J["Pick next token,<br/>add it, repeat"]
    J -.-> C
```

- **Training:** show the model real text, let it guess each next character, measure how wrong it was (the *loss*), and adjust its internal numbers (*weights*) a tiny bit. Repeat thousands of times.
- **Generating:** give it a start like `ROMEO:`. It predicts the next character, adds it, and repeats.

### 4.2 Code layout

```
MiniGPT/   (your local folder; the GitHub repo is called tokenling)
├── CLAUDE.md                  # permanent rules Claude reads every session
├── README.md                  # the GitHub front page + learning journal
├── LICENSE                    # MIT (see open questions)
├── pyproject.toml             # project info + library list
├── uv.lock                    # exact locked versions (source of truth)
├── .python-version            # tells uv to use Python 3.13
├── .gitignore                 # what git must never save
├── .github/
│   ├── workflows/ci.yml       # automatic checks on GitHub
│   └── dependabot.yml         # security update alerts
├── .claude/commands/          # /start, /wrap-up, /explain
├── configs/                   # settings files (one per experiment)
│   ├── bigram.toml
│   ├── tiny.toml              # fast: trains in a few minutes
│   └── small.toml             # better: ~30 min on your laptop
├── docs/                      # plan, progress, memory, decisions, explanations
│   └── images/                # charts used in README/EXPLAINED
├── learn/                     # warm-up scripts (math refresher, gradients by hand)
├── src/tokenling/               # THE PROJECT ITSELF
│   ├── cli.py                 # the `tokenling` command and its subcommands
│   ├── config.py              # reads and checks settings files
│   ├── data.py                # download text, split, make batches
│   ├── tokenizers/
│   │   ├── __init__.py        # tokenizer registry (one place to add/remove)
│   │   ├── char.py            # character tokenizer
│   │   └── bpe.py             # word-piece tokenizer (later phase)
│   ├── model/
│   │   ├── __init__.py        # model registry
│   │   ├── bigram.py          # simplest baseline model
│   │   ├── attention.py       # self-attention (you type this)
│   │   ├── block.py           # transformer block (you type this)
│   │   └── gpt.py             # the full model
│   ├── train.py               # training loop, evaluation, checkpoints
│   ├── generate.py            # text generation + sampling
│   └── viz/                   # loss charts, attention heatmaps
├── notebooks/
│   └── colab_train.ipynb      # later: GPU run on Colab
├── tests/                     # automatic checks (pytest)
├── data/                      # downloaded text   (NOT saved to git)
└── runs/                      # checkpoints, charts per run (NOT saved to git)
```

**Why `src/tokenling/`?** It's the standard Python layout for a package. Tests import the code the same way any user would, which catches mistakes early.

### 4.3 The commands you'll run (built up over the phases)

| Command | What it does | Arrives in |
|---|---|---|
| `uv run tokenling data` | Downloads the text, shows vocabulary and a sample batch | Phase 3 |
| `uv run tokenling train --config configs/tiny.toml` | Trains a model, saves checkpoints and a loss chart | Phase 4 |
| `uv run tokenling train --resume runs/<name>` | Continues an interrupted run | Phase 7 |
| `uv run tokenling generate --run runs/<name> --prompt "ROMEO:"` | Writes new text | Phase 4 (basic), Phase 8 (full options) |
| `uv run tokenling attention --run runs/<name> --text "..."` | Saves an attention heatmap | Phase 9 |
| `uv run tokenling web --run runs/<name>` | Opens the web page | Phase 12 |
| `uv run pytest` | Runs all automatic tests | Phase 0 |

---

## 5. How features are added or removed

There are three kinds of "feature" in this project. Each is registered in exactly **one** place.

| Kind | Registered in | Examples |
|---|---|---|
| Tokenizer | `src/tokenling/tokenizers/__init__.py` (a dictionary `TOKENIZERS = {"char": CharTokenizer, ...}`) | `char`, `bpe` |
| Model | `src/tokenling/model/__init__.py` (`MODELS = {"bigram": ..., "gpt": ...}`) | `bigram`, `gpt` |
| Command | `src/tokenling/cli.py` (one `add_parser` line per subcommand) | `train`, `generate`, `attention`, `web` |
| Optional extra | `pyproject.toml` dependency groups | `web` group (Gradio) |

Settings files pick a tokenizer and a model by name, e.g. `tokenizer = "char"`, `model = "gpt"`.

**To add one** (e.g. a new tokenizer):
1. Open an issue on GitHub labelled `feature`.
2. Create the file (e.g. `tokenizers/bpe.py`) with the same methods as the others (`encode`, `decode`, `vocab_size`, `save`, `load`).
3. Add one line to the registry.
4. Add tests in `tests/`.
5. Update `PLAN.md`, `PROGRESS.md` and `EXPLAINED.md`.

**To remove one:**
1. Delete its line from the registry.
2. Delete its file and its tests.
3. Search the `configs/` folder for its name and change any settings file that uses it.
4. Run `uv run pytest`. If everything passes, nothing else depended on it.

**Rule:** features only depend on shared core code (`config.py`, `data.py`), never on each other.

---

## 6. Security and privacy

This project has very few security risks: no accounts, no passwords, no personal data, no server. The ones that do exist:

| Risk | Protection |
|---|---|
| Secrets in git | No secrets are needed at all. `.gitignore` excludes `.env`, keys and local config anyway. Before every commit, Claude checks what's staged. |
| Malicious checkpoint files | PyTorch model files can contain hidden code. We always load with `torch.load(..., weights_only=True)`, which refuses to run code. We only load files we made. |
| Big or private files on GitHub | `data/`, `runs/` and `.venv/` are ignored by git. Only small sample charts go in `docs/images/`. |
| Unsafe or broken libraries | Exact versions locked in `uv.lock`. Dependabot alerts turned on in GitHub settings (you click this once). |
| GitHub Actions doing too much | The workflow gets read-only permission (`permissions: contents: read`). |
| Copyright | Tiny Shakespeare is public domain. Any later dataset must be free to share. The model's output isn't copied text. |
| Web page exposed to the internet (later) | Gradio runs on `localhost` only (your own computer), and never with a public share link unless you decide to. |
| Colab (later) | Never paste a GitHub token or password into a notebook. The notebook downloads the public repo, so no login is needed. |

**What this does *not* protect against:** the model can produce odd or nonsensical text. It's a learning toy and isn't filtered or "safe" the way real chatbots are. It shouldn't be used for anything important.

---

## 7. Performance, battery and cost

- **Cost:** free. Every tool is free, GitHub Actions is free for public repos, and Colab has a free tier.
- **CPU training is slow, so we keep models small.** The `tiny` config targets about 5 minutes, `small` about 30 minutes. If your laptop is slower than expected, we shrink them.
- **Battery:** training uses 100% of the CPU. **Plug in the laptop** for training runs. The laptop will get warm and the fan will spin; that's normal.
- **No wasted work:** we evaluate on validation data every N steps (not every step), download the dataset once and cache it, and run nothing in the background.
- **Threads:** PyTorch uses your 4 cores; we'll test whether 4 or 8 threads is faster on your CPU.
- **How we measure:** every run prints and saves **time per step (ms)**, **tokens per second**, **parameter count** and **final train/validation loss** into `runs/<name>/metrics.json`. The README compares runs in a table.
- **CI speed:** GitHub Actions installs the **CPU-only** PyTorch build (the normal Linux one is several GB because it includes GPU code). I'll check the exact uv setting for this in Phase 0.

---

## 8. UI and UX

There is no app screen at first; the "UI" is the terminal and the charts.

**Terminal rules**
- Every command has `--help` with plain-English descriptions.
- Progress bar during training, with current loss and time left.
- Errors in plain words that say how to fix the problem, e.g. "No checkpoint found in runs/tiny-01. Did you train it first? Try: uv run tokenling train --config configs/tiny.toml".
- Each run gets its own folder with a readable name (e.g. `runs/2026-12-22_tiny`).

**Charts**
- Clear title, labelled axes with units, a legend.
- Color-blind-safe colors; train vs validation lines also differ by line style (solid vs dashed), not only color.
- Saved as PNG at a readable size.

**Web page (Phase 12)**
- One screen: a prompt box, sliders (length, temperature, top-k), a Generate button and the output text.
- Gradio's built-in light and dark themes; readable font size; works with the keyboard.
- Helpful states: "Load a trained run first", and a spinner while generating.

---

## 9. Phases

**Legend for "who types":** 🧑 = you type it (I guide and review) · 🤖 = I write it and explain · 🤝 = together.

Each phase lives on its own git branch (e.g. `phase-3-data`) and is merged into `main` with a pull request, then tagged (`phase-3`).

### Phase 0 — Setup
**Goal:** a working, empty project on GitHub with tests running automatically.
**You'll learn:** what uv, a virtual environment, git, a repository, a branch, a PR and CI are.
- [ ] Install uv (one command, I give it to you) 🧑
- [ ] Let uv install Python 3.13 🤖
- [ ] Create project skeleton (`pyproject.toml`, `src/tokenling/`, `tests/`, folders) 🤖
- [ ] Add PyTorch (CPU), NumPy, matplotlib, tqdm, pytest, ruff; lock versions 🤖
- [ ] One "hello" test that proves PyTorch works 🤖
- [ ] `.gitignore`, `LICENSE`, starter `README.md` 🤖
- [ ] Memory files: `CLAUDE.md`, `docs/PROGRESS.md`, `MEMORY.md`, `DECISIONS.md`, `GUARDRAILS.md`, `SESSION_LOG.md`, `EXPLAINED.md` 🤖
- [ ] Slash commands: `/start`, `/wrap-up`, `/explain` 🤖
- [ ] `git init`, first commit 🤖
- [ ] You sign in: `gh auth login` 🧑
- [ ] Create the public repo with `gh repo create` and push 🤖
- [ ] GitHub Actions workflow (ruff + pytest) with read-only permissions 🤖
- [ ] Dependabot config + you switch on Dependabot alerts in repo settings 🧑
- [ ] Create issue labels `bug`, `feature`, `idea` 🤖

**Done when:** `uv run pytest` passes on your laptop **and** you see a green ✓ next to the commit on your GitHub repo page.

### Phase 1 — Math and PyTorch warm-up
**Goal:** refresh the math a transformer uses, with tiny runnable examples.
**You'll learn:** tensors (multi-dimensional arrays), shapes, matrix multiplication, broadcasting, dot product as "similarity", softmax, mean/variance, what a probability distribution is, log and why we use cross-entropy loss.
- [ ] `learn/01_tensors.py`: creating tensors, shapes, indexing 🤝
- [ ] `learn/02_matmul.py`: matrix multiplication by hand vs `@`, with shape rules 🧑
- [ ] `learn/03_softmax_and_loss.py`: softmax and cross-entropy, by hand vs PyTorch 🧑
- [ ] Short math cheat-sheet section in `EXPLAINED.md` 🤖

**Done when:** you run each script, its printed results match the by-hand calculation, and you can explain softmax in your own words.

### Phase 2 — How learning works: gradients by hand (optional but recommended)
**Goal:** build a tiny "autograd" engine (~100 lines) so you see what `loss.backward()` really does.
**You'll learn:** derivatives, the chain rule, gradients, gradient descent, what "training" means mechanically.
- [ ] `learn/04_gradients_by_hand.py`: a `Value` class that tracks `+`, `*`, `tanh` and computes gradients backwards 🧑
- [ ] Train a tiny neuron to fit 4 data points with it 🧑
- [ ] Do the same with PyTorch and compare the gradients (they must match) 🤝
- [ ] Tests: our gradients equal PyTorch's 🤖

**Done when:** your hand-built gradients match PyTorch's to 6 decimal places, and the loss goes down when you run the training script.

### Phase 3 — Data and the character tokenizer
**Goal:** turn Shakespeare into numbers the model can learn from.
**You'll learn:** vocabulary, tokens, encoding and decoding, training vs validation data (and why we keep some text hidden), batches, context length.
- [ ] Download and cache Tiny Shakespeare into `data/` 🤖
- [ ] `CharTokenizer` with `encode`/`decode`, registered in the tokenizer registry 🧑
- [ ] 90% / 10% train/validation split 🤝
- [ ] `get_batch()`: random chunks of text plus their "shifted by one" targets 🧑
- [ ] `uv run tokenling data` command 🤖
- [ ] Tests: encode→decode gives back the same text; batch shapes are right; targets are inputs shifted by one 🤖

**Done when:** `uv run tokenling data` prints the vocabulary (~65 characters), the dataset size and a sample batch where you can see each target is the next character.

### Phase 4 — First model: bigram baseline + training loop
**Goal:** the simplest possible model, trained end to end, generating (bad) text.
**You'll learn:** embeddings, logits, the training loop (forward → loss → backward → step), optimizers (AdamW), learning rate, why we compare against a baseline.
- [ ] Settings file system (`config.py` + `configs/bigram.toml`), checked for mistakes when loaded 🤖
- [ ] `BigramModel`: next character depends only on the current one 🧑
- [ ] Training loop with periodic validation loss 🧑
- [ ] **Overfit-one-batch check:** a quick test that the model can memorise one batch (loss → near 0) 🤝
- [ ] Loss chart saved to `runs/<name>/loss.png`; settings and metrics saved alongside 🤖
- [ ] Basic `tokenling generate` 🤖
- [ ] Tests: output shapes, loss at start ≈ −ln(1/65) ≈ 4.17 (a random guess), overfit test passes 🤖

**Done when:** you train the bigram model, see its loss chart go down (to roughly 2.5), and generate text that has letters, spaces and line breaks in Shakespeare-ish proportions but no real words.

### Phase 5 — Self-attention (the key idea)
**Goal:** let each character "look back" at earlier characters and decide which ones matter.
**You'll learn:** the averaging trick with a lower-triangular matrix, queries/keys/values, scaled dot-product attention, the causal mask ("no peeking at the future"), why we divide by √d.
- [ ] Notebook-style walkthrough `learn/05_attention_step_by_step.py`: from "average of the past" to full attention, with printed matrices 🤝
- [ ] `attention.py`: one attention head 🧑
- [ ] **"No peeking" test:** changing a *future* character must not change the output at earlier positions 🤖
- [ ] Plug a single head into the model and train 🤝

**Done when:** the no-peeking test passes and the single-head model beats the bigram's validation loss.

### Phase 6 — The full transformer
**Goal:** assemble the real GPT architecture.
**You'll learn:** multi-head attention, feed-forward layers, residual connections ("shortcuts"), layer normalisation, position embeddings, dropout, stacking blocks, counting parameters.
- [ ] Multi-head attention 🧑
- [ ] Feed-forward layer 🧑
- [ ] Transformer `Block` (attention + feed-forward + residuals + LayerNorm) 🧑
- [ ] `GPT` model: embeddings + position embeddings + N blocks + output layer, registered as `gpt` 🤝
- [ ] `configs/tiny.toml` 🤖
- [ ] Tests: shapes, parameter count matches the formula, no-peeking still holds for the full model 🤖

**Done when:** `uv run tokenling train --config configs/tiny.toml` trains in a few minutes, the chart shows validation loss clearly below the bigram's, and generated text starts to show real words and character names.

### Phase 7 — Training properly
**Goal:** make training reliable, measurable and resumable.
**You'll learn:** checkpoints, overfitting (train loss ↓ but validation loss ↑) and how to spot it on a chart, learning-rate warmup and decay, gradient clipping, reproducibility (random seeds).
- [ ] Save a checkpoint every N steps and keep the best one by validation loss 🤝
- [ ] `--resume` to continue an interrupted run 🤖
- [ ] Learning-rate schedule (warmup + cosine decay) 🧑
- [ ] Gradient clipping 🧑
- [ ] Speed metrics (ms/step, tokens/sec), thread-count test on your CPU 🤖
- [ ] `configs/small.toml` tuned to ~30 minutes on your laptop 🤝
- [ ] Experiment: change one setting at a time (layers, heads, context length) and record results in a README table 🤝
- [ ] Tests: saving and loading a checkpoint gives identical outputs; resume continues from the right step 🤖

**Done when:** you can stop a training run halfway, resume it, and the loss chart continues smoothly; the README has a table comparing at least 3 runs.

### Phase 8 — Generating text
**Goal:** a proper generation command with control over creativity.
**You'll learn:** sampling, temperature (careful vs wild), top-k sampling, why the context window limits memory.
- [ ] `generate` with `--prompt`, `--length`, `--temperature`, `--top-k`, `--seed` 🧑 (sampling logic) 🤖 (command)
- [ ] Clear error messages for missing runs or bad values 🤖
- [ ] Tests: output has the requested length; same seed gives the same text; temperature near 0 always picks the most likely character 🤖

**Done when:** `uv run tokenling generate --run runs/<best> --prompt "ROMEO:" --temperature 0.8` writes a Shakespeare-like passage, and you can see and explain the difference between temperature 0.5 and 1.5.

### Phase 9 — Attention heatmap
**Goal:** *see* what the model pays attention to.
**You'll learn:** how to read attention patterns, why different heads learn different jobs.
- [ ] Capture attention weights from a chosen layer/head 🤝
- [ ] `tokenling attention` command that saves a heatmap image 🤖
- [ ] Add example heatmaps to the README 🤖

**Done when:** you generate a heatmap for a sentence and can point to a head that, for example, looks at the previous character or at the start of the word.

### Phase 10 — Bigger run on Google Colab (GPU)
**Goal:** train a larger model on a free GPU and compare it with the laptop results.
**You'll learn:** why GPUs are fast for this work, moving tensors to a `device`, batch size vs speed.
- [ ] Make the code use a GPU when one exists (`device = "cuda"` if available, else CPU) 🧑
- [ ] `notebooks/colab_train.ipynb`: clone the public repo, train, download the checkpoint 🤖
- [ ] `configs/colab.toml` (a bigger model) 🤝
- [ ] Compare speed and quality with the laptop run in the README 🤝

**Done when:** you run the notebook on Colab, download the checkpoint, and generate text with it on your laptop.

### Phase 11 — Build your own BPE tokenizer
**Goal:** split text into word-pieces the way real GPTs do, instead of single characters.
**You'll learn:** byte-pair encoding, vocabulary size trade-offs, why GPT doesn't see letters.
- [ ] `BPETokenizer`: train merges on the text, then `encode`/`decode` 🧑
- [ ] Register it as `bpe`; settings file `configs/small_bpe.toml` 🤖
- [ ] Tests: round-trip on any text, including characters never seen during training 🤖
- [ ] Train a model with it and compare against the character model 🤝

**Done when:** the BPE tokenizer round-trips text perfectly, and the README shows a side-by-side comparison with the character model.

### Phase 12 — Web page
**Goal:** a small local web page to play with the model.
**You'll learn:** how a web UI calls Python code, localhost.
- [ ] Re-check the current Gradio version and its Python support 🤖
- [ ] Add Gradio as an optional `web` dependency group 🤖
- [ ] `tokenling web` command: prompt box, sliders, Generate button 🤖
- [ ] Runs on localhost only 🤖

**Done when:** `uv run tokenling web --run runs/<best>` opens a page in your browser where you can type a prompt and get Shakespeare back.

### Phase 13 — Polish for GitHub
**Goal:** make the repo a great portfolio piece.
- [ ] README: what it is, a "how it works" diagram, results tables, sample outputs, charts, heatmaps, what you learned per phase (the **learning journal**, started in Phase 0 and added to every phase) 🤝
- [ ] Clean up code comments and docstrings 🤝
- [ ] Final full test run and tag `v1.0` 🤖

**Done when:** a stranger can read the README, run three commands, and generate Shakespeare on their own computer.

---

## 10. Testing approach

**Automatic tests (pytest, run on every push by GitHub Actions)**

| Area | What's checked |
|---|---|
| Tokenizers | encode→decode returns the original text; unknown characters handled |
| Data | batch shapes; targets are inputs shifted by one; train and validation don't overlap |
| Config | bad or missing settings give a clear error |
| Models | output shapes; starting loss ≈ random guessing; parameter count matches the formula |
| **No peeking** | changing future tokens never changes earlier outputs |
| **Overfit one batch** | a tiny model can memorise one batch (proves learning works at all) |
| Gradients by hand | match PyTorch's autograd |
| Checkpoints | save → load gives identical outputs; resume starts at the right step |
| Generation | correct length; same seed → same output |

Tests use tiny models so the whole suite runs in well under a minute.

**Checked by hand (every phase)**
- The phase's **Done when:** line, done by you.
- Look at the loss chart: does it go down? Do train and validation stay close?
- Read the generated text: is it better than last phase?

---

## 11. Risks and open questions

| Risk | What we do about it |
|---|---|
| CPU training is slower than expected | Configs are small to begin with; we measure in Phase 7 and shrink if needed; Colab in Phase 10. |
| The math feels heavy in Phases 5–6 | Phase 1 warm-up; every new idea gets a tiny printed example first; ask `/explain <topic>` anytime. |
| Large PyTorch download (~200+ MB even for CPU) | One-time download in Phase 0. |
| Library versions change during the project | Versions locked in `uv.lock`; Dependabot proposes updates as PRs that we review. |
| Colab free tier limits change | Phase 10 is optional; the project is complete without it. |
| Windows-specific path or terminal quirks | All commands are tested on your machine; CI also tests on Linux. |

**Open questions:** none right now. New ones get added here as they come up.

---

## 12. Settled questions

| Question | Your answer |
|---|---|
| Python and math level | Knows basic Python incl. lists/functions/classes; has seen matrix multiplication; knows most math but needs a brush-up. Explain once; will ask for more. |
| Who writes the code | (c) Mix |
| Library | (c) PyTorch + optional by-hand gradients phase |
| Where to train | (b) Laptop + Google Colab later |
| Python install | (a) uv |
| Training text | (a) Tiny Shakespeare |
| How to use the model | (a) terminal now, (b) web page later |
| GitHub visibility | Public |
| Extra ideas | All 8 included |
| Project name | Tokenling (`tokenling` on GitHub) |
| License | MIT. Anyone may use, copy or change the code, as long as they keep your copyright notice. You aren't responsible if it breaks something for them. |
| Credit Karpathy and the paper | Yes, in the README |
