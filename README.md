# Tokenling

**A tiny GPT, built from scratch, to learn how transformers really work.**

Tokenling is a small language model in the same family as GPT. It reads Shakespeare, learns to guess the next character, and then writes new "Shakespeare" of its own. Every part is written by hand and explained along the way. This is a learning project, not a product.

> 🚧 **Work in progress.** Phase 0 (setup) of 14. See [the plan](docs/PLAN.md) and [progress](docs/PROGRESS.md).

## Try it

You need [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
git clone https://github.com/Shivsn2468/tokenling.git
cd tokenling
uv sync               # installs PyTorch and everything else
uv run tokenling info # shows versions and hardware
uv run pytest         # runs the tests
```

More commands (`data`, `train`, `generate`, ...) arrive phase by phase.

## Roadmap

| Phase | What | Status |
|---|---|---|
| 0 | Setup: tools, tests, GitHub | 🚧 |
| 1 | Math and PyTorch warm-up | |
| 2 | Gradients by hand | |
| 3 | Data and character tokenizer | |
| 4 | Bigram model and training loop | |
| 5 | Self-attention | |
| 6 | The full transformer | |
| 7 | Training properly | |
| 8 | Generating text | |
| 9 | Attention heatmaps | |
| 10 | Bigger run on a GPU (Colab) | |
| 11 | Own BPE tokenizer | |
| 12 | Web page | |
| 13 | Polish | |

## Learning journal

What I learned in each phase, in my own words.

### Phase 0 — Setup
*Coming soon.*

## Credits

- Andrej Karpathy's video [*Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY), whose teaching path this project follows. All code here is written from scratch for learning.
- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017), the paper that introduced the transformer.
- [Tiny Shakespeare](https://github.com/karpathy/char-rnn) dataset (public domain text).

## License

[MIT](LICENSE)
