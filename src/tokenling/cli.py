"""The `tokenling` terminal command.

Each subcommand (info, and later data, train, generate, ...) is registered in
`build_parser()`. That is the one place to add or remove a command.
"""

import argparse
import platform

from tokenling import __version__


def cmd_info(args: argparse.Namespace) -> int:
    """Print the versions and hardware Tokenling will use. Handy to check the setup."""
    import torch  # imported here so `tokenling --help` stays fast

    print(f"Tokenling   {__version__}")
    print(f"Python      {platform.python_version()}")
    print(f"PyTorch     {torch.__version__}")
    print(f"CPU threads {torch.get_num_threads()}")
    print(f"GPU (CUDA)  {'yes' if torch.cuda.is_available() else 'no - training runs on the CPU'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tokenling",
        description="Tokenling: a tiny GPT built from scratch.",
    )
    parser.add_argument("--version", action="version", version=f"tokenling {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    # ---- Command registry: one block per subcommand ----
    p_info = sub.add_parser("info", help="show versions and hardware")
    p_info.set_defaults(func=cmd_info)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
