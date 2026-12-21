"""Phase 0 checks: is the toolchain installed and working?"""

import torch

from tokenling import __version__
from tokenling.cli import main


def test_pytorch_does_matrix_multiplication():
    # A 2x3 matrix times a 3x2 matrix gives a 2x2 matrix.
    a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    expected = torch.tensor([[4.0, 5.0], [10.0, 11.0]])
    assert torch.equal(a @ b, expected)


def test_pytorch_computes_gradients():
    # y = x^2, so dy/dx = 2x. At x = 3 the gradient must be 6.
    x = torch.tensor(3.0, requires_grad=True)
    y = x**2
    y.backward()
    assert x.grad.item() == 6.0


def test_info_command_runs(capsys):
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert f"Tokenling   {__version__}" in out
    assert "PyTorch" in out


def test_no_command_prints_help(capsys):
    assert main([]) == 0
    assert "usage: tokenling" in capsys.readouterr().out
