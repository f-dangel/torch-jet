"""Guards for ``DifferentiableSubstitutes.SUBSTITUTES`` (see ``test.utils``).

One test per entry asserts, per device, the PyTorch limitation that justifies
the entry and that the substitute does not share it. When such a test fails,
PyTorch has caught up: drop the entry and the test.
"""

from typing import Callable

from pytest import mark, raises
from torch import Tensor, float32, manual_seed, rand, randn, tensor, zeros, zeros_like
from torch.autograd import grad
from torch.nn import MultiheadAttention
from torch.nn.functional import (
    batch_norm,
    embedding,
    hardsigmoid,
    layer_norm,
    max_pool2d,
    scaled_dot_product_attention,
)
from torch.testing import assert_close

from test.utils import DifferentiableSubstitutes, device_kw


def _second_derivative(f: Callable, x: Tensor) -> Tensor:
    """Differentiate ``f(x).sum()`` twice w.r.t. ``x``.

    A first derivative autograd already sees as constant (piecewise-linear
    ``f`` written with ``where``) has second derivative zero.
    """
    (g,) = grad(f(x).sum(), x, create_graph=True)
    return grad(g.sum(), x)[0] if g.requires_grad else zeros_like(g)


def _attention_cases(device: str) -> list[tuple[dict, bool]]:
    """Tensor kwargs and whether the fused attention has no double backward.

    CPU always runs a fused kernel without one. CUDA runs the fused kernel in
    ``float32`` and the twice-differentiable math path in ``float64``, so it
    covers both dtypes. The fused MPS op has a double backward.
    """
    if device == "cuda":
        return [
            ({"dtype": float32, "device": device}, True),
            (device_kw(device), False),
        ]
    return [(device_kw(device), device == "cpu")]


def test_max_pool2d_double_backward(device: str):
    """On MPS, ``max_pool2d`` after a nonlinearity is not twice differentiable.

    The ``return_indices=True`` substitute is, on every device, and agrees
    with the plain op where that works.
    """
    manual_seed(0)
    x = rand(1, 2, 6, 6, requires_grad=True, **device_kw(device))

    def squared_pool(pool: Callable) -> Callable:
        return lambda x: pool(x, kernel_size=2) ** 2

    expected = _second_derivative(
        squared_pool(DifferentiableSubstitutes.SUBSTITUTES[max_pool2d]), x
    )
    if device == "mps":
        with raises(RuntimeError, match="not infinitely differentiable"):
            _second_derivative(squared_pool(max_pool2d), x)
    else:
        assert_close(_second_derivative(squared_pool(max_pool2d), x), expected)


def test_hardsigmoid_double_backward(device: str):
    """``hardsigmoid`` is not twice differentiable on any device; its substitute is."""
    manual_seed(0)
    x = randn(10, requires_grad=True, **device_kw(device))
    with raises(RuntimeError, match="hardsigmoid_backward is not implemented"):
        _second_derivative(hardsigmoid, x)
    _second_derivative(DifferentiableSubstitutes.SUBSTITUTES[hardsigmoid], x)


#: Input shape and further arguments of each normalization (``batch_norm``: no
#: running statistics, no weight and bias, training mode).
_NORMS = {layer_norm: ((2, 8), (8,)), batch_norm: ((8, 3), *[None] * 4, True)}


@mark.parametrize("norm", _NORMS, ids=lambda norm: norm.__name__)
def test_norm_third_derivative(norm: Callable, device: str):
    """A normalization's third derivative is wrong on every device; its substitute's is not.

    pytorch/pytorch#175754 and pytorch/pytorch#186256. An upstream fix raises on
    the third derivative instead of returning a wrong value.

    Without affine parameters, ``norm(x).sum()`` is identically zero, so
    its third directional derivative must vanish.
    """
    manual_seed(0)
    kw = device_kw(device)
    shape, *args = _NORMS[norm]
    x, v = randn(*shape, **kw), randn(*shape, **kw)

    def third_directional(f: Callable) -> Tensor:
        t = zeros((), requires_grad=True, **kw)
        y = f(x + t * v, *args).sum()
        for _ in range(3):
            (y,) = grad(y, t, create_graph=True)
        return y

    with raises((AssertionError, RuntimeError), match=r"not close|3rd\+ order"):
        assert_close(third_directional(norm), zeros((), **kw))
    substitute = DifferentiableSubstitutes.SUBSTITUTES[norm]
    assert_close(third_directional(substitute), zeros((), **kw))


def test_batch_norm_running_statistics_gradient(device: str):
    """``batch_norm`` has no derivative w.r.t. its running statistics; its substitute has."""
    manual_seed(0)
    kw = device_kw(device)
    x, var, eps = rand(4, 3, **kw), rand(3, **kw), 0.5
    mean = rand(3, requires_grad=True, **kw)
    with raises(RuntimeError, match="not differentiable with respect to argument"):
        batch_norm(x, mean, var, eps=eps)
    with DifferentiableSubstitutes():
        (g,) = grad(batch_norm(x, mean, var, eps=eps).sum(), mean)
    assert_close(g, -x.shape[0] * (var + eps).rsqrt())


def test_embedding_padding_idx_gradient(device: str):
    """``embedding`` and its substitute zero the ``padding_idx`` row's gradient.

    A negative ``padding_idx`` counts from the end, as in ``embedding``.
    """
    kw = device_kw(device)
    idx = tensor([0, 2, 0], device=device)  # two lookups of row 0, one of row 2
    w = rand(3, 4, requires_grad=True, **kw)
    expected = tensor([[0.0] * 4, [0.0] * 4, [1.0] * 4], **kw)
    substitute = DifferentiableSubstitutes.SUBSTITUTES[embedding]
    for f in (embedding, substitute):
        for padding_idx in (0, -3):
            (g,) = grad(f(idx, w, padding_idx=padding_idx).sum(), w)
            assert_close(g, expected)


def test_scaled_dot_product_attention_double_backward(device: str):
    """The fused ``scaled_dot_product_attention`` kernels have no double backward.

    Its substitute has one everywhere, and agrees with the fused MPS op and
    with the math path CUDA takes in ``float64``.
    """
    substitute = DifferentiableSubstitutes.SUBSTITUTES[scaled_dot_product_attention]
    for kw, fused_raises in _attention_cases(device):
        manual_seed(0)
        # leading dim unpacks into distinct query, key, and value
        x = randn(3, 1, 2, 3, 4, requires_grad=True, **kw)
        expected = _second_derivative(lambda x: substitute(*x), x)
        if fused_raises:
            with raises(RuntimeError, match="is not implemented"):
                _second_derivative(lambda x: scaled_dot_product_attention(*x), x)
        else:
            actual = _second_derivative(lambda x: scaled_dot_product_attention(*x), x)
            assert_close(actual, expected)


def test_substitutes_reach_nested_torch_functions(device: str):
    """The substitutes apply inside PyTorch's Python composites, too.

    ``nn.MultiheadAttention`` calls ``F.multi_head_attention_forward``, which
    calls ``scaled_dot_product_attention``. The mode does not intercept that
    inner call; only the substitute bound on ``torch.nn.functional`` makes the
    block twice differentiable.
    """
    for kw, fused_raises in _attention_cases(device):
        manual_seed(0)
        mha = MultiheadAttention(8, 2, batch_first=True).eval().requires_grad_(False)
        mha = mha.to(**kw)
        x = randn(2, 3, 8, requires_grad=True, **kw)

        def block(x: Tensor, mha: MultiheadAttention = mha) -> Tensor:
            return mha(x, x, x, need_weights=False)[0]

        if fused_raises:
            with raises(RuntimeError, match="is not implemented"):
                _second_derivative(block, x)
        with DifferentiableSubstitutes():
            _second_derivative(block, x)
