"""Test `jet.tracing`.

``make_fx(functionalize(...))`` is supposed to replace all in-place ops with
functional equivalents, but fails to do so for ``squeeze_.dim`` (e.g. when
tracing ``Linear(3, 1)`` with a 1-d input). The first test documents this
PyTorch limitation and acts as a regression detector -- if PyTorch fixes this
upstream, the test will fail, signaling that the in-place entries of
``_REPLACEMENTS`` in ``jet/tracing.py`` may no longer be needed.

The second test verifies that ``capture_graph`` works around this limitation by
explicitly replacing ``squeeze_.dim`` after tracing, ensuring the resulting
graph is fully functional.

Another test checks that ``capture_graph`` rewrites ``aten.view`` to
``aten.reshape``: a ``view`` carries the trace-time strides, which a compiler
such as inductor may not reproduce, whereas ``reshape`` copies when it must.
"""

from typing import Callable

from pytest import mark, raises
from torch import Tensor, arange, matmul, ops, rand, sin, sub, zeros, zeros_like
from torch.func import functional_call, functionalize, grad, vmap
from torch.fx.experimental.proxy_tensor import make_fx
from torch.nn import BatchNorm1d, Embedding, Linear
from torch.nn.functional import batch_norm
from torch.testing import assert_close

from jet import jet
from jet.tracing import _distinct, _outside_write, _WriteOut, capture_graph, freeze
from test.utils import make_jet_args


def _uses_squeeze_inplace(mod) -> bool:
    """Check if any node in the graph uses the in-place squeeze_ op."""
    return any(
        node.op == "call_function" and node.target == ops.aten.squeeze_.dim
        for node in mod.graph.nodes
    )


def test_make_fx_functionalize_does_not_replace_squeeze_():
    """make_fx(functionalize(...)) does not replace squeeze_ with squeeze."""
    f = Linear(3, 1)
    x = rand(3)
    mod = make_fx(functionalize(f))(x)
    assert _uses_squeeze_inplace(mod)


def test_capture_graph_replaces_squeeze_():
    """capture_graph replaces squeeze_ with its out-of-place equivalent."""
    f = Linear(3, 1)
    x = rand(3)
    mod, _ = capture_graph(f, (x,))
    assert not _uses_squeeze_inplace(mod)


def test_capture_graph_replaces_view():
    """capture_graph rewrites view to reshape and the graph still matches f."""
    f = matmul  # 3-d matmul decomposes to expand + view + bmm
    x, y = rand(2, 3, 4), rand(2, 4, 5)
    mod, _ = capture_graph(f, (x, y))
    assert not any(n.target == ops.aten.view.default for n in mod.graph.nodes)
    assert any(n.target == ops.aten.reshape.default for n in mod.graph.nodes)
    assert_close(mod(x, y), f(x, y))


_EMBEDDING, _INDICES, _BUFFER = Embedding(5, 3, max_norm=0.5), arange(2), zeros(2, 3)
#: Functions that write into their argument or into a constant of their graph.
_WRITES = {
    "argument": lambda x: x.mul_(2),
    "constant": lambda x: x * _BUFFER.add_(1),
    "embedding_max_norm": lambda x: x * _EMBEDDING(_INDICES),
    "tuple_of_views": lambda x: x * _BUFFER.unbind()[0].add_(1),
    "unsafe_view": lambda x: x * _BUFFER.unsafe_chunk(2)[0].add_(1),
}


@mark.parametrize("f", _WRITES.values(), ids=_WRITES)
def test_outside_write_finds(f):
    """A write into an argument or a constant is found, also through views."""
    assert _outside_write(capture_graph(f, (rand(3),))[0]) is not None


def test_outside_write_ignores_new_tensors():
    """A write into a tensor that the function creates itself is not reported."""
    c = rand(3)
    mod, _ = capture_graph(lambda x: x * c.clone()[:2].add_(1).sum(), (rand(3),))
    assert any(n.target == ops.aten.add_.Tensor for n in mod.graph.nodes)
    assert _outside_write(mod) is None


@mark.parametrize("f", _WRITES.values(), ids=_WRITES)
def test_jet_refuses_outside_writes(f):
    """A jet refuses a function that writes into an argument or a closed-over tensor."""
    with raises(NotImplementedError, match="keeps the in-place op"):
        jet(f, (rand(3),))


def test_jet_keeps_writes_into_new_tensors():
    """A jet still runs a write into a tensor that the function creates itself."""
    c = rand(3)

    def f(x: Tensor) -> Tensor:
        return x * c.clone().add_(1)

    (x,) = make_jet_args((rand(3),), K=2)
    assert_close(jet(f, (x[0],))(x), tuple(f(xk) for xk in x))


def test_capture_graph_rejects_non_tuple_mock_args():
    """capture_graph requires mock_args to be a tuple (not a bare tensor)."""
    with raises(TypeError, match="must be a tuple"):
        capture_graph(sin, zeros(3))


@mark.parametrize("transform", [grad, vmap], ids=["grad", "vmap"])
def test_jet_refuses_to_be_built_inside_a_transform(transform: Callable):
    """A jet that is built inside a transform can ignore its input, so it raises.

    Without the error, ``grad`` would return zeros and ``vmap`` a tensor
    without values.
    """

    def first_coefficient(x: Tensor) -> Tensor:
        return jet(sin, (x,))((x, x))[1].sum()

    with raises(NotImplementedError, match="inside a torch.func transform"):
        transform(first_coefficient)(rand(3))


def test_capture_graph_refuses_value_of_traced_tensor():
    """A function that needs the value of a traced tensor raises a clear error.

    The example is batch norm in training mode with ``momentum=None``. It computes
    ``1 / float(num_batches_tracked)``, and the counter is an argument of ``f``, so
    the trace does not have its value.
    """
    module = BatchNorm1d(3, momentum=None)

    def f(state, x):
        state = {name: tensor.clone() for name, tensor in state.items()}
        return functional_call(module, state, (x,)), state

    with raises(NotImplementedError, match="momentum=None"):
        jet(f, (module.state_dict(), rand(4, 3)))


@mark.xfail(
    strict=True,
    reason=(
        "make_fx mistraces tuple-then-dict positional args "
        "(pytorch/pytorch#185640); strict xpass signals that the upstream fix "
        "lifts the jet dict restriction."
    ),
)
def test_make_fx_supports_dict_arg_after_tuple_arg():
    """make_fx should handle a dict positional arg following a tuple arg.

    Minimal reproduction of the limitation that forces the jet transforms to
    reject ``dict`` arguments: a function whose first positional arg is a tuple
    and whose second is a dict. ``make_fx`` builds a broken input-reconstruction
    template for the dict (dropping keys), so calling the traced module fails.
    """

    def f(a: tuple, d: dict):
        return a[0] + d["x"] + d["y"]

    mock = ((rand(2),), {"x": rand(2), "y": rand(2)})
    graph = make_fx(f)(*mock)

    args = ((rand(2),), {"x": rand(2), "y": rand(2)})
    expected = args[0][0] + args[1]["x"] + args[1]["y"]
    assert_close(graph(*args), expected)


def test_freeze_fixes_symbolic_zero_leaves():
    """A ``None`` leaf at trace time must stay ``None``; its value matches a zero."""
    jet_f = jet(sin, (zeros(3),))
    x, v = rand(3), rand(3)
    frozen = freeze(jet_f, ((x, v, None),))
    assert_close(frozen((x, v, None)), jet_f((x, v, zeros_like(x))))
    with raises(ValueError, match="was None at trace time"):
        frozen((x, v, zeros_like(x)))
    frozen = freeze(jet_f, ((x, v, zeros_like(x)),))
    with raises(ValueError, match="was a tensor at trace time"):
        frozen((x, v, None))


def test_jet_with_one_tensor_as_both_mocks():
    """Two arguments traced on one mock tensor stay two separate inputs."""
    mock = zeros(3)
    a, b = make_jet_args((rand(3), rand(3)), K=2)
    assert_close(jet(sub, (mock, mock))(a, b), tuple(map(sub, a, b)))


def test_distinct_views_a_repeated_tensor():
    """A repeated tensor becomes a new object on the same memory: no copy."""
    x = rand(3)
    first, none, second = _distinct([x, None, x])
    assert first is x and none is None
    assert second is not x and second.data_ptr() == x.data_ptr()


@mark.parametrize("affine", ["", "weight", "bias", "weight bias"], ids=repr)
@mark.parametrize("shape", [(4, 3), (4, 3, 5), (4, 3, 5, 5)], ids=str)
@mark.parametrize("training, tracked", [(True, True), (False, True), (True, False)])
def test_write_out_batch_norm(shape: tuple, affine: str, training: bool, tracked: bool):
    """A trace of ``F.batch_norm`` under ``_WriteOut`` matches the op, statistics too.

    Only training mode with running statistics is written out.
    """
    x, mean, var = (rand(*size).double() for size in (shape, shape[1:2], shape[1:2]))
    kwargs = {name: rand(shape[1]).double() for name in affine.split()}
    kwargs |= {"training": training, "momentum": 0.3, "eps": 1e-2}

    def f(x, mean, var):
        mean, var = mean.clone(), var.clone()
        stats = (mean, var) if tracked else (None, None)
        return batch_norm(x, *stats, **kwargs), mean, var

    with _WriteOut():
        mod, _ = capture_graph(f, (x, mean, var))
    assert_close(tuple(mod(x, mean, var)), f(x, mean, var))
    fused = any("batch_norm" in str(node.target) for node in mod.graph.nodes)
    assert fused != (training and tracked)


def test_write_out_refuses_untraced_statistics():
    """Running statistics that a trace does not follow raise a clear error."""
    with _WriteOut(), raises(NotImplementedError, match="buffers as an argument"):
        capture_graph(BatchNorm1d(3), (rand(4, 3),))


def test_capture_graph_keeps_batch_norm_fused():
    """Only a jet writes batch norm out: a plain trace updates the module like a call."""
    traced, called, x = BatchNorm1d(3), BatchNorm1d(3), rand(4, 3)
    mod, _ = capture_graph(traced, (x,))
    assert_close(mod(x), called(x))
    assert_close(traced.running_mean, called.running_mean)
