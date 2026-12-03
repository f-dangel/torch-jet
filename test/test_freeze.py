"""Test `jet.freeze`: a jet function traced once on fixed arguments."""

from typing import Callable

from pytest import mark, raises
from torch import Tensor, add, compile, manual_seed, matmul, ops, rand, zeros_like
from torch.testing import assert_close

from jet import freeze, jet
from jet.tracing import capture_graph
from test.utils import SCALAR_OUTPUT_CASES, make_jet_args, setup_case, tolerances_for

MODES = [(1, False), (2, False), (2, True)]
MODE_IDS = [f"K={K}-{'collapsed' if c else 'standard'}" for K, c in MODES]


@mark.parametrize("K, collapsed", MODES, ids=MODE_IDS)
def test_freeze_matches_jet(K: int, collapsed: bool, device: str = "cpu"):
    """The frozen jet function matches the plain jet callable."""
    f, args = setup_case(SCALAR_OUTPUT_CASES[0], device)
    jet_fn = jet(f, args, collapsed=collapsed)
    jet_args = make_jet_args(args, K, collapsed=collapsed)
    frozen = freeze(jet_fn, jet_args)
    assert_close(frozen(*jet_args), jet_fn(*jet_args), **tolerances_for(device))


def test_freeze_rejects_other_arguments():
    """A different order or leaf shape raises ``ValueError``."""
    f, args = setup_case(SCALAR_OUTPUT_CASES[0])
    jet_args = make_jet_args(args, K=1)
    frozen = freeze(jet(f, args), jet_args)
    with raises(ValueError, match="leaves"):
        frozen(*make_jet_args(args, K=2))
    with raises(ValueError, match="shape"):
        frozen(*make_jet_args((rand(6, dtype=args[0].dtype),), K=1))


def test_freeze_with_one_tensor_as_two_coefficients():
    """Two coefficients traced on one tensor stay two separate inputs."""
    f, args = setup_case(SCALAR_OUTPUT_CASES[0])
    jet_fn = jet(f, args)
    zero = zeros_like(args[0])
    frozen = freeze(jet_fn, ((args[0], zero, zero),))
    jet_args = make_jet_args(args, K=2)
    assert_close(frozen(*jet_args), jet_fn(*jet_args))


def _add_scaled_product(t: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """``t + 2 a b`` with the factor passed as ``alpha``."""
    return add(t, a @ b, alpha=2)


#: Functions whose jet adds a scaled matrix product, their argument shapes, and K.
SCALED_PRODUCT_CASES = {
    "add_alpha": (_add_scaled_product, [(3, 5), (3, 4), (4, 5)], 1),
    "product_rule": (matmul, [(3, 4), (4, 5)], 2),
}


@mark.parametrize(
    "f, shapes, K", SCALED_PRODUCT_CASES.values(), ids=SCALED_PRODUCT_CASES
)
def test_jet_graph_has_no_add_with_alpha(f: Callable, shapes: list[tuple], K: int):
    """No ``add`` node of a jet carries an ``alpha``.

    ``torch.compile`` drops the ``alpha`` of an ``add`` next to a matrix
    product (pytorch/pytorch#199698), which would make a compiled jet wrong.
    """
    args = tuple(rand(*shape) for shape in shapes)
    mod, _ = capture_graph(jet(f, args), make_jet_args(args, K))
    adds = [n for n in mod.graph.nodes if n.target == ops.aten.add.Tensor]
    assert adds
    assert all(n.kwargs.get("alpha", 1) == 1 for n in adds)


@mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="pytorch/pytorch#199698. If this passes, the PyTorch in use has the"
    " fix: let `jet.primitives._scaled_add` use `add` from this version on.",
)
def test_torch_compile_keeps_alpha_of_add():
    """``torch.compile`` drops the ``alpha`` of an ``add`` next to a matrix product."""
    manual_seed(0)
    args = rand(3, 5), rand(3, 4), rand(4, 5)
    assert_close(compile(_add_scaled_product)(*args), _add_scaled_product(*args))
