"""A symbolic-zero (``None``) coefficient equals a zero tensor in every rule."""

from typing import Any

from pytest import mark
from torch import ops, rand, zeros_like
from torch.testing import assert_close
from torch.utils._pytree import tree_flatten, tree_unflatten

from jet import jet
from jet._rules import RULES
from jet.primitives import JetTuple, jet_add, jet_cat
from jet.utils import _is_jet_leaf
from test.test_composition import COMPOSITION_CASES
from test.test_primitives import PRIMITIVE_CASES
from test.utils import make_jet_args, setup_case, tolerances_for, vjp_case

#: Every rule: the primitives, the compositions and the backward rules that the
#: vector-Jacobian product of each primitive reaches.
CASES = (
    PRIMITIVE_CASES
    + COMPOSITION_CASES
    + [{**vjp_case(c), "id": f"{c['id']}-vjp"} for c in PRIMITIVE_CASES]
)


#: The orders of a jet with ``K = 3`` whose coefficients are zero: the two highest
#: (two symbolic zeros in a row), only the first, or all (the input is a constant).
ZERO_ORDERS = {"tail": (2, 3), "first": (1,), "all": (1, 2, 3)}


@mark.parametrize("zero_orders", ZERO_ORDERS.values(), ids=ZERO_ORDERS.keys())
@mark.parametrize("config", CASES, ids=lambda c: c["id"])
def test_symbolic_zeros_match_dense(
    config: dict[str, Any], zero_orders: tuple[int, ...], collapsed: bool, device: str
):
    """``None`` coefficients give the same jet as zero tensors in their place.

    The zeros go into all inputs at once, and into each input alone while the
    others keep their random coefficients. The collapsed Laplacian and
    Bi-Laplacian tests cover ``K = 2`` and ``K = 4``.
    """
    K = 3
    f, mock_args = setup_case(config, device)
    args = make_jet_args(mock_args, K, collapsed)
    leaves, spec = tree_flatten(args, is_leaf=_is_jet_leaf)
    jet_f = jet(f, mock_args, collapsed=collapsed)

    n = len(leaves)
    for zeroed in [range(n), *([i] for i in range(n) if n > 1)]:
        if collapsed and len(zeroed) == n and zero_orders == ZERO_ORDERS["all"]:
            continue  # no coefficient is left that carries R, so the jet raises
        # the same input jets, with zero tensors and with ``None`` as zeros
        dense, symbolic = (
            [
                tuple(
                    (zeros_like(c) if as_tensor else None)
                    if i in zeroed and k in zero_orders
                    else c
                    for k, c in enumerate(leaf)
                )
                for i, leaf in enumerate(leaves)
            ]
            for as_tensor in (True, False)
        )
        assert_close(
            jet_f(*tree_unflatten(symbolic, spec)),
            jet_f(*tree_unflatten(dense, spec)),
            **tolerances_for(device),
        )


def test_symbolic_zero_survives_linear_rules(collapsed: bool, device: str):
    """``add``, ``cat`` and a constant-output op keep a ``None`` coefficient ``None``."""
    x = rand(3, device=device)
    c_1 = rand(2, 3, device=device) if collapsed else rand(3, device=device)
    a = JetTuple((x, c_1, None), collapsed=collapsed)
    assert jet_add(a, a)[2] is None
    assert jet_cat([a, x])[2] is None
    assert RULES[ops.aten.zeros_like.default](a)[2] is None
