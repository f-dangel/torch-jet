"""Tests for jet/_jet.py (the jet() / _rev_jet transforms)."""

from re import escape

from pytest import MonkeyPatch, mark, raises
from torch import manual_seed, ops, rand, searchsorted, sin, tensor, zeros, zeros_like
from torch.nn.functional import cross_entropy
from torch.testing import assert_close

from jet import jet
from jet._jet import _uncollapsed_via_vmap
from jet._rules import RULES
from jet.primitives import JetTuple
from test.utils import make_jet_args, rev_collapsed_jet


@mark.parametrize("K", [2, 3])
def test_uncollapsed_via_vmap_nonzero_c_K(K: int) -> None:
    """_uncollapsed_via_vmap matches the collapsed oracle for random non-zero c_K.

    The order-K coefficient must enter a single vmap direction (zeros into the
    rest), as in rev_collapsed_jet. Feeding it into every direction (the old
    bug) overcounts it R-fold; this is masked only when c_K == 0.
    """
    manual_seed(0)
    x = rand(4)

    def f(t):
        return (t**3).sin()

    mock_args = (x,)
    jet_args = make_jet_args(mock_args, K, collapsed=True, R=3)
    # Sanity-check the regression premise: c_K is non-zero for every leaf.
    assert jet_args[0][K].abs().max() > 0

    actual = _uncollapsed_via_vmap(f, mock_args, None)(*jet_args)
    expected = rev_collapsed_jet(f)(*jet_args)
    assert_close(actual, expected)


def test_collapsed_jet_rejects_order_below_2():
    """jet(..., collapsed=True) raises ValueError at call time for K < 2."""
    cjet_f = jet(sin, (zeros(3),), collapsed=True)
    x = zeros(3)

    # K=1: jet tuple has length 2 -> only a primal and one coefficient.
    # K=0: jet tuple has length 1 -> only a primal.
    for jet_tuple in [(x, x), (x,)]:
        with raises(ValueError, match="collapsed mode requires K >= 2"):
            cjet_f(jet_tuple)


def test_jet_by_keyword_without_rule_raises():
    """A jet that reaches an op only by keyword still needs a rule for that op."""
    sequence, values = tensor([3.0, 1.0, 2.0]), tensor([1.5, 2.5])
    order = sequence.argsort()
    jet_f = jet(lambda sorter: searchsorted(sequence, values, sorter=sorter), (order,))

    with raises(NotImplementedError, match="No jet rule"):
        jet_f((order, zeros_like(order)))


def test_jet_raises_for_rule_output_of_wrong_shape(
    monkeypatch: MonkeyPatch, collapsed: bool
):
    """A rule that returns a coefficient smaller than its primal makes a jet raise.

    Without the error, ``sum`` would add up three entries of each coefficient
    instead of twelve, and the jet would return wrong numbers.
    """

    def expand_primal_only(self: JetTuple, size: list[int]) -> JetTuple:
        """A wrong rule for ``expand``: it leaves the coefficients as they are."""
        return JetTuple((self[0].expand(size), *self[1:]), collapsed=self.collapsed)

    monkeypatch.setitem(RULES, ops.aten.expand.default, expand_primal_only)
    x = rand(3)
    jet_f = jet(lambda x: x.expand(4, 3).sum(), (x,), collapsed=collapsed)
    # The first coefficient has shape (3,), or (R, 3) = (2, 3) in collapsed mode.
    observed, expected = ("(2, 3)", "(2, 4, 3)") if collapsed else ("(3,)", "(4, 3)")
    message = (
        "aten.expand.default returned a coefficient of order 1 with shape "
        f"{observed}, expected {expected} for a primal of shape (4, 3). "
        "This is a bug in torch-jet"
    )
    with raises(RuntimeError, match=escape(message)):
        jet_f(*make_jet_args((x,), K=2, collapsed=collapsed))


def test_jet_rejects_unsupported_tuple_dict_signature():
    """Reject only the (tensor/tuple, dict) two-argument signature (make_fx bug).

    All other dict signatures are supported, so they must not raise.
    """
    t, d = zeros(3), {"a": zeros(3)}

    # Unsupported: two args, first tensor/tuple, second dict.
    f = lambda x, params: x * params["a"]  # noqa: E731
    match = r"pytorch/pytorch#185640"  # pin to the tracked upstream issue
    for collapsed in (False, True):
        with raises(NotImplementedError, match=match):
            jet(f, (t, d), collapsed=collapsed)

    # Supported dict signatures must not raise.
    jet(lambda d: d["a"] * 2, (d,))  # single dict arg
    jet(lambda d, x: d["a"] + x, (d, t))  # dict first
    jet(lambda x, y, d: x + y + d["a"], (t, t, d))  # three args, trailing dict


def test_jet_returns_plain_containers(collapsed: bool):
    """A jet returns ``dict`` and ``list``, so its output is a valid argument."""
    mock = {"a": [zeros(3), zeros(3)]}
    f = lambda d: {"a": [d["a"][1].sin(), d["a"][0]]}  # noqa: E731
    jet_f = jet(f, (mock,), collapsed=collapsed)
    (jet_arg,) = make_jet_args((mock,), K=2, collapsed=collapsed)
    out = jet_f(jet_f(jet_arg))  # round trip: the output is passed back in
    assert type(out) is dict and type(out["a"]) is list


def test_jet_takes_integer_labels_as_constant_input(collapsed: bool):
    """Labels passed with ``None`` coefficients act like labels ``f`` closes over.

    Integer labels have no Taylor coefficients, and the cross-entropy rule only
    takes them as a plain tensor.
    """
    manual_seed(0)
    logits, labels = rand(4, 3), tensor([0, 2, 1, 2])
    (logits_jet,) = make_jet_args((logits,), K=2, collapsed=collapsed)
    labels_as_input = jet(cross_entropy, (logits, labels), collapsed=collapsed)
    labels_closed_over = jet(
        lambda logits: cross_entropy(logits, labels), (logits,), collapsed=collapsed
    )
    assert_close(
        labels_as_input(logits_jet, (labels, None, None)),
        labels_closed_over(logits_jet),
    )
