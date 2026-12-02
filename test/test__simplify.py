"""Test simplification mechanism on compute graphs."""

import torch
from torch import Tensor, arange, manual_seed, randn_like, signbit
from torch.fx import Graph
from torch.testing import assert_close

from jet import common_subexpression_elimination
from jet.tracing import capture_graph


def count_nodes(graph: Graph, predicate) -> int:
    """Count nodes in an FX graph that satisfy a predicate.

    Args:
        graph: The FX graph to inspect.
        predicate: Function that returns True for nodes to count.

    Returns:
        The number of matching nodes.
    """
    return len([n for n in graph.nodes if predicate(n)])


def test_common_subexpression_elimination():
    """Test common subexpression elimination."""

    def f(x: Tensor) -> Tensor:
        # NOTE that instead of computing y1, y2, we could simply compute y1 and
        # return y1 + y1
        x1 = x + 1
        x2 = x + 1
        y1 = 2 * x1
        y2 = 2 * x2
        z = y1 + y2
        return z

    x = arange(10)

    f_traced, _ = capture_graph(f, (x,))
    f_x = f_traced(x)
    nodes_before = len(list(f_traced.graph.nodes))
    # make_fx produces ATen-level nodes; verify duplicate subexpressions exist
    assert nodes_before >= 7

    # Count specific duplicate ops before CSE
    _add_target = torch.ops.aten.add.Tensor
    adds_before = count_nodes(f_traced.graph, lambda n: n.target == _add_target)

    common_subexpression_elimination(f_traced.graph)
    f_traced.recompile()
    nodes_after = len(list(f_traced.graph.nodes))
    # CSE should have removed at least some duplicate nodes
    assert nodes_after < nodes_before

    # CSE should have eliminated duplicate aten.add.Tensor nodes (x+1 appeared twice)
    adds_after = count_nodes(f_traced.graph, lambda n: n.target == _add_target)
    assert adds_after < adds_before, (
        f"CSE should reduce duplicate add nodes: {adds_before} -> {adds_after}"
    )

    assert_close(f_x, f_traced(x))


def test_common_subexpression_elimination_keeps_random_draws():
    """Test that two independent random draws are not merged into one."""

    def f(x: Tensor) -> Tensor:
        return x * randn_like(x) + x * randn_like(x)

    x = arange(10.0)

    f_traced, _ = capture_graph(f, (x,))
    common_subexpression_elimination(f_traced.graph)
    f_traced.recompile()

    # Both draws are still used
    _randn_target = torch.ops.aten.randn_like.default
    draws = count_nodes(f_traced.graph, lambda n: n.target == _randn_target and n.users)
    assert draws == 2

    # With the same seed, the graph makes the same two draws as the function
    manual_seed(0)
    f_x = f(x)
    manual_seed(0)
    assert_close(f_x, f_traced(x))


def test_common_subexpression_elimination_keeps_unequal_constants():
    """Test that constants which only compare equal in Python are not merged."""

    def f(x: Tensor) -> tuple[Tensor, ...]:
        # 1 == 1.0, but the sums differ in dtype; 0.0 == -0.0, but the products in sign
        return x + 1, x + 1.0, x * 0.0, x * -0.0

    x = arange(10)

    f_traced, _ = capture_graph(f, (x,))
    f_x = f_traced(x)
    common_subexpression_elimination(f_traced.graph)
    f_traced.recompile()

    for before, after in zip(f_x, f_traced(x)):
        assert_close(before, after)  # compares the dtypes, too
        assert signbit(before).equal(signbit(after))
