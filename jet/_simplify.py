"""Functions to simplify a compute graph captured with `torch.fx`."""

from torch.fx import Graph


def common_subexpression_elimination(graph: Graph) -> bool:
    """Replace duplicate subexpressions with a single node.

    In a graph from `capture_graph`, random operations are never merged.

    Args:
        graph: The graph to be optimized.

    Returns:
        Whether a subexpression was replaced.

    Examples:
        >>> from torch import allclose, ones, zeros
        >>> from jet import capture_graph, common_subexpression_elimination
        >>> # ``x + x`` appears twice, so tracing emits two identical add nodes.
        >>> mod, _ = capture_graph(lambda x: (x + x) + (x + x), (zeros(3),))
        >>> sum(n.op == "call_function" for n in mod.graph.nodes)
        3
        >>> common_subexpression_elimination(mod.graph)  # collapses the duplicate
        True
        >>> sum(n.op == "call_function" for n in mod.graph.nodes)
        2
        >>> # CSE edits the graph in place; recompile so ``mod`` uses the new graph.
        >>> _ = mod.recompile()
        >>> allclose(mod(ones(3)), 4 * ones(3))
        True
    """
    nodes = {}

    replaced = False

    for node in list(graph.nodes):
        # a random draw or a write: two calls are not one
        if node.op == "call_function" and node.is_impure():
            continue
        # ``repr`` separates constants that compare equal: 1 and 1.0, 0.0 and -0.0
        arguments = (node.args, node.kwargs)
        node_hash = (node.op, node.target, *arguments, repr(arguments))
        if node_hash in nodes:
            node.replace_all_uses_with(nodes[node_hash])
            replaced = True
        else:
            nodes[node_hash] = node

    if replaced:
        graph.eliminate_dead_code()

    return replaced
