"""Interpreter-based Taylor mode automatic differentiation (jets).

This module defines the `JetInterpreter`, which extends `torch.fx.Interpreter`
to execute a traced PyTorch computation graph while substituting ATen operations
with their Taylor mode (jet) equivalents on-the-fly. Unlike the graph-rewriting
approach of a `Transformer`, the interpreter propagates real values (or proxy
tensors under `make_fx`) and uses `isinstance` against ``JetTuple`` to
distinguish Taylor-expanded arguments from constants.

The same interpreter handles both standard and collapsed Taylor mode via the
``collapsed`` constructor flag, which wraps non-constant placeholders as
``JetTuple(..., collapsed=...)``. Each op has one rule in the shared ``RULES``
registry (:mod:`jet._rules`), which reads the mode off its jet arguments.
"""

from typing import Any

from torch import Tensor
from torch.fx import GraphModule, Interpreter
from torch.fx.immutable_collections import immutable_dict, immutable_list
from torch.fx.node import Argument, Target
from torch.utils._pytree import tree_leaves, tree_map

from jet._rules import RULES
from jet.primitives import JetTuple, _has_jet_arg, _is_batched, _slot_shape
from jet.utils import Jet, PyTree


def _mutable(tree: PyTree[Jet]) -> PyTree[Jet]:
    """Replace fx's immutable lists and dicts in an output by ``list`` and ``dict``.

    The interpreter hands back an output's lists and dicts as immutable ones,
    which cannot be modified or passed back in as an argument.
    """

    def rebuild(node: Any) -> Any:
        if isinstance(node, immutable_list):
            return [_mutable(n) for n in node]
        if isinstance(node, immutable_dict):
            return {key: _mutable(n) for key, n in node.items()}
        return node

    immutable = (immutable_list, immutable_dict)
    return tree_map(rebuild, tree, is_leaf=lambda x: isinstance(x, immutable))


class JetInterpreter(Interpreter):
    """Interpreter that swaps in jet operations during execution.

    For each ``call_function`` node, the interpreter checks whether any
    argument is a jet tuple (a Taylor-expanded value). If so, it
    dispatches to the corresponding jet operation from the configured mapping;
    otherwise it falls through to the original ATen operation. The Taylor-
    expansion order ``K`` is inferred inside each jet op from its arguments (a
    jet tuple is ``(primal, c_1, ..., c_K)``).

    Args:
        module: The traced computation graph module to interpret.
        collapsed: If ``True``, propagate collapsed ``JetTuple`` values
            (collapsed Taylor mode, where the highest-order coefficient is
            already summed over directions). If ``False`` (default), propagate
            standard ``JetTuple`` values.
    """

    def __init__(self, module: GraphModule, collapsed: bool = False) -> None:
        """Initialize the JetInterpreter."""
        super().__init__(module)
        self.collapsed: bool = collapsed
        #: The number of directions of the current run (``None`` in standard mode).
        self.R: int | None = None

    def run(self, K: int, R: int | None, *args: Tensor, **kwargs: Any) -> PyTree[Jet]:
        """Run the graph, then unwrap interpreter-internal jet types.

        ``K`` and ``R`` come from the validator that already inspected
        ``args``; passing them explicitly avoids re-deriving them from
        ``args[0]`` here. Used by :meth:`_normalize` to expand constant
        outputs to the right shapes, and ``R`` by :meth:`_check_output`.
        """
        self.R = R
        result = super().run(*args, **kwargs)
        return _mutable(self._normalize(result, K, R))

    def placeholder(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        """Wrap each placeholder value in a ``JetTuple``, unless it is constant.

        A value whose coefficients are all ``None`` does not change along the
        path. Its primal enters the graph as a plain tensor, like a tensor that
        the function closes over, so ops on it run natively.

        Args:
            target: The name of the placeholder.
            args: Positional arguments of the node.
            kwargs: Keyword arguments of the node.

        Returns:
            The value as a ``JetTuple``, or its primal if it is constant.
        """
        value = super().placeholder(target, args, kwargs)
        if len(value) > 1 and all(c is None for c in value[1:]):
            return value[0]
        return JetTuple(value, collapsed=self.collapsed)

    def call_function(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        """Dispatch to ``RULES[target]`` when any arg is a jet tuple.

        Args:
            target: The function or callable to execute.
            args: Positional arguments of the node.
            kwargs: Keyword arguments of the node.

        Returns:
            The result of the jet operation (a jet tuple) or the original op.

        Raises:
            NotImplementedError: If a Taylor-dependent op has no jet rule.
        """
        if _has_jet_arg((*args, *kwargs.values())):
            rule = RULES.get(target)
            if rule is None:
                raise NotImplementedError(
                    f"No jet rule for {target}. Please file an issue."
                )
            result = rule(*args, **kwargs)
            self._check_output(result, target)
            return result
        return super().call_function(target, args, kwargs)

    def _check_output(self, result: Any, target: Target) -> None:
        """Check the mode and the coefficient shapes of every jet a rule returns.

        A single, central guard at the dispatch site, which names the op. A
        coefficient that is smaller than its primal would otherwise broadcast
        in the next op, or be summed, and give a wrong result without an error.

        Args:
            result: What the rule returned: a ``JetTuple``, a constant, ``None``,
                or a tuple or list of them (an op with several outputs). Only the
                ``JetTuple`` entries are checked, and of these only the tensor
                coefficients (a ``None`` is a symbolic zero and has no shape).
            target: The op whose rule returned ``result``.

        Raises:
            RuntimeError: If a ``JetTuple`` has the wrong ``collapsed`` flag, or
                a coefficient whose shape is not the one its primal implies:
                ``(R, *primal.shape)`` for a collapsed ``c_1..c_{K-1}``,
                ``primal.shape`` otherwise.
        """
        if isinstance(result, JetTuple):  # most ops; skips the tree traversal
            leaves = (result,)
        else:
            leaves = tree_leaves(result, is_leaf=lambda x: isinstance(x, JetTuple))
        for leaf in leaves:
            if not isinstance(leaf, JetTuple):
                continue
            if leaf.collapsed != self.collapsed:
                raise RuntimeError(
                    f"the jet rule for {target} returned a JetTuple with "
                    f"collapsed={leaf.collapsed}, but the interpreter is running "
                    f"in collapsed={self.collapsed} mode"
                )
            shape, K = leaf[0].shape, len(leaf) - 1
            for k, c in enumerate(leaf[1:], start=1):
                if c is None:
                    continue
                batched = _is_batched(k, K, self.collapsed)
                expected = (self.R, *shape) if batched else shape
                if c.shape != expected:
                    raise RuntimeError(
                        f"the jet rule for {target} returned a coefficient of "
                        f"order {k} with shape {tuple(c.shape)}, expected "
                        f"{tuple(expected)} for a primal of shape {tuple(shape)}. "
                        "This is a bug in torch-jet. Please report it at "
                        "https://github.com/f-dangel/torch-jet/issues."
                    )

    def _normalize(
        self, result: PyTree[JetTuple | Tensor], K: int, R: int | None
    ) -> PyTree[Jet]:
        """Convert the pytree-of-jets into a pytree of plain tuples.

        Each ``JetTuple`` leaf becomes a plain ``(f_0, ..., f_K)`` tuple; its
        symbolic-zero (``None``) coefficients are materialized as dense zeros.
        Constant tensor leaves (outputs that depend on no non-constant input) are
        expanded to zero-coefficient jets. Both follow the mode's shape
        contract: standard returns ``K`` zeros of the primal's shape; collapsed
        returns ``K - 1`` zeros of shape ``(R, *S)`` plus one zero of ``S``.
        """

        def _normalize_leaf(node: Any) -> Jet:
            if not isinstance(node, JetTuple):
                node = (node, *[None] * K)  # give a constant K symbolic zeros
            primal, *coeffs = node
            return (
                primal,
                *(
                    self._dense_zero(primal, k, K, R) if c is None else c
                    for k, c in enumerate(coeffs, start=1)
                ),
            )

        return tree_map(
            _normalize_leaf, result, is_leaf=lambda x: isinstance(x, (JetTuple, Tensor))
        )

    def _dense_zero(self, primal: Tensor, k: int, K: int, R: int | None) -> Tensor:
        """A dense zero for the order-``k`` coefficient of a leaf with ``primal``.

        Used for a constant leaf and for a symbolic-zero coefficient of a jet
        leaf (see :func:`_slot_shape`). Every slot gets its own allocation, so
        mutating one coefficient in place never changes another.
        """
        return primal.new_zeros(_slot_shape(primal, k, K, self.collapsed, R))
