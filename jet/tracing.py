"""Utility functions for capturing compute graphs in PyTorch."""

from functools import partial
from typing import Any, Callable
from warnings import warn

from torch import Tensor, no_grad, ops
from torch.func import functionalize
from torch.fx import GraphModule
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode
from torch.nn.functional import batch_norm
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import TreeSpec, tree_flatten, tree_unflatten

from jet.utils import PyTree

# Ops the tracer leaves behind, mapped to the op each is replaced by: in-place
# ops to their out-of-place equivalents, and ``view`` to ``reshape`` (same
# result, never fails).
_REPLACEMENTS = {
    ops.aten.squeeze_.dim: ops.aten.squeeze.dim,
    ops.aten.as_strided_.default: ops.aten.as_strided.default,
    ops.aten.add_.Scalar: ops.aten.add.Scalar,
    ops.aten.view.default: ops.aten.reshape.default,
}


def _decomposed() -> dict:
    """Collect the ATen decompositions of the backward ops traced through them.

    Each decomposition is the formula a hand-written rule would compute anyway,
    and every op in it has a rule. Only graphs that contain one of these ops
    change. The cudnn batch-norm backward decomposes to the native one in
    training mode, which reads the batch statistics the forward rule returns.

    The table lives in the private ``torch._decomp`` module. If a torch release
    moves it, the library stays importable and only a jet of a graph that
    contains one of these ops raises (``NotImplementedError``, no jet rule).
    """
    try:
        from torch._decomp import get_decompositions
    except ImportError:
        warn(
            "torch._decomp is unavailable; jets of decomposed backward ops will raise.",
            stacklevel=2,
        )
        return {}
    return get_decompositions(
        [
            ops.aten.native_layer_norm_backward.default,
            ops.aten.native_batch_norm_backward.default,
            ops.aten.cudnn_batch_norm_backward.default,
            ops.aten._softmax_backward_data.default,
            ops.aten._log_softmax_backward_data.default,
            ops.aten.sigmoid_backward.default,
            ops.aten.mse_loss_backward.default,
        ]
    )


#: Backward ops that are traced through their ATen decomposition instead of
#: getting a jet rule (see :func:`_decomposed`).
DECOMPOSED = _decomposed()

#: Fake-tensor mode skips kernel execution and just propagates shape/dtype,
#: cutting trace time substantially on deep models. ``_allow_non_fake_inputs``
#: is needed because callers' modules close over real ``nn.Parameter`` tensors.
_make_fx = partial(
    make_fx,
    tracing_mode="fake",
    _allow_non_fake_inputs=True,
    decomposition_table=DECOMPOSED,
)


def _batch_norm(
    input: Tensor,
    running_mean: Tensor | None,
    running_var: Tensor | None,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    training: bool = False,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> Tensor:
    """``F.batch_norm``, written out where it writes running statistics in place.

    A trace of the fused op in training mode does not show these writes.

    Raises:
        NotImplementedError: If a running statistic is not a tensor of the
            traced function, e.g. a buffer of a module that is called directly.
    """
    if not training or running_mean is None or running_var is None:
        stats = (running_mean, running_var)
        return batch_norm(input, *stats, weight, bias, training, momentum, eps)
    dims, shape = [0, *range(2, input.ndim)], (1, -1, *(1,) * (input.ndim - 2))
    mean = input.mean(dims)
    centered = input - mean.view(shape)
    var = (centered**2).mean(dims)
    count = input.numel() // input.shape[1]
    try:
        # The op's own side effect. Like the op, it leaves no reverse-mode graph.
        with no_grad():
            running_mean.copy_((1 - momentum) * running_mean + momentum * mean)
            unbiased = var * (count / (count - 1))
            running_var.copy_((1 - momentum) * running_var + momentum * unbiased)
    except RuntimeError as e:
        if "non-functional tensor" not in str(e):
            raise
        raise NotImplementedError(
            "Batch norm in training mode writes its running statistics, which must "
            "be tensors of the traced function: pass the buffers as an argument, "
            "clone them, use torch.func.functional_call, and return them."
        ) from e
    out = centered * (var + eps).rsqrt().view(shape)
    out = out if weight is None else out * weight.view(shape)
    return out if bias is None else out + bias.view(shape)


class _WriteOut(TorchFunctionMode):
    """Replace ``F.batch_norm`` by :func:`_batch_norm` while a function is traced."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        """Dispatch ``func``, swapping ``F.batch_norm`` for :func:`_batch_norm`."""
        return (_batch_norm if func is batch_norm else func)(*args, **(kwargs or {}))


def capture_graph(
    f: Callable[[*tuple[PyTree[Tensor], ...]], PyTree[Tensor]],
    mock_args: tuple[PyTree[Tensor], ...],
) -> tuple[GraphModule, TreeSpec]:
    """Capture the compute graph of ``f`` as a ``GraphModule``.

    The returned ``GraphModule``'s ``forward`` takes the flat tensor leaves
    of ``mock_args`` as positional arguments -- ``make_fx`` cannot trace
    through pytree containers, so ``mock_args`` is flattened and ``f`` is
    traced over those flat leaves. To call the captured graph with ``f``'s
    original pytree shape, use the second return value, ``in_spec``, to
    flatten new arguments in the order the graph expects:

    ```python
    mod, in_spec = capture_graph(f, mock_args)
    out = mod(*in_spec.flatten_up_to(args))
    ```

    Output structure is passed through unchanged -- whatever ``f`` returns
    (single tensor, tuple, dict, arbitrary pytree), ``make_fx``'s pytree
    codegen reconstructs on each call.

    Two small passes clean up the traced graph: in-place ops are replaced by
    their out-of-place equivalents, and ``aten.view`` by ``aten.reshape``.
    ``make_fx`` bakes the trace-time strides into every ``view``; a compiler
    (e.g. inductor) may lay out an upstream tensor differently and then refuse
    the ``view``, whereas ``reshape`` views where it can and copies otherwise.

    Args:
        f: Callable to trace (plain function, ``nn.Module``, ``GraphModule``,
            etc.). May accept pytrees of tensors as positional args.
        mock_args: Mock inputs (pytrees of tensors) matching ``f``'s positional
            args, provided as a tuple. Only shapes and dtypes matter, so the
            same tensor may be passed for several arguments.

    Returns:
        A pair ``(mod, in_spec)`` where ``mod`` is a ``GraphModule`` whose
        forward takes the flat tensor leaves of ``mock_args``, and
        ``in_spec`` is the ``TreeSpec`` of ``mock_args``. Use
        ``in_spec.flatten_up_to(args)`` to obtain the flat leaves in the
        order ``mod`` expects.

    Raises:
        TypeError: If ``mock_args`` is not a ``tuple``. Wrap a single
            positional argument as ``(x,)``.
        NotImplementedError: If ``f`` turns a tensor that depends on its
            arguments into a Python number, or if the trace keeps an in-place op.

    Examples:
        >>> from torch import allclose, ones, sin, zeros
        >>> from jet import capture_graph
        >>> mod, in_spec = capture_graph(sin, (zeros(3),))
        >>> x = ones(3)
        >>> allclose(mod(*in_spec.flatten_up_to((x,))), sin(x))
        True
    """
    if not isinstance(mock_args, tuple):
        raise TypeError(
            f"mock_args must be a tuple of f's positional arguments, got "
            f"{type(mock_args).__name__}; wrap a single argument as ``(x,)``."
        )
    _assert_traceable_signature(mock_args)
    flat_mocks, in_spec = tree_flatten(mock_args)

    def flat_f(*flat_tensors: Tensor) -> PyTree[Tensor]:
        with _WriteOut():
            return f(*tree_unflatten(list(flat_tensors), in_spec))

    try:
        mod = _make_fx(functionalize(flat_f))(*_distinct(flat_mocks))
    except GuardOnDataDependentSymNode as e:
        raise NotImplementedError(
            "The function turns a tensor that depends on its arguments into a "
            "Python number, which a trace cannot follow. Batch norm in training "
            "mode with momentum=None does (1 / num_batches_tracked)."
        ) from e
    _replace_ops(mod)
    _assert_functional(mod)
    mod.graph.eliminate_dead_code()
    mod.recompile()
    return mod, in_spec


def freeze(
    f: Callable[[*tuple[PyTree[Tensor], ...]], PyTree[Tensor]],
    args: tuple[PyTree[Tensor], ...],
) -> Callable[[*tuple[PyTree[Tensor], ...]], PyTree[Tensor]]:
    """Trace ``f`` once on ``args`` and return a callable on the same pytree.

    The callable returned by :func:`jet.jet` interprets the captured graph of
    ``f`` node by node at call time, so the Taylor order, the number of
    directions, and the leaf shapes may change between calls. Dynamo cannot
    trace that interpreter, so ``torch.compile`` does not work on it. This
    helper captures the graph of the jet computation for one fixed set of
    arguments and wraps it in a callable that takes the same pytree, which
    ``torch.compile`` handles.

    Everything is fixed at trace time: the pytree structure of ``args`` (for
    jet arguments: the order ``K``, the direction count ``R``, and collapsed
    or not), and every leaf's shape, dtype, and device. A ``None`` leaf (a
    jet's symbolic-zero coefficient, see :func:`jet.jet`) must be ``None`` at
    call time too. Calling the frozen function with different arguments
    raises. The plain jet callable stays flexible.

    Args:
        f: Callable to trace (e.g. a jet function). May accept pytrees of
            tensors as positional args.
        args: Positional arguments (pytrees of tensors) to trace ``f`` on,
            provided as a tuple.

    Returns:
        A callable that accepts arguments of the same pytree structure,
        shapes, dtypes, and devices as ``args`` and runs the captured graph.

    Raises:
        ValueError: At call time, if the arguments differ from ``args`` in
            pytree structure or in a leaf's shape, dtype, or device.

    Examples:
        >>> from torch import allclose, ones, sin, zeros
        >>> from jet import freeze
        >>> frozen = freeze(sin, (zeros(3),))
        >>> allclose(frozen(ones(3)), sin(ones(3)))
        True
    """
    mod, in_spec = capture_graph(f, args)
    leaves = tree_flatten(args)[0]
    signature = [None if t is None else (t.shape, t.dtype, t.device) for t in leaves]

    def frozen(*new_args: PyTree[Tensor]) -> PyTree[Tensor]:
        new_leaves, new_spec = tree_flatten(new_args)
        if new_spec != in_spec:
            raise ValueError(
                f"frozen function expects {len(leaves)} tensor leaves with the "
                f"trace-time pytree structure, got {len(new_leaves)} leaves with "
                "a different structure (order, direction count, or nesting)."
            )
        for i, (t, sig) in enumerate(zip(new_leaves, signature)):
            if sig is None:
                if t is not None:
                    raise ValueError(f"leaf {i} was None at trace time, got a tensor.")
                continue
            shape, dtype, device = sig
            if t is None:
                raise ValueError(f"leaf {i} was a tensor at trace time, got None.")
            if (t.shape, t.dtype, t.device) != (shape, dtype, device):
                raise ValueError(
                    f"leaf {i} has shape {tuple(t.shape)}, dtype {t.dtype}, "
                    f"device {t.device}; expected shape {tuple(shape)}, dtype "
                    f"{dtype}, device {device}."
                )
        return mod(*new_leaves)

    return frozen


def _distinct(leaves: list[Any]) -> list[Any]:
    """Replace every repeated tensor object by a view of itself.

    ``make_fx`` tells its inputs apart by object identity: a tensor passed
    twice would be traced as one input. A view is a new object on the same
    memory, so nothing is copied.

    Args:
        leaves: The flat leaves to trace on (tensors or ``None``).

    Returns:
        The leaves, with pairwise distinct tensor objects.
    """
    seen, out = set(), []
    for m in leaves:
        if isinstance(m, Tensor) and id(m) in seen:
            m = m.view_as(m)
        seen.add(id(m))
        out.append(m)
    return out


def _assert_traceable_signature(args: tuple[Any, ...]) -> None:
    """Reject the argument signature that ``make_fx`` mistraces.

    ``make_fx`` misreads a two-argument call whose first argument is tuple-rooted
    and whose second is a ``dict`` as an ``(args, kwargs)`` call and emits a
    broken input template (pytorch/pytorch#185640). Every other signature -- a
    lone ``dict``, a ``dict`` first, three or more arguments, or ``list`` +
    ``dict`` -- traces correctly, as do ``dict`` outputs.

    Args:
        args: The positional arguments that will be passed to the traced
            function (e.g. ``mock_args``).

    Raises:
        NotImplementedError: If the signature is the unsupported
            ``(tensor-or-tuple, dict)``.
    """
    if (
        len(args) == 2
        and isinstance(args[0], (Tensor, tuple))
        and isinstance(args[1], dict)
    ):
        raise NotImplementedError(
            "make_fx cannot trace a two-argument function whose first argument "
            "is a tensor/tuple and whose second is a dict, due to a codegen bug "
            "(pytorch/pytorch#185640). Work around it by putting the dict "
            "argument first, adding another argument, or bundling the arguments "
            "into a single tuple/list."
        )


def _replace_ops(mod: GraphModule) -> None:
    """Retarget every node whose op is a key of ``_REPLACEMENTS``.

    Args:
        mod: The graph module to modify in place.
    """
    for node in mod.graph.nodes:
        if node.op == "call_function" and node.target in _REPLACEMENTS:
            node.target = _REPLACEMENTS[node.target]


def _assert_functional(mod: GraphModule) -> None:
    """Refuse a graph in which an in-place op is left.

    The tracer turns writes into values of the graph. One that it leaves, e.g.
    into a tensor that the function closes over, would run on each call and would
    not be differentiated.

    Args:
        mod: The graph module to check.

    Raises:
        NotImplementedError: If the schema of a node's op is mutable.
    """
    for node in mod.graph.nodes:
        if getattr(getattr(node.target, "_schema", None), "is_mutable", False):
            raise NotImplementedError(
                f"The trace keeps the in-place op {node.target}, which a jet does "
                "not run. If the function writes into an argument or into a tensor "
                "it closes over, pass that tensor as an argument, clone it, write "
                "into the clone, and return it."
            )
