"""Taylor-mode (jet) transforms: ``jet``, ``_rev_jet``, ``_uncollapsed_via_vmap``."""

from math import factorial
from typing import Callable

from torch import Tensor, stack, tensor, zeros_like
from torch.autograd import grad
from torch.func import vmap
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

from jet.jet_interpreter import JetInterpreter
from jet.tracing import _outside_write, _WriteOut, capture_graph
from jet.utils import Jet, PyTree, _is_jet_leaf
from jet.validation import validate_input_jet


def jet(
    f: Callable[[*tuple[PyTree[Tensor], ...]], PyTree[Tensor]],
    mock_args: tuple[PyTree[Tensor], ...],
    collapsed: bool = False,
) -> Callable[[*tuple[PyTree[Jet], ...]], PyTree[Jet]]:
    """Overload a function with its Taylor-mode equivalent.

    The returned function is K-polymorphic: the derivative order is inferred
    per call from the number of coefficients in the input jet tuples. The
    ``collapsed`` flag selects between two propagation regimes (the
    coefficient shape contract for each mode is given below); to freeze the
    order into an FX [`GraphModule`][torch.fx.GraphModule] (e.g. for graph passes
    like CSE), apply [`capture_graph`][jet.capture_graph] to the returned callable
    yourself.

    - **standard mode** (``collapsed=False``): every coefficient ``c_k`` has
      the primal's shape ``S``.
    - **collapsed mode** (``collapsed=True``): coefficients ``c_1..c_{K-1}``
      have shape ``(R, *S)`` carrying ``R`` directions; ``c_K`` has shape ``S``
      (already summed over the directions). The K-th output coefficient is
      likewise returned collapsed. This exploits that the highest-order
      coefficient enters linearly, so it can be summed eagerly to propagate
      smaller tensors through the graph. Requires ``K >= 2`` and ``R`` may
      vary per call.

    In either mode an input coefficient may be ``None``: a symbolic zero, a
    coefficient known to vanish by construction (the second coefficient of a
    Laplacian's input jet, say). The rules skip every term it would contribute
    instead of computing it on zeros. An input whose coefficients are all
    ``None`` is a constant, e.g. integer labels. Ops on it run as in ``f``, so
    they need no rule. Collapsed mode needs a tensor among ``c_1..c_{K-1}`` of
    at least one input, which carries ``R``. The output never contains ``None``.

    ``f`` may read tensors that it closes over, e.g. the parameters of a module,
    but it must not write in place into them or into its arguments, because a
    jet would not differentiate such a write. To update a tensor, pass it as an
    argument, clone it, write into the clone, and return it. ``jet`` raises for
    the writes it finds when it traces ``f``. This check is best effort, e.g. it
    cannot see a write that an operation does not declare.

    Args:
        f: Function to overload. May accept and return pytrees of tensors.
        mock_args: Mock input tensors (or pytrees of tensors) for tracing
            ``f``'s compute graph, provided as a tuple matching the positional
            arguments of ``f``. Only shapes and dtypes matter, not the values.
        collapsed: Select between the two propagation regimes above. Default:
            ``False`` (standard mode).

    Returns:
        A callable ``jet_f(*args)`` taking one positional argument per
        argument of ``f``. Each argument is a pytree mirroring the
        corresponding ``mock_args`` entry but with every tensor leaf
        replaced by a tuple ``(primal, c_1, ..., c_K)`` bundling the primal
        with its ``K`` Taylor coefficients. Returns a pytree mirroring ``f``'s
        output structure with each tensor leaf replaced by
        ``(f_0, f_1, ..., f_K)``.

    Raises:
        NotImplementedError: If ``f`` writes in place into one of its arguments
            or into a tensor that it closes over. Or if ``jet`` is called
            inside a ``torch.func`` transform such as ``grad`` or ``vmap``, or
            inside a function that a jet traces: build the jet outside.

    Examples:
        **Single-input**

        >>> from torch import sin, zeros, Tensor
        >>> from jet import jet
        >>> jet_f = jet(sin, (zeros(1),))
        >>> x0, x1, x2 = Tensor([0.123]), Tensor([-0.456]), Tensor([0.789])
        >>> f0, f1, f2 = jet_f((x0, x1, x2))

        **Multi-input**

        >>> from torch import cos
        >>> f = lambda x, y: sin(x) * cos(y)
        >>> jet_f = jet(f, (zeros(3), zeros(3)))
        >>> x, y = Tensor([0.1, 0.2, 0.3]), Tensor([0.4, 0.5, 0.6])
        >>> vx, vy = Tensor([1.0, 0.0, 0.0]), Tensor([0.0, 1.0, 0.0])
        >>> f0, f1 = jet_f((x, vx), (y, vy))

        **Symbolic zero** (a higher coefficient known to vanish, e.g. along a
        straight line ``x0 + t * x1``; the output is still dense)

        >>> jet_f = jet(sin, (zeros(1),))
        >>> f0, f1, f2 = jet_f((x0, x1, None))  # symbolic zero
        >>> g0, g1, g2 = jet_f((x0, x1, zeros(1)))  # materialized zero
        >>> assert f0.allclose(g0) and f1.allclose(g1) and f2.allclose(g2)

        **In-place write** (refused if it goes into a tensor from outside ``f``)

        >>> counter = zeros(1)
        >>> def f(x):
        ...     counter.add_(1)  # writes into a tensor that f closes over
        ...     return x * counter
        >>> try:
        ...     jet(f, (zeros(1),))
        ... except NotImplementedError:
        ...     print("refused")
        refused

        Pass the tensor as an argument, clone it, write into the clone, and
        return it. Its new value is then part of the jet.

        >>> def g(counter, x):
        ...     counter = counter.clone().add_(1)
        ...     return x * counter, counter
        >>> jet_g = jet(g, (zeros(1), zeros(1)))
        >>> (g0, g1), (c0, c1) = jet_g((zeros(1), None), (x0, x1))  # a constant
        >>> assert c0.allclose(Tensor([1.0])) and g0.allclose(x0)

        **Batch norm in training mode**

        In training mode, batch norm updates its running mean and variance,
        which the model keeps in buffers. The new values depend on the input,
        so they have Taylor coefficients too. As with the in-place write above,
        pass the buffers as an argument, clone them, and return them. They
        then come back as jets.

        >>> from torch import rand, zeros_like
        >>> from torch.func import functional_call
        >>> from torch.nn import BatchNorm1d
        >>> model = BatchNorm1d(3)
        >>> def f(buffers, x):
        ...     buffers = {name: b.clone() for name, b in buffers.items()}
        ...     return functional_call(model, buffers, (x,)), buffers
        >>> buffers, x, v = dict(model.named_buffers()), rand(4, 3), rand(4, 3)
        >>> jet_f = jet(f, (buffers, x))
        >>> jet_buffers = {name: (b, zeros_like(b)) for name, b in buffers.items()}
        >>> (f0, f1), new_buffers = jet_f(jet_buffers, (x, v))
        >>> mean0, mean1 = new_buffers["running_mean"]
        >>> # The new mean is (1 - momentum) * old mean + momentum * x.mean(0),
        >>> # so its first Taylor coefficient is momentum * v.mean(0).
        >>> assert mean1.allclose(model.momentum * v.mean(0))
    """
    # Attention is traced on its math path. A fused kernel cannot propagate
    # Taylor coefficients, which need the softmax structure explicit, and its
    # backward kernel has no rule, so a jet loses nothing by not seeing it. On
    # MPS the math backend is itself one kernel, which has a rule. Batch norm
    # is written out where the fused op hides its writes of running statistics.
    with sdpa_kernel(SDPBackend.MATH), _WriteOut():
        mod, _ = capture_graph(f, mock_args)
    if (write := _outside_write(mod)) is not None:
        raise NotImplementedError(
            f"The trace keeps the in-place op {write.target}. It writes into an "
            "argument or into a tensor that the function closes over, which a jet "
            "would not differentiate. Clone the tensor inside the function, write "
            "into the clone, and return it if needed."
        )
    interp = JetInterpreter(mod, collapsed=collapsed)

    def transformed(*args: PyTree[Jet]) -> PyTree[Jet]:
        leaves, K, R = validate_input_jet(mock_args, args, collapsed=collapsed)
        return interp.run(K, R, *leaves)

    return transformed


def _rev_jet(
    f: Callable[[*tuple[PyTree[Tensor], ...]], PyTree[Tensor]], detach: bool = True
) -> Callable[[*tuple[PyTree[Jet], ...]], PyTree[Jet]]:
    """Implement Taylor-mode via nested reverse-mode autodiff.

    Serves as a reference implementation for testing ``jet``. See :func:`jet`
    for the pytree-of-jets convention; the derivative order is inferred per
    call from the input jets.

    Args:
        f: Function to overload. May accept and return pytrees of tensors.
        detach: Whether to detach the output from the computation graph.
            Default: ``True``.

    Returns:
        A callable ``jet_f(*args)`` with the same convention as :func:`jet`.
    """
    grad_kwargs = {
        "allow_unused": True,
        "materialize_grads": True,
        "create_graph": True,
    }

    def _grad(f: Tensor, X: Tensor) -> Tensor:
        """Gradient of ``f`` w.r.t. ``X`` if ``f`` requires grad, else zeros."""
        return grad(f, X, **grad_kwargs)[0] if f.requires_grad else zeros_like(X)

    def jet_f(*args: PyTree[Jet]) -> PyTree[Jet]:
        """Compute the function and its Taylor coefficients."""
        leaves, in_spec = tree_flatten(args, is_leaf=_is_jet_leaf)
        K = len(leaves[0]) - 1

        def path(t: Tensor) -> tuple[PyTree[Tensor], ...]:
            """Construct the Taylor path
            x_0 + t * x_1 + t^2 / 2 * x_2 + ... + t^k / k! x_k.
            It tracks ``f``'s dependence on the primal values and Taylor coefficients.
            """  # noqa: D205
            taylor_series = [
                leaf[0] + sum(t**k / factorial(k) * leaf[k] for k in range(1, K + 1))
                for leaf in leaves
            ]
            return tree_unflatten(taylor_series, in_spec)

        x0 = leaves[0][0]
        t = tensor(0.0, requires_grad=True, dtype=x0.dtype, device=x0.device)
        f_paths = f(*path(t))

        f_paths, out_spec = tree_flatten(f_paths)

        flat_taylor_coeffs_out = [
            [zeros_like(f_path).flatten() for f_path in f_paths] for _ in range(K)
        ]

        for path_idx, f_path in enumerate(f_paths):
            for i, path_node in enumerate(f_path.flatten()):
                dnf_dt = path_node
                for order in range(K):
                    dnf_dt = _grad(dnf_dt, t)
                    flat_taylor_coeffs_out[order][path_idx][i] = (
                        dnf_dt.detach() if detach else dnf_dt
                    )

        out_jets = [
            (
                f_path.detach() if detach else f_path,
                *(
                    flat_taylor_coeffs_out[order][path_idx].reshape_as(f_path)
                    for order in range(K)
                ),
            )
            for path_idx, f_path in enumerate(f_paths)
        ]
        return tree_unflatten(out_jets, out_spec)

    return jet_f


def _uncollapsed_via_vmap(
    f: Callable[[*tuple[PyTree[Tensor], ...]], PyTree[Tensor]],
    mock_args: tuple[PyTree[Tensor], ...],
    randomization: tuple[str, int] | None,
) -> Callable[[*tuple[PyTree[Jet], ...]], PyTree[Jet]]:
    """Build a collapsed-jet-compatible function from standard ``jet`` + ``vmap``.

    The returned function has the same calling convention as
    :func:`jet` with ``collapsed=True``: each positional argument is a pytree
    whose tensor leaves are tuples ``(primal, c_1, ..., c_K)`` where
    coefficients of orders 1..K-1 are batched (leading direction dim ``R``)
    and the order-K coefficient is collapsed (no ``R`` dim). The output's K-th
    coefficient is likewise returned collapsed. ``K`` is inferred per call
    from the inputs.

    Used as a reference implementation against which the in-interpreter
    collapsed path (``jet(..., collapsed=True)``) is compared in tests.
    """
    jet_f = jet(f, mock_args)
    # ``in_spec`` is structural (no leaf values), so compute it once from
    # ``mock_args`` and reuse it for every cjet_f call to rebuild per-direction
    # args inside vmap. The validator confirms ``args`` matches this structure.
    _, in_spec = tree_flatten(mock_args)

    def cjet_f(*args: PyTree[Jet]) -> PyTree[Jet]:
        leaves, K, R = validate_input_jet(mock_args, args, collapsed=True)
        primals = [leaf[0] for leaf in leaves]

        # The order-K output is linear in c_K, so feed the full (un-batched)
        # order-K coefficient into a single vmap direction (zeros into the rest)
        # and let the per-direction sum below recover one c_K contribution;
        # sharing the full c_K across every direction would overcount it R-fold,
        # diverging from the collapsed semantics for non-zero c_K.
        def batch_cK(cK: Tensor) -> Tensor:
            zeros = zeros_like(cK)
            return stack([cK, *(zeros for _ in range(R - 1))])

        # Per-leaf batched coefficients of orders 1..K, each carrying dim R:
        # orders 1..K-1 come batched from the inputs, order K is built above.
        batched = [[*leaf[1:K], batch_cK(leaf[K])] for leaf in leaves]

        def single_direction(batched: list[list[Tensor]]) -> PyTree[Jet]:
            # Rebuild per-leaf standard jets from this direction's coefficients.
            per_leaf_jets = [(p, *coeffs) for p, coeffs in zip(primals, batched)]
            return jet_f(*tree_unflatten(per_leaf_jets, in_spec))

        vmapped = vmap(
            single_direction,
            randomness="error" if randomization is None else "different",
        )
        result = vmapped(batched)

        # De-batch order 0 (identical across directions) and collapse order K.
        def _collapse_leaf(leaf: Jet) -> Jet:
            return (leaf[0][0], *leaf[1:K], leaf[K].sum(0))

        return tree_map(_collapse_leaf, result, is_leaf=_is_jet_leaf)

    return cjet_f
