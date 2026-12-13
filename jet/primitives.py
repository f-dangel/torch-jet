"""Implementation of AD primitives in Taylor-mode arithmetic.

A *primitive* is an irreducible jet rule -- an op that is not expressed in terms
of other rules (those live in :mod:`jet.compositions`). Each rule is one body
that reads ``collapsed`` off its input and serves both modes. Collapsed Taylor
mode propagates a single "collapsed jet" with mixed shapes:

  - Coefficient 0 (primal): shape (...)
  - Coefficients 1..K-1: shape (R, ...) -- batched over R directions
  - Coefficient K: shape (...) -- already collapsed (summed over directions)

At each nonlinear collapsed op, the K-th output coefficient is computed as
``out_K = LINEAR_TERM(in_K_collapsed) + NONLINEAR_TERMS(in_1..K-1).sum(0)``.
"""

from collections.abc import Iterator, Sequence
from functools import partial, reduce
from math import pi, sqrt
from operator import mul
from typing import Callable, Self

from scipy.special import comb, factorial, stirling2
from torch import (
    Tensor,
    add,
    addcmul,
    addmm,
    cat,
    cos,
    erf,
    exp,
    log,
    matmul,
    maximum,
    ones,
    ops,
    sigmoid,
    sin,
    sub,
    tanh,
    where,
    zeros,
    zeros_like,
)
from torch.func import vmap
from torch.nn.functional import gelu, hardtanh
from torch.utils._pytree import register_pytree_node

from jet.utils import integer_partitions, multiplicity


class JetTuple(tuple):
    """A Taylor jet ``(primal, c_1, ..., c_K)`` carrying a ``collapsed`` flag.

    ``collapsed`` is ``False`` for standard Taylor mode and ``True`` for
    collapsed mode (where coefficients ``c_1..c_{K-1}`` carry a leading
    direction dim ``R`` and ``c_K`` is already summed over it).

    A coefficient of order ``2`` or higher may be ``None``: a *symbolic zero*,
    a coefficient known to vanish by construction (a declared zero input slot,
    the output of a constant op). It is never inferred from tensor values. The
    primal and ``c_1`` are always tensors, so ``K``, ``R`` and the device can be
    read off any jet. Every rule receives a ``None`` as is and skips the terms
    it would contribute; the interpreter materializes ``None`` as dense zeros
    only at the output boundary, so no user ever sees one.
    """

    def __new__(cls, iterable=(), *, collapsed: bool) -> Self:
        """Build a jet from ``iterable``, tagging it standard or collapsed."""
        obj = super().__new__(cls, iterable)
        obj.collapsed = collapsed
        return obj


# Register with PyTorch's pytree so that vmap, make_fx, etc. can flatten/unflatten
# JetTuple the same way they handle plain tuples; the ``collapsed`` flag rides in
# the pytree context so it survives the roundtrip.
register_pytree_node(
    JetTuple,
    flatten_fn=lambda x: (list(x), x.collapsed),
    unflatten_fn=lambda values, collapsed: JetTuple(values, collapsed=collapsed),
)


def _jet_args(args: Sequence[object]) -> Iterator[JetTuple]:
    """Yield the ``JetTuple`` args, at top level or nested inside a ``list``.

    Jets may appear at the top level or nested one level inside a ``list`` arg
    (e.g. ``aten.cat([j1, j2], dim)``). Only ``list`` args are scanned, not
    ``tuple``: multi-output ops (e.g. ``max_pool2d_with_indices``) return a
    ``tuple`` whose element 0 is a jet, and the following ``getitem`` must fall
    through to the default op.
    """
    for a in args:
        if isinstance(a, JetTuple):
            yield a
        elif isinstance(a, list):
            yield from (e for e in a if isinstance(e, JetTuple))


def _has_jet_arg(args: Sequence[object]) -> bool:
    """Return whether any arg is a ``JetTuple`` (see :func:`_jet_args`).

    The interpreter and the composition rules share this test to decide whether
    an op gets its jet rule or runs natively.
    """
    return any(True for _ in _jet_args(args))


def _primal(x: Tensor | JetTuple) -> Tensor:
    """Return the primal of a jet, or a constant itself."""
    return x[0] if isinstance(x, JetTuple) else x


def _jet_order(*args: object) -> int:
    """Infer the Taylor-expansion order ``K`` from the ``JetTuple`` positional args.

    A jet is exactly ``(primal, c_1, ..., c_K)``, so ``K = len(jet) - 1``.
    Collects ``K`` from every ``JetTuple`` argument in a single pass and
    requires exactly one distinct value.

    Args:
        args: Positional arguments of a jet op.

    Returns:
        The Taylor-expansion order ``K``.

    Raises:
        TypeError: If no positional argument is a ``JetTuple``.
        ValueError: If two or more ``JetTuple`` args have different lengths
            (inconsistent Taylor-expansion orders).
    """
    Ks = {len(arg) - 1 for arg in args if isinstance(arg, JetTuple)}
    if not Ks:
        raise TypeError("_jet_order: no JetTuple in positional arguments")
    if len(Ks) > 1:
        raise ValueError(
            f"all JetTuple arguments must share the same derivative order; "
            f"got {sorted(Ks)}"
        )
    return Ks.pop()


def _is_batched(k: int, K: int, collapsed: bool) -> bool:
    """Whether coefficient ``k`` carries the leading direction dim ``R``.

    Only collapsed mode's coefficients ``c_1..c_{K-1}`` are batched over ``R``;
    the primal (``k == 0``) and the collapsed ``K``-th slot are not, and standard
    mode has no batched coefficients at all. This single predicate is what every
    rule gates its R-specific machinery (vmap, dim-shift, R-aware broadcast,
    R-sum) on, so standard mode degenerates to the plain coefficient-wise path.
    """
    return collapsed and 0 < k < K


def _slot_shape(
    like: Tensor, k: int, K: int, collapsed: bool, R: int | None
) -> tuple[int, ...]:
    """Shape of the order-``k`` coefficient slot of a leaf shaped like ``like``.

    Args:
        like: The leaf's primal.
        k: The coefficient order.
        K: The derivative order.
        collapsed: Whether the jet is collapsed.
        R: The number of directions of a collapsed jet (``None`` otherwise).

    Returns:
        ``(R, *S)`` for a collapsed ``c_1..c_{K-1}``, ``S`` otherwise.

    Raises:
        ValueError: If the slot is batched and ``R`` is ``None``. The validator
            guarantees ``R`` for any collapsed call, so this is unreachable from
            the public API; an explicit raise keeps the contract visible under
            ``python -O``.
    """
    if not _is_batched(k, K, collapsed):
        return tuple(like.shape)
    if R is None:
        raise ValueError(
            "Constant output in collapsed mode requires R; the caller "
            "should have derived it from a jet tuple input."
        )
    return (R, *like.shape)


def _zero_coeff(like: Tensor, shape: Sequence[int]) -> Tensor:
    """A zero Taylor coefficient of ``shape`` with ``like``'s dtype and device.

    A stride-0 view of one element: the zeros a constant contributes are only
    read, so no buffer of ``shape`` is allocated. Built by a factory rather
    than ``like.new_zeros`` so that it stays unbatched under ``vmap``.
    """
    return zeros((), dtype=like.dtype, device=like.device).expand(shape)


def _coeff(t: Tensor | JetTuple, k: int, batched: bool, R: int) -> Tensor:
    """Coefficient ``k`` of an operand: a jet's own, or a constant's value / zeros.

    A constant enters the primal (``k == 0``) and contributes zeros to every
    other coefficient, of shape ``(R, *t.shape)`` in a ``batched`` slot; a
    jet's symbolic-zero (``None``) coefficient is materialized the same way.
    """
    is_jet = isinstance(t, JetTuple)
    c = t[k] if is_jet else (t if k == 0 else None)
    if c is not None:
        return c
    like = _primal(t)
    return _zero_coeff(like, (R, *like.shape) if batched else like.shape)


def _apply_linear(
    self: JetTuple,
    op: Callable[[Tensor], Tensor | Sequence[Tensor]],
    primal: Tensor | None = None,
) -> JetTuple | tuple[JetTuple, ...]:
    """Apply a linear ``op`` coefficient-wise to every entry of ``self``.

    Linear ops commute with the Taylor expansion, so the result's coefficients
    are just ``op`` applied to each input coefficient.

    Args:
        self: The primal and its Taylor coefficients, standard or collapsed.
        op: A linear function of one tensor. It is applied to the primal
            (unless ``primal`` is given) and to every coefficient; in collapsed
            mode the batched coefficients ``c_1..c_{K-1}`` are vmapped over the
            direction dim ``R``, the already-collapsed slot ``c_K`` is not. A
            symbolic zero (``None``) stays one, since ``op(0) == 0``. It may
            return a list/tuple of tensors (e.g. ``split``, ``unbind``); then
            the result is one jet per piece.
        primal: The result's primal, if the caller computes it differently from
            ``op(self[0])``, e.g. padded with a constant other than zero.

    Returns:
        The value and its Taylor coefficients, in the mode of ``self``. For a
        multi-output ``op``, a plain ``tuple`` (not a ``JetTuple``) of one such
        jet per piece, mirroring the op's output so a downstream ``getitem``
        falls through to the native op.
    """
    out0 = op(self[0]) if primal is None else primal
    K = len(self) - 1
    vop = vmap(op) if self.collapsed else None

    def apply(k: int) -> Tensor | None:
        c = self[k]
        if c is None:
            return None
        return vop(c) if _is_batched(k, K, self.collapsed) else op(c)

    coeffs = tuple(apply(k) for k in range(1, K + 1))
    if isinstance(out0, (tuple, list)):
        # A symbolic zero splits into one symbolic zero per piece.
        coeffs = tuple([None] * len(out0) if c is None else c for c in coeffs)
        return tuple(JetTuple(p, collapsed=self.collapsed) for p in zip(out0, *coeffs))
    return JetTuple((out0, *coeffs), collapsed=self.collapsed)


def _broadcast_coeffs(self: JetTuple, primal: Tensor) -> list[Tensor | None]:
    """Broadcast a jet's coefficients (orders 1..K) up to ``primal``'s shape.

    For ``jet + constant`` (and ``sub``) where the constant is larger than the
    jet: the constant contributes nothing to the coefficients, but the result
    primal broadcasts up, so each coefficient must broadcast to match. A no-op
    when a coefficient is already ``primal``-shaped (the common case).

    In collapsed mode the batched coefficients (orders ``1..K-1``) carry a
    leading direction dim ``R``, so they broadcast R-aware (insert size-1 dims
    after ``R``, then expand); plain PyTorch broadcasting would left-pad at the
    front and shift ``R`` into a primal dim when ranks differ. The collapsed
    ``K``-th coefficient and the primal carry no ``R`` and broadcast normally --
    which is also exactly the standard-mode path for every coefficient. A
    symbolic zero has no shape and stays ``None``.
    """
    K = len(self) - 1
    out = []
    for k in range(1, K + 1):
        c = self[k]
        if c is None:
            pass
        elif _is_batched(k, K, self.collapsed):  # batched (R, *S) -> (R, *primal.shape)
            target = (c.shape[0], *primal.shape)
            if c.shape != target:
                pad = primal.ndim - (c.ndim - 1)
                c = c.reshape(c.shape[0], *([1] * pad), *c.shape[1:]).broadcast_to(
                    target
                )
        elif c.shape != primal.shape:  # no R: standard, or the collapsed K-th
            c = c.broadcast_to(primal.shape)
        out.append(c)
    return out


def _pointwise(
    self: JetTuple,
    other: JetTuple,
    op: Callable[[Tensor, Tensor], Tensor],
    neg: Callable[[Tensor], Tensor],
    primal: Tensor | None = None,
) -> JetTuple:
    """Apply pointwise ``op`` to two jets of equal order and mode.

    Broadcasts both operands' coefficients up to the result primal's shape via
    :func:`_broadcast_coeffs` before ``op``, so different-rank operands align
    over their primal dims (R-aware in collapsed mode). A symbolic-zero
    (``None``) coefficient leaves the other operand's coefficient as the result,
    through ``neg`` when ``self``'s is the ``None`` one (``op(0, o)``); two
    ``None`` coefficients stay ``None``.

    Args:
        self: The first operand and its Taylor coefficients.
        other: The second operand and its Taylor coefficients.
        op: The elementwise operation, applied to the primals and to pairs of
            coefficients. It must broadcast over leading dims; the product
            rules use the Leibniz helpers instead (see :func:`_apply_bilinear`).
        neg: The result of ``op(0, o)`` for a coefficient ``o`` of ``other``.
        primal: The result's primal, if the caller has a better way to compute
            it than ``op(self[0], other[0])``, e.g. a numerically stabler one.

    Returns:
        The value and its Taylor coefficients, in the mode of ``self``.
    """
    _jet_order(self, other)  # validates K-consistency, raises on mismatch
    primal = op(self[0], other[0]) if primal is None else primal
    s_coeffs = _broadcast_coeffs(self, primal)
    o_coeffs = _broadcast_coeffs(other, primal)

    def combine(s: Tensor | None, o: Tensor | None) -> Tensor | None:
        if s is None:
            return None if o is None else neg(o)
        return s if o is None else op(s, o)

    coeffs = (combine(s, o) for s, o in zip(s_coeffs, o_coeffs))
    return JetTuple((primal, *coeffs), collapsed=self.collapsed)


def _leibniz(
    self: JetTuple,
    other: JetTuple,
    binary_op: Callable[[Tensor, Tensor], Tensor],
    summand: JetTuple | None = None,
) -> tuple[Tensor, ...]:
    """Apply the Leibniz product rule for a bilinear ``binary_op`` (orders 1..K).

    The k-th coefficient of ``binary_op(self, other)`` (treated as functions of
    ``t``) is ``sum_{j=0}^{k} C(k, j) * binary_op(self[j], other[k - j])``. This
    helper returns only **coefficients 1..K**; the caller handles the order-0
    coefficient (the primal) explicitly, for example as
    ``binary_op(self[0], other[0])`` for ``mul``/``mm``. Skipping the k=0 term
    inside the helper avoids tracing a wasted ``binary_op(self[0], other[0])``
    node into the captured FX graph.

    Mode-aware: in collapsed mode the batched coefficients (orders ``1..K-1``)
    carry a leading direction dim ``R``, so a product touching one is mapped per
    direction with ``vmap``; the collapsed ``K``-th coefficient carries no ``R``,
    so its batched terms (both operands carrying ``R``) are summed back over the
    direction dim. Standard mode has no batched coefficients, so every product is
    a plain ``binary_op`` and nothing is summed -- the ordinary Leibniz rule.

    Both operands must share the same Taylor-expansion order ``K``; ``K`` is
    inferred as ``len(self) - 1`` and the lengths are checked.

    Args:
        self: The first operand jet.
        other: The second operand jet (same length as ``self``).
        binary_op: A bilinear function from two coefficient tensors to a tensor
            (e.g. elementwise ``*``, or ``torch.matmul``).
        summand: A jet to add to the product, of the same order. Its
            coefficients start the sums, so the product's never exist on their
            own. Default: ``None``.

    Returns:
        The Taylor coefficients of orders 1..K (a tuple of length ``K``).

    Raises:
        ValueError: If ``self`` and ``other`` have different lengths.
    """
    if len(self) != len(other):
        raise ValueError(
            f"_leibniz: operands must share the same derivative order; "
            f"got lengths {len(self)} and {len(other)}"
        )
    K = len(self) - 1
    collapsed = self.collapsed
    fused = binary_op is mul  # elementwise: a term can join the sum in one op
    mm = binary_op is matmul  # so can a matrix product, with ``addmm``

    def in_dims(*orders: int) -> tuple[int | None, ...]:
        """``0`` for each coefficient order that carries ``R``, else ``None``."""
        return tuple(0 if _is_batched(i, K, collapsed) else None for i in orders)

    def apply(op: Callable[..., Tensor], dims: tuple[int | None, ...], *args):
        """Apply ``op``, vmapped over ``R`` if any argument carries it.

        ``op`` may be one (``conv``) that cannot broadcast over a leading batch
        dim, so ``R`` is mapped explicitly per direction. When no argument is
        batched (all of standard mode, plus the collapsed linear terms) it is a
        plain call.
        """
        return op(*args) if set(dims) == {None} else vmap(op, in_dims=dims)(*args)

    coeffs = ()
    for k in range(1, K + 1):
        term = None if summand is None else summand[k]
        for j in range(k + 1):
            a, b = self[j], other[k - j]
            if a is None or b is None:
                continue  # a symbolic-zero factor: the term vanishes
            c = comb(k, j, exact=True)
            # The collapsed K-th coefficient carries no R, so reduce its batched
            # (R-carrying) terms over the direction dim; standard never enters.
            reduced = k == K and _is_batched(j, K, collapsed)
            dims = in_dims(k, j, k - j)  # of the sum and the two factors
            # One matrix ``b`` serves all directions of a batched sum (``c == 1``).
            shared = mm and dims == (0, 0, None) and b.ndim == 2
            if term is not None and not reduced and (fused or shared):
                # The term joins the sum in one out-of-place op, so the product
                # never exists on its own.
                op = partial(addcmul, value=c)
                term = (
                    _addmm_rows(term, a, b) if shared else apply(op, dims, term, a, b)
                )
                continue
            term_j = apply(binary_op, in_dims(j, k - j), a, b)
            if reduced:
                term_j = term_j.sum(0)
            # Scale after the reduction, so the scaled copy is never R-sized, and
            # inside the sum, so it never exists on its own. The first term has
            # no sum to join; its binomial factor is 1 unless a term vanished.
            if term is None:
                term = term_j if c == 1 else c * term_j
            else:
                term = term.add(term_j, alpha=c)
        coeffs += (term,)  # ``None`` iff every term vanished: a symbolic zero
    return coeffs


def _addmm_rows(self: Tensor, mat1: Tensor, mat2: Tensor) -> Tensor:
    """Return ``self + mat1 @ mat2`` in one ``addmm`` over the rows of all directions.

    Args:
        self: The summand, of the product's shape.
        mat1: The first factor, whose leading dims all index rows.
        mat2: The second factor, a matrix.

    Returns:
        The sum, of the shape of ``self``.
    """
    rows = addmm(self.flatten(0, -2), mat1.flatten(0, -2), mat2)
    return rows.view_as(self)


def _apply_bilinear(
    op: Callable[[Tensor, Tensor], Tensor],
    self: Tensor | JetTuple,
    other: Tensor | JetTuple,
) -> Tensor | JetTuple:
    """Lift a bilinear tensor ``op`` to operands each of which may be jet or constant.

    For a product-like bilinear ``op`` (elementwise ``mul``, ``mm``, a bias-free
    convolution), the Taylor rule depends on which operands carry coefficients:

    - both jets: the primal ``op(self[0], other[0])`` plus the Leibniz product
      rule (:func:`_leibniz`) for orders 1..K;
    - one jet: ``op`` is linear in that operand, so it maps coefficient-wise
      (:func:`_apply_linear`);
    - neither: a plain ``op`` on two constants -- the all-constant sub-expression
      that arises *inside* ``addmm`` / ``convolution`` / ``native_batch_norm``.
      The binary jet ops assume at least one jet operand, so this fallback keeps
      the composed rule total.

    Mode-agnostic: both :func:`_leibniz` (both-jet) and :func:`_apply_linear`
    (one-sided) follow the jet's ``collapsed`` flag. Only valid for **bilinear**
    (product-like) ops; ``add`` / ``sub`` follow the additive rule
    (coefficient-wise sum), not Leibniz.

    Args:
        op: A bilinear function of two coefficient tensors.
        self: The first operand; a jet or a constant ``Tensor``.
        other: The second operand; a jet or a constant ``Tensor``.

    Returns:
        The jet of ``op(self, other)``, or a plain constant when both operands
        are constants.
    """
    self_is_jet = isinstance(self, JetTuple)
    other_is_jet = isinstance(other, JetTuple)
    if not (self_is_jet or other_is_jet):
        return op(self, other)
    if self_is_jet and other_is_jet:
        primal = op(self[0], other[0])
        return JetTuple((primal, *_leibniz(self, other, op)), collapsed=self.collapsed)
    if self_is_jet:
        return _apply_linear(self, lambda c: op(c, other))
    return _apply_linear(other, lambda c: op(self, c))


def _partition_term(
    vs: tuple[Tensor, ...],
    sigma: tuple[int, ...],
    dn: dict[int, Tensor],
    sum_directions: bool = False,
    result: Tensor | None = None,
) -> Tensor | None:
    r"""Compute one term of the Faà di Bruno sum for a given partition.

    In Faà di Bruno's formula, the order-``k`` Taylor coefficient of the
    composition ``f(g(x))`` is a sum over the integer partitions of ``k``. A
    partition ``sigma`` is a tuple of part sizes summing to ``k``. Its number of
    blocks ``len(sigma)`` selects the outer derivative ``dn[len(sigma)]``, while
    each part of size ``i`` contributes a factor of the inner coefficient
    ``vs[i - 1]`` (the order-``i`` coefficient). Repeated parts of the same size
    are raised to the corresponding power, and the product is weighted by the
    combinatorial multiplicity ``nu`` of the partition (the number of set
    partitions of ``{1, ..., k}`` whose block sizes are ``sigma``).

    Args:
        vs: The incoming (inner) Taylor coefficients, indexed by order minus one,
            i.e. ``vs[i - 1]`` is the order-``i`` coefficient.
        sigma: An integer partition of the output order, given as a tuple of part
            sizes (e.g. ``(2, 1, 1)`` for order 4 split into three blocks).
        dn: A dictionary mapping a degree to the outer function's derivative of
            that degree.
        sum_directions: Whether the inner coefficients carry a leading direction
            dim ``R`` (collapsed mode's ``c_1..c_{K-1}``) that is summed out of
            their product before the multiply by the ``R``-free outer derivative.
            Default: ``False``.
        result: The sum of the previous partitions' terms, which this term joins
            in one out-of-place ``addcmul``: the product scaled by the outer
            derivative then never exists on its own. Default: ``None``, for
            the first term.

    Returns:
        ``result`` plus the partition's contribution to the Faà di Bruno sum, or
        ``result`` as is (``None`` for the first term) when the required outer
        derivative ``dn[len(sigma)]`` or one of the inner coefficients the
        partition uses is ``None`` (a structurally vanishing term).
    """
    if dn[len(sigma)] is None or any(vs[i - 1] is None for i in sigma):
        return result
    vs_count = {i: sigma.count(i) for i in sigma}
    # Fold the product from a generator so no powered factor outlives its use.
    term = reduce(
        mul, (vs[i - 1] ** c if c > 1 else vs[i - 1] for i, c in vs_count.items())
    )
    if sum_directions:
        # Sum the direction dim R out of the inner product *before* multiplying
        # by the outer derivative, which carries no R: the multiply then runs on
        # (and autograd saves for its backward) the summed ``S``-shaped product
        # rather than the batched ``(R, *S)`` one.
        term = term.sum(0)
    nu, d = multiplicity(sigma), dn[len(sigma)]
    # A constant factor (``pow``'s top derivative, ``gelu``'s inner polynomial)
    # is a Python scalar, which ``addcmul`` does not take.
    if result is not None and isinstance(term, Tensor) and isinstance(d, Tensor):
        return addcmul(result, term, d, value=nu)
    term = term * d if nu == 1.0 else nu * (term * d)
    return term if result is None else result + term


def _faa_di_bruno(
    vs: tuple[Tensor, ...], dn: dict[int, Tensor], collapsed: bool = False
) -> list[Tensor]:
    """Apply Faà di Bruno's formula for elementwise functions.

    Args:
        vs: The incoming Taylor coefficients (length ``K``).
        dn: A dictionary mapping the degree to the function's derivative.
        collapsed: If ``True``, treat ``vs[-1]`` as a collapsed (already
            summed) coefficient and ``vs[0:-1]`` as batched with a leading
            direction dimension *R*.  The last output coefficient is then
            computed by separating the linear contribution (which multiplies
            the collapsed input) from the nonlinear contributions (which are
            summed over *R*).

    Returns:
        The outgoing Taylor coefficients. ``None`` where every Faà di Bruno term
        vanished structurally (all required outer derivatives or inner
        coefficients are ``None``, e.g. a constant outer function like
        ``x ** 0``): a symbolic zero.
    """
    K = len(vs)
    vs_out = []
    for order in range(1, K + 1):
        # The single-block partition ``(order,)`` is the one term without a
        # product temporary, so it joins last and the running sum peaks with
        # one tensor less. In the collapsed K-th coefficient it is the linear
        # term in the collapsed ``vs[-1]``, which carries no R; every other
        # partition's parts are < K, so its batched factors are summed over R
        # inside ``_partition_term``.
        linear, *nonlinear = integer_partitions(order)
        result = None
        for sigma in (*nonlinear, linear):
            reduced = collapsed and order == K and sigma != linear
            result = _partition_term(vs, sigma, dn, reduced, result)
        vs_out.append(result)
    return vs_out


# --- Derivative helpers ---


def _sin_derivatives(x0: Tensor, K: int) -> dict[int, Tensor]:
    """Compute ``sin(x0)`` and its derivatives up to order *K* (order 0 is the value)."""
    sin_x0 = sin(x0)
    d = {0: sin_x0}
    for k in range(1, K + 1):
        if k == 1:
            d[k] = cos(x0)
        elif k in {2, 3}:
            d[k] = -1 * d[k - 2]
        else:
            d[k] = d[k - 4]
    return d


def _cos_derivatives(x0: Tensor, K: int) -> dict[int, Tensor]:
    """Compute ``cos(x0)`` and its derivatives up to order *K* (order 0 is the value)."""
    cos_x0 = cos(x0)
    d = {0: cos_x0}
    for k in range(1, K + 1):
        if k == 1:
            d[k] = -1 * sin(x0)
        elif k in {2, 3}:
            d[k] = -1 * d[k - 2]
        else:
            d[k] = d[k - 4]
    return d


def _tanh_derivatives(x0: Tensor, K: int) -> dict[int, Tensor]:
    """Compute ``tanh(x0)`` and its derivatives up to order *K* (order 0 is the value)."""
    # Use the explicit form of the derivative polynomials for tanh from "Derivative
    # polynomials for tanh, tan, sech and sec in explicit form" by Boyadzhiev (2006)
    # (https://www.fq.math.ca/Papers1/45-4/quartboyadzhiev04_2007.pdf);
    # see also this answer: https://math.stackexchange.com/a/4226178
    tanh_x0 = tanh(x0)
    d = {0: tanh_x0}
    if K >= 1:
        tanh_inc = tanh_x0 + 1
        tanh_dec = tanh_x0 - 1
        tanh_dec_powers = {1: tanh_dec}
        for k in range(2, K + 1):
            tanh_dec_powers[k] = tanh_dec**k
        # Equations (3.3) and (3.4) from the above paper
        for m in range(1, K + 1):
            term = None
            # Use that the Stirling number S(m>0, 0) = 0 to start the summation at 1
            for k in range(1, m + 1):
                scale = factorial(k, exact=True) / 2**k * stirling2(m, k, exact=True)
                term_k = (
                    (scale * tanh_dec_powers[k]) if scale != 1.0 else tanh_dec_powers[k]
                )
                term = term_k if term is None else term + term_k
            d[m] = (-2) ** m * tanh_inc * term
    return d


def _sigmoid_derivatives(x0: Tensor, K: int) -> dict[int, Tensor]:
    """Compute ``sigmoid(x0)`` and its derivatives up to order *K* (order 0 is the value)."""
    # Use the Stirling form of the sigmoid derivatives, see Equation 20
    # of "On the Derivatives of the Sigmoid" by Minai and Williams (1993)
    # (https://eecs.ceas.uc.edu/~minaiaa/papers/minai_sigmoids_NN93.pdf)
    sigmoid_x0 = sigmoid(x0)
    d = {0: sigmoid_x0}
    if K >= 1:
        sigmoid_powers = {1: sigmoid_x0}
        for n in range(2, K + 2):
            sigmoid_powers[n] = sigmoid_x0**n
        for n in range(1, K + 1):
            term = None
            for k in range(1, n + 2):
                scale = (
                    (-1) ** (k - 1)
                    * factorial(k - 1, exact=True)
                    * stirling2(n + 1, k, exact=True)
                )
                term_k = (
                    scale * sigmoid_powers[k] if scale != 1.0 else sigmoid_powers[k]
                )
                term = term_k if term is None else term + term_k
            d[n] = term
    return d


def _threshold_derivatives(
    x0: Tensor, threshold: float, value: float, K: int
) -> dict[int, Tensor | None]:
    """Compute ``threshold(x0, threshold, value)`` and its derivatives up to order *K*.

    ``threshold`` keeps ``x0`` where ``x0 > threshold`` and replaces it by
    ``value`` elsewhere, so it is piecewise linear: its first derivative is the
    indicator ``x0 > threshold`` (strict, so the kink gets subgradient ``0``,
    matching PyTorch's autograd) and every higher derivative vanishes.
    Returning ``None`` for orders ``>= 2`` lets Faà di Bruno skip those
    structurally-zero terms; the only surviving order-``k`` term is the linear
    one, ``(x0 > threshold) * c_k``. ``relu`` is the special case ``(0, 0)``.
    """
    d: dict[int, Tensor | None] = {0: ops.aten.threshold.default(x0, threshold, value)}
    if K >= 1:
        d[1] = (x0 > threshold).to(x0.dtype)
    for k in range(2, K + 1):
        d[k] = None
    return d


def _relu_derivatives(x0: Tensor, K: int) -> dict[int, Tensor | None]:
    """Compute ``relu(x0) = threshold(x0, 0, 0)`` and its derivatives up to order *K*."""
    return _threshold_derivatives(x0, 0.0, 0.0, K)


def _hardtanh_derivatives(
    x0: Tensor, min_val: float, max_val: float, K: int
) -> dict[int, Tensor | None]:
    """Compute ``hardtanh(x0, min_val, max_val)`` and its derivatives up to order *K*.

    Hardtanh clamps to ``[min_val, max_val]`` and is piecewise linear, so its
    first derivative is the indicator ``min_val < x0 < max_val`` (strict, as in
    PyTorch's autograd, so both kinks get subgradient ``0``) and every higher
    derivative vanishes (``None``, see :func:`_threshold_derivatives`). ``relu6`` is
    the special case ``(0, 6)``.
    """
    d: dict[int, Tensor | None] = {0: hardtanh(x0, min_val, max_val)}
    if K >= 1:
        d[1] = ((x0 > min_val) & (x0 < max_val)).to(x0.dtype)
    for k in range(2, K + 1):
        d[k] = None
    return d


def _hardsigmoid_derivatives(x0: Tensor, K: int) -> dict[int, Tensor | None]:
    """Compute ``hardsigmoid(x0)`` and its derivatives up to order *K*.

    Hardsigmoid is ``relu6(x0 + 3) / 6``, so its table is the ``relu6`` table
    (see :func:`_hardtanh_derivatives`) scaled by ``1/6``.
    """
    r = _hardtanh_derivatives(x0 + 3, 0.0, 6.0, K)
    return {k: None if r[k] is None else r[k] / 6 for k in range(K + 1)}


def _hardswish_derivatives(x0: Tensor, K: int) -> dict[int, Tensor | None]:
    """Compute ``hardswish(x0) = x0 * hardsigmoid(x0)`` and its derivatives up to order *K*.

    By the Leibniz rule, ``hardswish^(k) = x0 * hardsigmoid^(k) + k *
    hardsigmoid^(k-1)``, so orders 1 and 2 come from
    :func:`_hardsigmoid_derivatives` and every higher order vanishes (``None``,
    see :func:`_threshold_derivatives`).
    """
    h = _hardsigmoid_derivatives(x0, K)
    d: dict[int, Tensor | None] = {0: x0 * h[0]}
    if K >= 1:
        d[1] = h[0] + x0 * h[1]
    if K >= 2:
        d[2] = 2 * h[1]
    for k in range(3, K + 1):
        d[k] = None
    return d


def _silu_derivatives(x0: Tensor, K: int) -> dict[int, Tensor]:
    """Compute ``silu(x0) = x0 * sigmoid(x0)`` and its derivatives up to order *K*.

    By the Leibniz rule, ``silu^(k) = x0 * sigmoid^(k) + k * sigmoid^(k-1)``,
    so all orders come from :func:`_sigmoid_derivatives`.
    """
    s = _sigmoid_derivatives(x0, K)
    d = {0: x0 * s[0]}
    for k in range(1, K + 1):
        d[k] = x0 * s[k] + (s[0] if k == 1 else k * s[k - 1])
    return d


def _gelu_exact_derivatives(x0: Tensor, K: int) -> dict[int, Tensor]:
    """Compute the exact ``gelu(x0) = x0 * Phi(x0)`` and its derivatives up to order *K*.

    With ``Phi`` the standard normal CDF and ``phi`` its density,
    ``gelu' = Phi + x phi`` and, since ``Phi^(n) = (-1)^(n-1) He_{n-1} phi``
    with the probabilists' Hermite polynomials ``He_0 = 1``, ``He_1 = x``,
    ``He_n = x He_{n-1} - (n-1) He_{n-2}``, the Leibniz rule on ``x Phi``
    gives ``gelu^(n) = (-1)^(n-1) phi (He_n - He_{n-2})`` for ``n >= 2``
    (e.g. ``gelu'' = phi (2 - x^2)``). The value and ``gelu'`` come from
    PyTorch's kernels: ``gelu_backward`` scales its first argument, here
    ones, by ``gelu'``.
    """
    d = {0: gelu(x0)}
    if K >= 1:
        # An expanded scalar takes no memory; a 0-dim one fails under ``vmap``
        # (https://github.com/pytorch/pytorch/issues/209428).
        one = ones((), dtype=x0.dtype, device=x0.device).expand(x0.shape)
        d[1] = ops.aten.gelu_backward.default(one, x0)
    if K >= 2:
        pdf = exp(-0.5 * x0**2) / sqrt(2 * pi)
        he_prev, he = 1.0, x0  # He_{n-2}, He_{n-1}
        for n in range(2, K + 1):
            he_next = x0 * he - (n - 1) * he_prev
            d[n] = (-1) ** (n - 1) * (he_next - he_prev) * pdf
            he_prev, he = he, he_next
    return d


def _gelu_tanh_derivatives(x0: Tensor, K: int) -> dict[int, Tensor]:
    """Compute the tanh-approximated ``gelu`` and its derivatives up to order *K*.

    ``gelu(x) = 0.5 x (1 + t(x))`` with ``t = tanh(u)`` and
    ``u = sqrt(2 / pi) (x + 0.044715 x^3)``. No closed form exists, so the
    derivatives of ``t`` come from Faà di Bruno's formula over ``tanh``'s
    table at ``u`` and the three nonzero derivatives of ``u`` (a jet
    coefficient is a derivative, so the formula applies as is). The Leibniz
    rule then gives ``gelu^(n) = 0.5 (x t^(n) + n t^(n-1)) + [n == 1] 0.5``.
    """
    a, c = 0.044715, sqrt(2 / pi)
    u = c * (x0 + a * x0**3)
    dt = _tanh_derivatives(u, K)
    d = {0: 0.5 * x0 * (1 + dt[0])}
    if K >= 1:
        du = (c * (1 + 3 * a * x0**2), 6 * c * a * x0, 6 * c * a)
        vs = tuple(du[k] if k < 3 else zeros_like(x0) for k in range(K))
        t = [dt[0], *_faa_di_bruno(vs, dt)]  # t and its derivatives in x
        d[1] = 0.5 * (1 + t[0] + x0 * t[1])
        for n in range(2, K + 1):
            d[n] = 0.5 * (x0 * t[n] + n * t[n - 1])
    return d


def _gelu_derivatives(
    x0: Tensor, K: int, approximate: str = "none"
) -> dict[int, Tensor]:
    """Dispatch to the exact or tanh ``gelu`` derivative table.

    Raises:
        NotImplementedError: If ``approximate`` is neither ``"none"`` nor ``"tanh"``.
    """
    if approximate == "none":
        return _gelu_exact_derivatives(x0, K)
    if approximate == "tanh":
        return _gelu_tanh_derivatives(x0, K)
    raise NotImplementedError(f"gelu: unsupported approximate={approximate!r}")


def _exp_derivatives(x0: Tensor, K: int) -> dict[int, Tensor]:
    """Compute ``exp(x0)`` and its derivatives up to order *K* (order 0 is the value).

    Every derivative of ``exp`` is ``exp`` itself, so all orders share the
    single ``exp(x0)`` tensor.
    """
    return dict.fromkeys(range(K + 1), exp(x0))


def _erf_derivatives(x0: Tensor, K: int) -> dict[int, Tensor]:
    """Compute ``erf(x0)`` and its derivatives up to order *K* (order 0 is the value).

    ``erf'(x) = 2 / sqrt(pi) * exp(-x**2)`` and ``erf^(n)(x) = 2 / sqrt(pi) *
    (-1)**(n-1) * H_{n-1}(x) * exp(-x**2)`` with the physicists' Hermite
    polynomials ``H_0 = 1``, ``H_1 = 2x``, ``H_{n+1} = 2x H_n - 2n H_{n-1}``.
    """
    d = {0: erf(x0)}
    gauss = 2 / pi**0.5 * exp(-(x0**2))
    h_prev, h = 0.0, 1.0  # H_{n-2}, H_{n-1}
    for n in range(1, K + 1):
        d[n] = (-1) ** (n - 1) * h * gauss
        h_prev, h = h, 2 * x0 * h - 2 * (n - 1) * h_prev
    return d


def _pow_derivatives(
    x0: Tensor, exponent: float | int, K: int
) -> dict[int, Tensor | None]:
    """Compute ``x0 ** exponent`` and its derivatives up to order *K* (order 0 is the value)."""
    d = {0: x0**exponent}
    for k in range(1, K + 1):
        if exponent - k < 0 and int(exponent) == exponent and exponent >= 0:
            d[k] = None
        elif exponent == k:
            d[k] = factorial(int(exponent), exact=True)
        else:
            scale = 1
            for i in range(1, k + 1):
                scale *= exponent + 1 - i
            d[k] = scale * x0 if exponent - k == 1 else scale * x0 ** (exponent - k)
    return d


def _rsqrt_derivatives(x0: Tensor, K: int) -> dict[int, Tensor]:
    """Compute ``rsqrt(x0) = x0 ** -0.5`` and its derivatives up to order *K* (order 0 is the value)."""
    return _pow_derivatives(x0, -0.5, K)


def _sqrt_derivatives(x0: Tensor, K: int) -> dict[int, Tensor]:
    """Compute ``sqrt(x0) = x0 ** 0.5`` and its derivatives up to order *K* (order 0 is the value)."""
    return _pow_derivatives(x0, 0.5, K)


def _log_derivatives(x0: Tensor, K: int) -> dict[int, Tensor]:
    """Compute ``log(x0)`` and its derivatives up to order *K* (order 0 is the value)."""
    log_x0 = log(x0)
    dpow = _pow_derivatives(x0, -1, K - 1)
    return {k: log_x0 if k == 0 else dpow[k - 1] for k in range(K + 1)}


# --- Elementwise unary ---


def _elementwise(
    self: Tensor | JetTuple, deriv_fn: Callable[[Tensor, int], dict[int, Tensor]]
) -> Tensor | JetTuple:
    """Generic elementwise jet rule (standard *or* collapsed).

    Computes the value and Taylor coefficients of an elementwise unary op from
    its derivatives ``deriv_fn`` (``dn[0]`` is the primal) via Faà di Bruno,
    reading the standard/collapsed mode from ``self.collapsed``. A constant
    (non-jet) ``self`` is passed straight through as the plain op value
    ``deriv_fn(self, 0)[0]`` -- the unary analog of the all-constant fallback in
    :func:`_apply_bilinear`, so a composition (e.g. ``div``) may call a unary
    rule on a constant operand.
    """
    if not isinstance(self, JetTuple):
        return deriv_fn(self, 0)[0]
    K = _jet_order(self)
    dn = deriv_fn(self[0], K)
    vs_out = _faa_di_bruno(self[1:], dn, collapsed=self.collapsed)
    return JetTuple((dn[0], *vs_out), collapsed=self.collapsed)


def _sum_exp(self: JetTuple, shift: Tensor, dim: int) -> JetTuple:
    """Taylor-mode arithmetic for ``sum(exp(self - shift), dim, keepdim=True)``.

    Streams the exp jet through the sum: every Faà di Bruno term of ``exp`` is
    summed over ``dim`` as soon as it is formed, so only the sums are kept.

    Args:
        self: The primal and its Taylor coefficients.
        shift: A constant to subtract before the exponential; it broadcasts
            against the primal.
        dim: The dimension to sum over.

    Returns:
        The sums and their Taylor coefficients, in the mode of ``self``.
    """
    K, collapsed = len(self) - 1, self.collapsed
    exp = (self[0] - shift).exp()
    dn = dict.fromkeys(range(K + 1), exp)  # every derivative of exp is exp
    sums = [exp.sum(dim, keepdim=True)]
    for k in range(1, K + 1):
        total = None
        for sigma in integer_partitions(k):
            # In collapsed mode, a term over parts ``< K`` carries the direction
            # dim ``R``; the collapsed ``K``-th coefficient sums it out.
            batched = collapsed and sigma != (K,)
            sum_directions = batched and k == K
            term = _partition_term(self[1:], sigma, dn, sum_directions)
            if term is not None:
                term_dim = dim + int(batched and not sum_directions)  # R leads
                term = term.sum(term_dim, keepdim=True)
                total = term if total is None else total + term
        sums.append(total)
    return JetTuple(tuple(sums), collapsed=collapsed)


# --- Power ---


def jet_pow(self: JetTuple, exponent: float | int) -> JetTuple:
    """Taylor-mode arithmetic for ``aten.pow(self, exponent)``.

    Args:
        self: The primal and its Taylor coefficients.
        exponent: The scalar exponent.

    Returns:
        The value and its Taylor coefficients.
    """
    assert isinstance(exponent, (float, int))
    return _elementwise(self, lambda x, k: _pow_derivatives(x, exponent, k))


# --- Hardtanh ---


def jet_hardtanh(
    self: Tensor | JetTuple, min_val: float = -1.0, max_val: float = 1.0
) -> Tensor | JetTuple:
    """Taylor-mode arithmetic for ``aten.hardtanh(self, min_val, max_val)``.

    Args:
        self: The primal and its Taylor coefficients.
        min_val: Lower clamp bound.
        max_val: Upper clamp bound.

    Returns:
        The value and its Taylor coefficients.
    """
    return _elementwise(
        self, lambda x, k: _hardtanh_derivatives(x, min_val, max_val, k)
    )


# --- Threshold ---


def jet_threshold(
    self: Tensor | JetTuple, threshold: float, value: float
) -> Tensor | JetTuple:
    """Taylor-mode arithmetic for ``aten.threshold(self, threshold, value)``.

    Args:
        self: The primal and its Taylor coefficients.
        threshold: Entries at or below it are replaced.
        value: The replacement.

    Returns:
        The value and its Taylor coefficients.
    """
    return _elementwise(
        self, lambda x, k: _threshold_derivatives(x, threshold, value, k)
    )


# --- Arithmetic ---


def _addsub(
    self: Tensor | JetTuple | float | int,
    other: Tensor | JetTuple | float | int,
    op: Callable[[Tensor, Tensor], Tensor],
    neg: Callable[[Tensor], Tensor],
) -> Tensor | JetTuple | float | int:
    """Shared body for the additive rules ``add`` and ``sub``.

    Additive ops are linear, so a one-sided jet maps coefficient-wise (the
    constant operand contributes only to the primal). ``op`` computes ``self ±
    alpha * other``, and ``neg`` is ``op(0, ·)``: the coefficient of the result
    when the jet is the *second* operand (``± alpha`` times its own; the
    identity for a plain ``add``). Mode-agnostic: the broadcast helper and
    constructor follow the jet operand's ``collapsed`` flag.
    """
    self_is = isinstance(self, JetTuple)
    other_is = isinstance(other, JetTuple)
    if self_is and other_is:
        return _pointwise(self, other, op, neg)
    if self_is:
        primal = op(self[0], other)
        return JetTuple(
            (primal, *_broadcast_coeffs(self, primal)), collapsed=self.collapsed
        )
    if other_is:
        primal = op(self, other[0])
        coeffs = _broadcast_coeffs(other, primal)
        coeffs = (None if c is None else neg(c) for c in coeffs)
        return JetTuple((primal, *coeffs), collapsed=other.collapsed)
    return op(self, other)


def jet_add(
    self: Tensor | JetTuple | float | int,
    other: Tensor | JetTuple | float | int,
    alpha: float | int = 1,
) -> Tensor | JetTuple | float | int:
    """Taylor-mode arithmetic for ``aten.add(self, other)`` (standard or collapsed).

    Args:
        self: The first operand and its Taylor coefficients, or a constant.
        other: The second operand and its Taylor coefficients, or a constant.
        alpha: Multiplier of ``other``.

    Returns:
        The value and its Taylor coefficients, or a plain constant when both
        operands are constants.
    """
    scale = (lambda c: c) if alpha == 1 else (lambda c: alpha * c)
    return _addsub(self, other, partial(add, alpha=alpha), scale)


def jet_sub(
    self: Tensor | JetTuple | float | int,
    other: Tensor | JetTuple | float | int,
    alpha: float | int = 1,
) -> Tensor | JetTuple | float | int:
    """Taylor-mode arithmetic for ``aten.sub(self, other)`` (standard or collapsed).

    Args:
        self: The first operand and its Taylor coefficients, or a constant.
        other: The second operand and its Taylor coefficients, or a constant.
        alpha: Multiplier of ``other``.

    Returns:
        The value and its Taylor coefficients, or a plain constant when both
        operands are constants.
    """
    return _addsub(self, other, partial(sub, alpha=alpha), lambda c: -alpha * c)


def jet_rsub(
    self: Tensor | JetTuple,
    other: Tensor | JetTuple | float | int,
    alpha: float | int = 1,
) -> Tensor | JetTuple:
    """Taylor-mode arithmetic for ``aten.rsub.Scalar(self, other, alpha)``.

    ``rsub`` computes ``other - alpha * self``.

    Args:
        self: The subtracted operand and its Taylor coefficients, or a constant.
        other: The scalar (or tensor) it is subtracted from.
        alpha: Multiplier of ``self``.

    Returns:
        The value and its Taylor coefficients.
    """
    return jet_sub(other, self, alpha)


def jet_mul(self: Tensor | JetTuple, other: Tensor | JetTuple) -> JetTuple:
    """Taylor-mode arithmetic for ``aten.mul(self, other)``.

    Mode-agnostic -- :func:`_apply_bilinear` follows the operands' ``collapsed``
    flag.

    Args:
        self: The first operand and its Taylor coefficients.
        other: The second operand and its Taylor coefficients.

    Returns:
        The value and its Taylor coefficients.
    """
    return _apply_bilinear(mul, self, other)


def jet_maximum(self: Tensor | JetTuple, other: Tensor | JetTuple) -> JetTuple:
    """Taylor-mode arithmetic for ``aten.maximum(self, other)``.

    Piecewise linear: every coefficient comes from the operand with the larger
    primal. Where the primals are equal, it is the average of the two operands'
    coefficients, like the tangent of ``torch.func.jvp``. A constant operand's
    coefficients are zero.

    Args:
        self: The first operand; a jet or a constant ``Tensor``.
        other: The second operand; a jet or a constant ``Tensor``.

    Returns:
        The value and its Taylor coefficients.
    """
    a, b = _primal(self), _primal(other)
    tie, larger = a == b, a > b

    def pick(s: Tensor, o: Tensor) -> Tensor:
        """One coefficient from those of the operands. No product: no ``0 * inf``."""
        return where(tie, (s + o) / 2, where(larger, s, o))

    return _pair_linear(pick, primal=maximum)(self, other)


def jet_addcmul(self: JetTuple, tensor1: JetTuple, tensor2: JetTuple) -> JetTuple:
    """Taylor-mode arithmetic for ``self + tensor1 * tensor2`` on three jets.

    The summand starts each Leibniz sum (:func:`_leibniz`), so the jet of the
    product never exists on its own.

    Args:
        self: The summand and its Taylor coefficients.
        tensor1: The first factor and its Taylor coefficients.
        tensor2: The second factor and its Taylor coefficients.

    Returns:
        The value and its Taylor coefficients.
    """
    primal = addcmul(self[0], tensor1[0], tensor2[0])
    coeffs = _leibniz(tensor1, tensor2, mul, summand=self)
    return JetTuple((primal, *coeffs), collapsed=self.collapsed)


def jet_div(
    self: Tensor | JetTuple | float | int, other: Tensor | JetTuple | float | int
) -> Tensor | JetTuple:
    """Taylor-mode arithmetic for ``aten.div.Tensor(self, other)``.

    Mode-agnostic. A constant divisor is linear in the numerator (coefficient-wise
    ``c / other``). A jet divisor ``b`` uses the division recurrence: ``q = a / b``
    solves ``b * q = a``, whose Leibniz expansion gives
    ``q_k = (a_k - sum_{j=1}^{k} C(k, j) b_j q_{k-j}) / b_0``.

    Args:
        self: The numerator and its Taylor coefficients, or a constant.
        other: The divisor and its Taylor coefficients, or a constant.

    Returns:
        The value and its Taylor coefficients, or a plain constant when both
        operands are constants.
    """
    if not isinstance(other, JetTuple):
        if not isinstance(self, JetTuple):
            return self / other
        return _apply_linear(self, lambda c: c / other)
    self_is_jet = isinstance(self, JetTuple)
    if self_is_jet:
        _jet_order(self, other)  # validates K-consistency, raises on mismatch
    K, collapsed = len(other) - 1, other.collapsed
    primal = _primal(self) / other[0]
    a = _broadcast_coeffs(self, primal) if self_is_jet else [None] * K
    b = _broadcast_coeffs(other, primal)
    q = [primal]
    for k in range(1, K + 1):
        acc = a[k - 1]
        for j in range(1, k + 1):
            if (b_j := b[j - 1]) is None or (q_kj := q[k - j]) is None:
                continue  # a symbolic-zero factor: the term vanishes
            c = comb(k, j, exact=True)
            if k == K and _is_batched(j, K, collapsed):
                # Sum the product over R first: the binomial factor scales the
                # reduced sum only. (An ``einsum`` contraction instead copies
                # both operands into a batched-matmul layout on CUDA.)
                term = (b_j * q_kj).sum(0)
                acc = -c * term if acc is None else acc.sub(term, alpha=c)
            elif acc is None:
                acc = -c * (b_j * q_kj)
            else:  # the product joins the sum in one op, never on its own
                acc = acc.addcmul(b_j, q_kj, value=-c)
        q.append(None if acc is None else acc / other[0])
    return JetTuple(q, collapsed=collapsed)


# --- Linear decomposition ---


def jet_mm(self: Tensor | JetTuple, mat2: Tensor | JetTuple) -> JetTuple:
    """Taylor-mode arithmetic for ``aten.{mm,bmm,mv,dot}`` (``self @ mat2``).

    Mode-agnostic. Uses ``matmul`` rather than ``mm`` as the bilinear op: it
    agrees with ``mm`` on the 2-D coefficients standard mode passes (and with
    ``bmm`` on 3-D ones, since ``matmul`` broadcasts over batch dims, and with
    ``mv`` / ``dot`` on 1-D ones), and is the form collapsed mode needs
    (:func:`_leibniz` vmaps it over the direction dim ``R``).

    Args:
        self: The first matrix or vector and its Taylor coefficients.
        mat2: The second matrix or vector and its Taylor coefficients.

    Returns:
        The value and its Taylor coefficients.
    """
    return _apply_bilinear(matmul, self, mat2)


def _gather_at_indices(c: Tensor, indices: Tensor) -> Tensor:
    """Select pooling coefficients at the primal's arg-max ``indices``.

    ``indices`` (shape ``(*lead, oH, oW)``, as returned by
    ``max_pool2d_with_indices``) index into the flattened spatial plane ``H*W``
    of ``c`` (shape ``(*lead, H, W)``), per leading dim. The leading dims
    ``lead`` are ``(N, C)`` for a batched ``(N, C, H, W)`` input and ``(C,)``
    for an unbatched ``(C, H, W)`` one. Max pooling is piecewise linear, so
    every Taylor coefficient is selected at the same positions the primal's
    max chose.
    """
    *lead, H, W = c.shape
    *_, oH, oW = indices.shape
    flat = c.reshape(*lead, H * W)
    selected = flat.gather(flat.dim() - 1, indices.reshape(*lead, oH * oW))
    return selected.reshape(*lead, oH, oW)


def jet_max_pool2d_with_indices(
    input: JetTuple, *pool_args: object
) -> tuple[JetTuple, Tensor]:
    """Taylor-mode arithmetic for ``aten.max_pool2d_with_indices(input, ...)``.

    Returns ``(values_jet, indices)`` mirroring the ATen op's two outputs; a
    downstream ``getitem`` selects the values jet. Max pooling is piecewise
    linear: the primal picks the arg-max ``indices``, and every coefficient is
    gathered at those same positions. Mode-agnostic -- :func:`_apply_linear`
    follows ``input.collapsed``.

    Args:
        input: The input and its Taylor coefficients.
        *pool_args: The remaining ``max_pool2d_with_indices`` structural
            arguments (``kernel_size``, ``stride``, ``padding``, ``dilation``,
            ``ceil_mode``), forwarded unchanged.

    Returns:
        A ``(values_jet, indices)`` tuple.
    """
    values0, indices = ops.aten.max_pool2d_with_indices.default(input[0], *pool_args)

    def gather(c: Tensor) -> Tensor:
        return _gather_at_indices(c, indices)

    return _apply_linear(input, gather, primal=values0), indices


def jet_max_pool2d(input: JetTuple, *pool_args: object) -> JetTuple:
    """Taylor-mode arithmetic for ``aten.max_pool2d`` (values only).

    The fused, indices-free pooling op some backends emit (e.g. MPS). Delegates
    to :func:`jet_max_pool2d_with_indices` and drops the indices output.
    """
    jet, _ = jet_max_pool2d_with_indices(input, *pool_args)
    return jet


def jet_max_pool2d_backward(
    grad_output: Tensor | JetTuple,
    input: Tensor | JetTuple,
    kernel_size: list[int],
    stride: list[int] = (),
    padding: list[int] | int = 0,
    dilation: list[int] | int = 1,
    ceil_mode: bool = False,
) -> Tensor | JetTuple:
    """Taylor-mode arithmetic for ``aten.max_pool2d_backward(grad_output, input, ...)``.

    The fused, indices-free backward some backends emit (e.g. MPS). Max pooling
    is piecewise linear: its backward scatters ``grad_output`` to the arg-max
    positions of ``input``, which depend on ``input``'s primal only (the forward
    rule gathers at the same positions), so the rule is linear in
    ``grad_output`` and ignores ``input``'s coefficients. It recomputes the
    ``indices`` from the primal and scatters through
    ``max_pool2d_with_indices_backward``, which, unlike the fused op, has a
    vmap rule for collapsed mode.

    Args:
        grad_output: The incoming gradient and its Taylor coefficients.
        input: The pooled input (its primal picks the arg-max positions).
        kernel_size: The pooling window.
        stride: Its stride; empty for ``kernel_size``.
        padding: Implicit negative-infinity padding on both sides.
        dilation: Spacing between window elements.
        ceil_mode: Whether to round the output size up instead of down.

    Returns:
        The gradient w.r.t. ``input`` and its Taylor coefficients.
    """
    x0 = _primal(input)
    pool_args = (kernel_size, list(stride), padding, dilation, ceil_mode)
    _, indices = ops.aten.max_pool2d_with_indices.default(x0, *pool_args)
    return _deflinear(ops.aten.max_pool2d_with_indices_backward.default)(
        grad_output, x0, *pool_args, indices
    )


# --- Concatenation ---


def jet_cat(tensors: list[Tensor | JetTuple], dim: int = 0) -> JetTuple:
    """Taylor-mode arithmetic for ``aten.cat(tensors, dim)``.

    Concatenation is linear, so each Taylor coefficient is the concatenation of
    the operands' coefficients; constant entries contribute their value to the
    primal and zeros to every higher coefficient. In collapsed mode the batched
    coefficients (orders ``1..K-1``) carry a leading direction dim ``R``, so a
    non-negative concat ``dim`` shifts by one there and constant operands pad
    with ``(R, *shape)`` zeros to match. Standard mode has no batched
    coefficients, so that machinery stays inert (``dim`` unshifted, zeros of
    the operand's shape). A coefficient that is a symbolic zero (``None``) in
    every jet operand stays ``None``.

    Args:
        tensors: The list of operands; each is a jet or a constant ``Tensor``.
        dim: The concatenation dimension.

    Returns:
        The value and its Taylor coefficients.
    """
    # ``cat`` skips a 1-D empty operand (legacy behaviour; e.g. a transformer's
    # empty key/value cache, ``cat([tensor([]), key], -2)``). Drop such
    # constants up front: their batched zero padding ``(R, 0)`` would not be.
    tensors = [
        t for t in tensors if isinstance(t, JetTuple) or t.ndim != 1 or t.numel() != 0
    ]
    K = _jet_order(*tensors)
    first = next(t for t in tensors if isinstance(t, JetTuple))
    collapsed = first.collapsed
    R = first[1].shape[0] if collapsed else 0

    out = []
    for k in range(K + 1):
        if all(t[k] is None for t in tensors if isinstance(t, JetTuple)):
            out.append(None)
            continue
        batched = _is_batched(k, K, collapsed)
        d = dim + 1 if (batched and dim >= 0) else dim
        out.append(cat([_coeff(t, k, batched, R) for t in tensors], d))
    return JetTuple(tuple(out), collapsed=collapsed)


def jet_where(
    condition: Tensor,
    self: Tensor | JetTuple | float | int,
    other: Tensor | JetTuple | float | int,
) -> JetTuple:
    """Taylor-mode arithmetic for ``aten.where(condition, self, other)``.

    ``where(c, a, b) == where(c, a, 0) + where(c, 0, b)`` and each term is
    linear in its single operand, so a jet term maps coefficient-wise via
    :func:`_apply_linear` (a constant term stays plain) and :func:`jet_add`
    sums the two, validating ``K`` and broadcasting mode-aware.

    Args:
        condition: A constant boolean mask; a jet raises ``NotImplementedError``.
        self: The operand taken where ``condition`` holds, or a constant.
        other: The operand taken elsewhere, or a constant.

    Returns:
        The value and its Taylor coefficients.
    """
    if isinstance(condition, JetTuple):
        raise NotImplementedError("jet_where: a jet-valued condition is not supported")

    # A Python scalar takes the jet's dtype (``where`` of two scalars would
    # default to float32 and upcast a half-precision jet in ``jet_add``).
    ref = next(x[0] for x in (self, other) if isinstance(x, JetTuple))
    self, other = (
        ref.new_tensor(x) if isinstance(x, (float, int)) else x for x in (self, other)
    )

    def keep(t, cond):  # ``where(cond, t, 0)``: linear in ``t``
        return _deflinear(partial(where, cond, other=0.0))(t)

    return jet_add(keep(self, condition), keep(other, ~condition))


def jet_masked_fill(
    self: Tensor | JetTuple, mask: Tensor, value: Tensor | JetTuple | float | int
) -> JetTuple:
    """Taylor-mode arithmetic for ``aten.masked_fill(self, mask, value)``.

    Args:
        self: The tensor to fill and its Taylor coefficients, or a constant.
        mask: A constant boolean mask (a jet mask raises in :func:`jet_where`).
        value: The fill value: a scalar, a 0-d constant tensor, or a jet.

    Returns:
        ``where(mask, value, self)`` and its Taylor coefficients.
    """
    return jet_where(mask, value, self)


def jet_constant_pad_nd(
    self: Tensor | JetTuple, pad: list[int], value: float = 0.0
) -> Tensor | JetTuple:
    """Taylor-mode arithmetic for ``aten.constant_pad_nd(self, pad, value)``.

    Affine in ``self``: the primal is padded with ``value``, every coefficient
    with ``0`` (the padding is constant, so its derivatives vanish). Negative
    entries of ``pad`` crop. Mode-agnostic via :func:`_apply_linear`.

    Args:
        self: The tensor to pad and its Taylor coefficients, or a constant.
        pad: Padding per side, from the last dim backwards (``F.pad`` order).
        value: The constant fill value of the primal.

    Returns:
        The padded value and its Taylor coefficients.
    """
    prim = ops.aten.constant_pad_nd.default
    if not isinstance(self, JetTuple):
        return prim(self, pad, value)

    def pad_zero(c: Tensor) -> Tensor:
        return prim(c, pad, 0.0)

    return _apply_linear(self, pad_zero, primal=prim(self[0], pad, value))


# --- Loss functions ---


def jet_nll_loss_forward(
    self: JetTuple,
    target: Tensor,
    weight: Tensor | None,
    reduction: int,
    ignore_index: int,
) -> tuple[JetTuple, Tensor]:
    """Taylor-mode arithmetic for ``aten.nll_loss_forward``.

    ``nll_loss_forward(input, target, ...)`` is linear in ``input`` (the
    log-probabilities) once ``target`` / ``weight`` / ``reduction`` are fixed,
    so the same ATen op is applied to every Taylor coefficient. ``target`` and
    ``weight`` are constants (a label and per-class weights), not jets.

    The op returns ``(output, total_weight)``; ``total_weight`` depends only on
    ``target`` / ``weight``, so it is computed once from the primal and passed
    through as a constant. The result is a plain ``tuple`` so the downstream
    ``operator.getitem`` (selecting ``output``) falls through to native
    indexing and recovers the output jet.

    Args:
        self: The log-probabilities and their Taylor coefficients.
        target: The (constant) class-index targets.
        weight: Optional (constant) per-class weights, or ``None``.
        reduction: The ATen reduction enum -- ``0`` (none), ``1`` (mean),
            ``2`` (sum).
        ignore_index: Target value to ignore.

    Returns:
        A ``(output_jet, total_weight)`` tuple.

    Raises:
        NotImplementedError: If ``target`` or ``weight`` is Taylor-expanded;
            both must be constant tensors (the target is a class-index label).
    """
    if isinstance(target, JetTuple) or isinstance(weight, JetTuple):
        raise NotImplementedError(
            "jet_nll_loss_forward does not support a Taylor-expanded target or "
            "weight; both must be constant tensors (the target is a class-index "
            "label)."
        )
    prim = ops.aten.nll_loss_forward.default
    output, total_weight = prim(self[0], target, weight, reduction, ignore_index)

    def loss(c: Tensor) -> Tensor:
        return prim(c, target, weight, reduction, ignore_index)[0]

    return _apply_linear(self, loss, primal=output), total_weight


def jet_nll_loss_backward(
    grad_output: Tensor | JetTuple,
    self: Tensor | JetTuple,
    target: Tensor,
    weight: Tensor | None,
    reduction: int,
    ignore_index: int,
    total_weight: Tensor,
) -> Tensor | JetTuple:
    """Taylor-mode arithmetic for ``aten.nll_loss_backward``.

    Autograd's backward of ``nll_loss`` writes ``-grad_output`` (times the class
    weight, divided by ``total_weight`` for the mean) into the target column of
    a zero tensor shaped like ``self``. It is linear in ``grad_output`` and reads
    ``self`` only for its shape, so the ATen op is applied to every coefficient
    of ``grad_output`` with the primal of ``self``. A constant ``grad_output``
    gives a constant output.

    Args:
        grad_output: The incoming gradient and its Taylor coefficients, or a
            constant.
        self: The log-probabilities (or their jet); only the shape is used.
        target: The (constant) class-index targets.
        weight: Optional (constant) per-class weights, or ``None``.
        reduction: The ATen reduction enum -- ``0`` (none), ``1`` (mean),
            ``2`` (sum).
        ignore_index: Target value to ignore.
        total_weight: The (constant) ``total_weight`` the forward returned.

    Returns:
        The value and its Taylor coefficients, or a plain tensor when
        ``grad_output`` is a constant.

    Raises:
        NotImplementedError: If ``target``, ``weight``, or ``total_weight`` is
            Taylor-expanded; all three must be constant tensors.
    """
    if any(isinstance(t, JetTuple) for t in (target, weight, total_weight)):
        raise NotImplementedError(
            "jet_nll_loss_backward does not support a Taylor-expanded target, "
            "weight, or total_weight; all three must be constant tensors."
        )
    primal = _primal(self)

    def op(g: Tensor) -> Tensor:
        return ops.aten.nll_loss_backward.default(
            g, primal, target, weight, reduction, ignore_index, total_weight
        )

    return _deflinear(op)(grad_output)


# --- Embedding, indexing and storage ---


def jet_embedding(
    weight: Tensor | JetTuple, indices: Tensor, padding_idx: int = -1, *args
) -> JetTuple:
    """Taylor-mode arithmetic for ``aten.embedding(weight, indices, padding_idx, ...)``.

    ``weight[indices]`` is linear in ``weight`` for constant integer ``indices``,
    so the ATen op is applied coefficient-wise. The ``padding_idx`` row is a
    constant whose gradient autograd zeroes, so the coefficients at the
    positions that look it up are zero (the primal keeps the row's value).
    ``scale_grad_by_freq`` and ``sparse`` only shape autograd's backward and are
    forwarded unchanged.

    Args:
        weight: The embedding table and its Taylor coefficients.
        indices: The (constant) integer token indices.
        padding_idx: Row treated as a constant (``-1``: none).
        *args: The remaining ATen args (``scale_grad_by_freq``, ``sparse``).

    Returns:
        The looked-up rows and their Taylor coefficients.
    """

    def op(c: Tensor) -> Tensor:
        return ops.aten.embedding.default(c, indices, padding_idx, *args)

    if not isinstance(weight, JetTuple):
        return op(weight)
    K, collapsed = len(weight) - 1, weight.collapsed
    padded = (indices == padding_idx).unsqueeze(-1) if padding_idx >= 0 else None

    def coeff(k: int) -> Tensor | None:
        # Index the batched (R, V, D) coefficients along dim 1 instead of
        # vmapping the op: functorch's batching rule clones the whole table.
        w_k = weight[k]
        if w_k is None:
            return None
        c = w_k[:, indices] if _is_batched(k, K, collapsed) else op(w_k)
        return c if padded is None else c.masked_fill(padded, 0)

    return JetTuple(
        (op(weight[0]), *(coeff(k) for k in range(1, K + 1))), collapsed=collapsed
    )


def jet_index_put(
    self: Tensor | JetTuple,
    indices: list[Tensor | None],
    values: Tensor | JetTuple,
    accumulate: bool = False,
) -> JetTuple:
    """Taylor-mode arithmetic for ``aten.index_put(self, indices, values, accumulate)``.

    Jointly linear in ``self`` and ``values`` for constant integer ``indices``
    (autograd's backward of ``x[idx]`` scatters into ``new_zeros``), so
    :func:`_pair_linear` applies the op coefficient-wise.
    """
    return _pair_linear(
        lambda a, b: ops.aten.index_put.default(a, indices, b, accumulate)
    )(self, values)


def jet_copy(
    self: Tensor | JetTuple, src: Tensor | JetTuple, non_blocking: bool = False
) -> JetTuple:
    """Taylor-mode arithmetic for ``aten.copy(self, src, non_blocking)``.

    The output is ``src`` broadcast to ``self``'s shape and dtype, so it is
    linear in ``src`` and ``self`` enters only through its primal. A jet
    ``self`` with a constant ``src`` (its coefficients would be zero) raises.
    """
    if not isinstance(src, JetTuple):
        raise NotImplementedError("jet_copy: a jet self with a constant src")
    self = _primal(self)
    return _apply_linear(src, lambda c: ops.aten.copy.default(self, c, non_blocking))


def _check_view(
    x: Tensor, size: Sequence[int], stride: Sequence[int], storage_offset: int | None
) -> int:
    """Check that the view ``(size, stride, storage_offset)`` stays inside ``x``'s elements.

    Args:
        x: The tensor whose storage the view reads.
        size: Shape of the view.
        stride: Strides of the view.
        storage_offset: Storage offset of the view; ``None`` keeps ``x``'s.

    Returns:
        The view's offset relative to ``x``'s first element.

    Raises:
        NotImplementedError: If ``x`` is not dense (its elements do not fill
            ``[base, base + numel)``) or the view leaves that range; such a view
            reads storage no coefficient element corresponds to.
    """
    base, n = x.storage_offset(), x.numel()
    offset = base if storage_offset is None else storage_offset
    dense, expect = True, 1
    for s, k in sorted((s, k) for k, s in zip(x.shape, x.stride()) if k > 1):
        dense, expect = dense and s == expect, expect * k
    last = offset + sum((k - 1) * s for k, s in zip(size, stride) if k > 0)
    if not dense or offset < base or (0 not in size and last >= base + n):
        raise NotImplementedError(
            f"as_strided(size={list(size)}, stride={list(stride)}, offset={offset}) "
            f"on a tensor of shape {list(x.shape)}, stride {list(x.stride())}, offset "
            f"{base}: the jet rules need a dense input whose elements the view stays in."
        )
    return offset - base


def _in_layout_of(c: Tensor, x: Tensor) -> Tensor:
    """Copy ``c`` into a fresh buffer laid out like ``x`` (with storage offset 0)."""
    buf = c.new_empty(x.numel())
    buf.as_strided(x.shape, x.stride(), 0).copy_(c)
    return buf


def jet_as_strided(
    self: Tensor | JetTuple,
    size: list[int],
    stride: list[int],
    storage_offset: int | None = None,
) -> Tensor | JetTuple:
    """Taylor-mode arithmetic for ``aten.as_strided(self, size, stride, storage_offset)``.

    The op reads the storage behind its input, which a coefficient need not
    share (an expanded zero or a transposed coefficient has another layout).
    So each coefficient is first copied into the primal's layout, then viewed
    like the primal.
    """
    if not isinstance(self, JetTuple):
        return ops.aten.as_strided.default(self, size, stride, storage_offset)
    x = self[0]
    offset = _check_view(x, size, stride, storage_offset)

    def view(c: Tensor) -> Tensor:
        return _in_layout_of(c, x).as_strided(size, stride, offset)

    primal = ops.aten.as_strided.default(x, size, stride, storage_offset)
    return _apply_linear(self, view, primal=primal)


def jet_as_strided_scatter(
    self: Tensor | JetTuple,
    src: Tensor | JetTuple,
    size: list[int],
    stride: list[int],
    storage_offset: int | None = None,
) -> JetTuple:
    """Taylor-mode arithmetic for ``aten.as_strided_scatter(self, src, size, stride, offset)``.

    Writes ``src`` into the ``as_strided`` view of a copy of ``self``: jointly
    linear in both, so :func:`_pair_linear` applies it coefficient-wise. As in
    :func:`jet_as_strided`, the copy of a coefficient of ``self`` is laid out
    like the primal, so the view lands on the same elements. The primal comes
    from the native op: the copy has storage offset 0, but the native output
    keeps the input's, which a later ``as_strided`` node was traced with.
    """
    x = _primal(self)
    offset = _check_view(x, size, stride, storage_offset)

    def prim(a: Tensor, b: Tensor) -> Tensor:
        out = _in_layout_of(a, x)
        out.as_strided(size, stride, offset).copy_(b)
        return out.as_strided(x.shape, x.stride(), 0)

    def primal(a: Tensor, b: Tensor) -> Tensor:
        return ops.aten.as_strided_scatter.default(a, b, size, stride, storage_offset)

    return _pair_linear(prim, primal)(self, src)


# --- Rule-building factories (registered in :mod:`jet._rules`) ---
#
# These build the rule for a category of op; registration into the single
# ``RULES`` registry lives in :mod:`jet._rules`.


def _deflinear(prim: Callable) -> Callable:
    """Build a linear jet rule (standard or collapsed).

    Applies ``prim`` coefficient-wise via the mode-aware :func:`_apply_linear`
    when ``self`` is a ``JetTuple``; a non-jet ``self`` is passed straight to
    ``prim`` (total over constants). ``prim`` must be ``aten``-style -- the
    tensor first, structural args (``size``, ``dim``, ...) after -- and
    ``*args`` / ``**kwargs`` are forwarded to it.
    """

    def rule(self, *args, **kwargs):
        if not isinstance(self, JetTuple):
            return prim(self, *args, **kwargs)
        return _apply_linear(self, lambda c: prim(c, *args, **kwargs))

    return rule


def _deflinear_first(prim: Callable) -> Callable:
    """Build the jet rule of an op that is linear in its first tensor argument.

    Like :func:`_deflinear`, but the later tensor arguments are read only for
    what their coefficients cannot change (a shape, integer indices, the piece
    of a piecewise-linear function), so a jet among them is replaced by its
    primal. E.g. ``avg_pool2d_backward(grad_output, self, ...)`` spreads each
    entry of ``grad_output`` evenly over its window; ``self`` only sets the
    output's shape. ``threshold_backward(grad_output, self, threshold)`` keeps
    ``grad_output`` where ``self > threshold``, whatever ``self``'s
    coefficients. Contrast ``tanh_backward(grad_output, output) = grad_output
    * (1 - output**2)``, where ``output``'s coefficients enter the product:
    not a linear op but a composition.
    """

    def rule(self, *args, **kwargs):
        args = tuple(_primal(a) for a in args)
        return _deflinear(prim)(self, *args, **kwargs)

    return rule


def _pair_linear(
    prim: Callable[[Tensor, Tensor], Tensor],
    primal: Callable[[Tensor, Tensor], Tensor] | None = None,
) -> Callable:
    """Build the jet rule of an op jointly linear in two tensor operands.

    Jointly linear: linear in the pair, ``prim(a, b) = A a + B b`` for linear
    maps ``A``, ``B`` (e.g. ``index_put``), unlike a bilinear ``a * b``. Hence
    each coefficient is ``prim(a_k, b_k)`` (``vmap``ped over ``R`` in a
    collapsed batched slot); a constant operand enters the primal and
    contributes zeros to every coefficient, and a coefficient that is a
    symbolic zero (``None``) in both operands stays ``None``. ``primal`` computes the value
    instead of ``prim`` when the two differ (the native op may keep
    storage metadata that a linear re-implementation does not).
    """
    primal = prim if primal is None else primal
    batched_prim = vmap(prim)

    def rule(a: Tensor | JetTuple, b: Tensor | JetTuple) -> JetTuple:
        K = _jet_order(a, b)
        jet = a if isinstance(a, JetTuple) else b
        R = jet[1].shape[0] if jet.collapsed else 0

        out = [primal(_coeff(a, 0, False, R), _coeff(b, 0, False, R))]
        for k in range(1, K + 1):
            if all(x[k] is None for x in (a, b) if isinstance(x, JetTuple)):
                out.append(None)
                continue
            batched = _is_batched(k, K, jet.collapsed)
            op = batched_prim if batched else prim
            out.append(op(_coeff(a, k, batched, R), _coeff(b, k, batched, R)))
        return JetTuple(out, collapsed=jet.collapsed)

    return rule


def jet_local_scalar_dense(self: JetTuple) -> bool | int | float:
    """Taylor-mode arithmetic for ``aten._local_scalar_dense(self)``, i.e. ``self.item()``.

    Args:
        self: A tensor with one element and its Taylor coefficients.

    Returns:
        The primal's Python number. It is no tensor any more, so it carries no
        Taylor coefficients, like the number ``item()`` returns in ``torch.func.jvp``.
    """
    return self[0].item()


def _defcompare(prim: Callable) -> Callable[..., Tensor]:
    """Build the rule of a comparison: the comparison of the primals.

    The result is a constant boolean ``Tensor``, not a jet: a comparison is
    piecewise constant, so all its Taylor coefficients are zero.
    """
    return lambda self, other: prim(_primal(self), _primal(other))


def _defzero(prim: Callable) -> Callable:
    """Build a constant-output jet rule (output independent of the input).

    Mode-agnostic (standard *or* collapsed): the Taylor expansion of a
    constant-output op has all coefficients zero, so only the primal carries
    information. ``prim`` is applied to the primal to produce the output value
    (which carries any ``dtype`` / ``device`` / ``layout`` kwargs the user
    passed). ``c_1`` is a zero with the output's shape (not the input's:
    ``new_zeros`` picks its own size) behind its input slot's leading direction
    dims (``(R, *out)`` when collapsed and ``K > 1``); the higher coefficients
    are symbolic zeros (``None``). The output mode follows ``self.collapsed``.
    """

    def rule(self: JetTuple, *args, **kwargs) -> JetTuple:
        primal_out = prim(self[0], *args, **kwargs)
        coeffs: list[Tensor | None] = [None] * (len(self) - 1)
        if coeffs:
            lead = self[1].shape[: self[1].ndim - self[0].ndim]
            coeffs[0] = _zero_coeff(primal_out, (*lead, *primal_out.shape))
        return JetTuple([primal_out, *coeffs], collapsed=self.collapsed)

    return rule
