"""Implements a function transform that computes the Laplacian via jets."""

from typing import Callable

from torch import Tensor, eye

from jet._jet import _uncollapsed_via_vmap, jet
from jet.primitives import _zero_coeff
from jet.utils import (
    PyTree,
    require_single_tensor_input,
    require_single_tensor_output,
    sample,
    validate_randomization,
)

SUPPORTED_DISTRIBUTIONS = ["normal", "rademacher"]


def laplacian(
    f: Callable[[Tensor], Tensor],
    mock_args: tuple[PyTree[Tensor], ...],
    collapsed: bool = True,
    randomization: tuple[str, int] | None = None,
    weighting: tuple[Callable[[Tensor, Tensor], Tensor], int] | None = None,
) -> Callable[[*tuple[PyTree[Tensor], ...]], Tensor]:
    r"""Transform f into a function that computes lap(f(x)).

    The Laplacian of a function $f(\mathbf{x}) \in \mathbb{R}$ with
    $\mathbf{x} \in \mathbb{R}^D$ is defined as the Hessian trace, or

    $$
    \Delta f(\mathbf{x})
    =
    \sum_{d=1}^D
    \frac{\partial^2 f(\mathbf{x})}{\partial x_d^2} \in \mathbb{R}\,.
    $$

    For functions that produce vectors or tensors, the Laplacian
    is defined per output component and has the same shape as $f(\mathbf{x})$.

    Only single-tensor functions (one tensor in, one tensor out) are supported.

    Args:
        f: The function whose Laplacian is computed. Must consume and return a
            single tensor.
        mock_args: Mock positional arguments for tracing ``f``, provided as a
            tuple matching ``f``'s positional arguments. Does not need to be the
            actual input; only shapes and dtypes matter. Currently must be a
            one-tuple of a single tensor.
        collapsed: Whether to use collapsed Taylor mode. If ``True``
            (default), uses the collapsed dispatch path
            (``JetInterpreter(..., collapsed=True)``) that directly propagates
            the summed second-order coefficient. If ``False``, propagates full
            2-jets over all directions via [`vmap`][torch.func.vmap] and sums afterward.
            Collapsed mode is the more efficient default: propagating the
            summed coefficient moves smaller tensors through the graph.
        randomization: Optional tuple containing the distribution type and number
            of samples for randomized Laplacian. If provided, the Laplacian will
            be computed using Monte-Carlo sampling. The first element is the
            distribution type (e.g., 'normal', 'rademacher'), and the second is the
            number of samples to use.
        weighting: How to weight the second-order derivatives, given as a tuple
            ``(apply_S, rank_C)``. The weights form a coefficient matrix
            $\mathbf{C}(\mathbf{x}) \in \mathbb{R}^{D \times D}$ ($D$ =
            ``x.numel()``) entering the Laplacian as the weighted Hessian
            contraction $\sum_{i,j} [\mathbf{C}(\mathbf{x})]_{ij}\,
            \partial^2 f(\mathbf{x}) / \partial x_i \partial x_j$, supplied
            through a symmetric factorization $\mathbf{C} = \mathbf{S}
            \mathbf{S}^\top$ with $\mathbf{S}(\mathbf{x}) \in
            \mathbb{R}^{D \times r}$:

            - ``apply_S``: a callable ``(x, V) -> V @ S(x).T`` applying
              $\mathbf{S}(\mathbf{x})^\top$ to ``V`` of shape ``(K, rank_C)``
              (arbitrary ``K``), returning shape ``(K, *x.shape)``.
            - ``rank_C``: the factorization rank $r$.

            If ``None`` (default), $\mathbf{C}$ is the identity and the standard
            (unweighted) Laplacian is computed.

    Returns:
        A plain Python callable ``lap_f(*args)`` that maps ``x → lap(f(x))``.
        To bake the operator into an FX [`GraphModule`][torch.fx.GraphModule] (for
        graph passes, [`torch.compile`][torch.compile], etc.), apply
        [`capture_graph`][jet.capture_graph] yourself.

    Examples:
        >>> from torch import manual_seed, rand, zeros
        >>> from torch.func import hessian
        >>> from torch.nn import Linear, Tanh, Sequential
        >>> from jet import laplacian
        >>> _ = manual_seed(0) # make deterministic
        >>> f = Sequential(Linear(3, 1), Tanh())
        >>> x0 = rand(3)
        >>> # Compute the Laplacian via Taylor mode
        >>> lap = laplacian(f, (zeros(3),))(x0)
        >>> assert lap.shape == f(x0).shape
        >>> # Compute the Laplacian with PyTorch's autodiff (Hessian trace)
        >>> lap_pt = hessian(f)(x0).squeeze(0).trace().unsqueeze(0)
        >>> assert lap.shape == lap_pt.shape
        >>> assert lap_pt.allclose(lap)

        **Weighted Laplacian.** Pass ``weighting=(S_fn, rank_C)`` where ``S_fn``
        applies the factor ``S(x)`` of the weight matrix ``C(x) = S(x) @ S(x).T``
        to a matrix ``V`` via ``S_fn(x, V) = V @ S(x).T``. The transform then
        returns the weighted Hessian contraction ``sum_{i,j} C_ij d^2f/dx_i dx_j``;
        for a diagonal ``C = diag(w)`` this is ``sum_d w_d d^2f/dx_d^2``:

        >>> from torch import tensor
        >>> w = tensor([1.0, 2.0, 3.0])  # per-coordinate weights
        >>> def S_fn(x, V):  # C(x) = S @ S.T = diag(w), so S = diag(sqrt(w))
        ...     return (V @ w.sqrt().diag().T).reshape(V.shape[0], *x.shape)
        >>> lap_w = laplacian(f, (zeros(3),), weighting=(S_fn, 3))(x0)
        >>> H = hessian(f)(x0).squeeze(0)  # Hessian of f at x0
        >>> assert lap_w.squeeze().allclose((w * H.diagonal()).sum())
    """
    mock_x = require_single_tensor_input(mock_args, "laplacian")
    in_shape = mock_x.shape
    in_dim = mock_x.numel()

    rank_weightings = in_dim if weighting is None else weighting[1]

    validate_randomization(randomization, SUPPORTED_DISTRIBUTIONS)

    num_jets = rank_weightings if randomization is None else randomization[1]
    apply_weightings = (
        (lambda x, V: V.reshape(num_jets, *in_shape))
        if weighting is None
        else weighting[0]
    )

    cjet_f = (
        jet(f, mock_args, collapsed=True)
        if collapsed
        else _uncollapsed_via_vmap(f, mock_args, randomization)
    )

    def lap_f(*args: PyTree[Tensor]) -> Tensor:
        """Compute the (weighted and/or randomized) Laplacian of f at x.

        Args:
            *args: Positional arguments for ``f`` (currently a single tensor
                matching the mock input's shape).

        Returns:
            The (weighted and/or randomized) Laplacian. Has the same shape as
                ``f(x)``.

        Raises:
            ValueError: If the input shape does not match the mock input shape.
        """
        (x,) = args
        if x.shape != in_shape:
            raise ValueError(f"Expected input shape {in_shape}, got {x.shape}.")

        # Set up first Taylor coefficients
        shape = (num_jets, rank_weightings)
        in_meta = {"dtype": x.dtype, "device": x.device}
        V = (
            eye(rank_weightings, **in_meta)
            if randomization is None
            else sample(x, randomization[0], shape)
        )
        X1 = apply_weightings(x, V)
        # The second input coefficient is zero. The collapsed path passes a
        # symbolic zero (``None``), so the rules skip its terms; the uncollapsed
        # path wraps a standard jet in ``vmap`` and must pass a real zero tensor.
        z = None if collapsed else _zero_coeff(x, x.shape)

        _, _, F2 = require_single_tensor_output(cjet_f((x, X1, z)), "laplacian")

        if randomization is not None:
            monte_carlo_scaling = 1.0 / randomization[1]
            F2 = F2 * monte_carlo_scaling

        return F2

    return lap_f
