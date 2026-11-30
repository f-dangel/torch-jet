"""Taylor mode through a training loop with PyTorch's functional optimizer kernels.

``torch.optim.sgd.sgd``, ``torch.optim.adam.adam`` and ``torch.optim.adamw.adamw``
update the parameters and state tensors they are given in place, so the traced
loop clones the parameters first. The reference is the same loop with the
kernel's update written out of place by hand, in the nested reverse-mode oracle.
An SGD momentum buffer that starts at ``None`` is seeded with the detached first
gradient, a constant. The optimizer classes (``torch.optim.SGD``, ...) are not
supported.
"""

from functools import partial
from typing import Any, Callable

from pytest import mark
from torch import Tensor, arange, manual_seed, maximum, rand, tanh, tensor, zeros_like
from torch.func import grad
from torch.optim.adam import adam
from torch.optim.adamw import adamw
from torch.optim.sgd import sgd
from torch.testing import assert_close

from jet import jet
from jet._jet import _rev_jet
from test.test_torchvision import ORDER_IDS, ORDERS
from test.utils import device_kw, make_jet_args, rev_collapsed_jet, tolerances_for

#: Shapes of the MLP's parameters ``[W1, b1, W2]`` and of one batch ``(x, y)``.
PARAM_SHAPES, BATCH_SHAPES = [(2, 3), (2,), (1, 2)], [(4, 3), (4, 1)]
#: Number of training steps, each on its own batch.
STEPS = 3
#: Plain SGD in the kernel's hyper-parameters; the cases override some of them.
SGD = dict(
    lr=0.1, weight_decay=0, momentum=0, dampening=0, nesterov=False, maximize=False
)
SGD_CASES = {
    "plain": SGD,
    "momentum": SGD | dict(momentum=0.9),
    "momentum_dampening_weight_decay": SGD
    | dict(momentum=0.9, dampening=0.5, weight_decay=0.1),
    "nesterov_weight_decay_maximize": SGD
    | dict(momentum=0.9, nesterov=True, weight_decay=0.1, maximize=True),
}
#: Plain Adam in the kernels' hyper-parameters; the cases override some of them.
ADAM = dict(lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8)
ADAM |= dict(weight_decay=0, maximize=False, amsgrad=False)
ADAM_CASES = {
    "plain": ADAM,
    "weight_decay": ADAM | dict(weight_decay=0.1),
    "maximize": ADAM | dict(maximize=True),
    # With a small ``beta2``, old and new second moments both win the maximum.
    "amsgrad": ADAM | dict(amsgrad=True, beta2=0.5),
}
#: The input feature that the zero-gradient test sets to zero.
DEAD = 0


def _setup(device: str) -> tuple[list[Tensor], list[list[Tensor]]]:
    """Draw the initial parameters and one batch per training step."""
    manual_seed(0)
    kw = device_kw(device)
    params = [rand(*shape, **kw) for shape in PARAM_SHAPES]
    return params, [[rand(*s, **kw) for s in BATCH_SHAPES] for _ in range(STEPS)]


def _loss(params: list[Tensor], x: Tensor, y: Tensor) -> Tensor:
    """Mean squared error of a two-layer tanh MLP."""
    W1, b1, W2 = params
    return ((tanh(x @ W1.T + b1) @ W2.T - y) ** 2).mean()


def _sgd_state(params: list[Tensor], zero_bufs: bool) -> tuple[tuple, tuple]:
    """Build SGD's state, the momentum buffers (zero or ``None``); no constants."""
    return ([zeros_like(p) if zero_bufs else None for p in params],), ()


def _sgd_ref(params: list, grads: list, bufs: list, **hyper: Any) -> None:
    """The kernel's update written by hand: new tensors, put into the lists."""
    lr, weight_decay, momentum, dampening, nesterov, maximize = (hyper[k] for k in SGD)
    for i, (p, g, b) in enumerate(zip(params, grads, bufs)):
        g = (-g if maximize else g) + weight_decay * p
        if momentum != 0:
            # The kernel seeds a ``None`` buffer with the detached gradient.
            b = g.detach() if b is None else momentum * b + (1 - dampening) * g
            bufs[i] = b
            g = g + momentum * b if nesterov else b
        params[i] = p - lr * g


def _adam_state(params: list[Tensor], amsgrad: bool) -> tuple[tuple, tuple]:
    """Build Adam's state, the moments at zero; its constants are the step counts."""
    m, v, v_max = ([zeros_like(p) for p in params] for _ in range(3))
    # Only amsgrad takes the maxima of the second moments.
    return (m, v, v_max if amsgrad else []), ([tensor(0.0) for _ in params],)


def _adam_ref(
    params: list, grads: list, m: list, v: list, v_max: list, steps: list, **hyper: Any
) -> None:
    """The kernels' update written by hand: new tensors, put into the lists."""
    lr, beta1, beta2, eps, weight_decay, maximize, amsgrad = (hyper[k] for k in ADAM)
    for i, (p, g) in enumerate(zip(params, grads)):
        steps[i] = steps[i] + 1
        t = steps[i].item()
        g = -g if maximize else g
        if hyper["decoupled_weight_decay"]:  # AdamW
            p = p * (1 - lr * weight_decay)
        else:
            g = g + weight_decay * p
        m[i] = beta1 * m[i] + (1 - beta1) * g
        v[i] = beta2 * v[i] + (1 - beta2) * g**2
        if amsgrad:
            v_max[i] = maximum(v_max[i], v[i])
        denom = (v_max[i] if amsgrad else v[i]).sqrt() / (1 - beta2**t) ** 0.5 + eps
        params[i] = p - lr / (1 - beta1**t) * m[i] / denom


def _train(params: list[Tensor], batches: list, step: Callable, init: Callable):
    """Train with ``step`` from the state ``init`` builds; return parameters and state."""
    params = [p.clone() for p in params]
    state, constants = init(params)
    for x, y in batches:
        step(params, grad(_loss)(params, x, y), *state, *constants)
    # Plain SGD never fills ``None`` buffers; they are not part of the result.
    return params, *([s for s in entry if s is not None] for entry in state)


def _assert_jet_matches(
    kernel: Callable,
    ref: Callable,
    init: Callable,
    K: int,
    collapsed: bool,
    device: str,
):
    """The jet of training with ``kernel`` matches that of the hand-written ``ref``."""
    params, batches = _setup(device)
    jet_args = make_jet_args((params,), K, collapsed)
    train = partial(_train, batches=batches, init=init)
    oracle = rev_collapsed_jet if collapsed else _rev_jet
    expected = oracle(partial(train, step=ref))(*jet_args)
    actual = jet(partial(train, step=kernel), (params,), collapsed=collapsed)(*jet_args)
    assert_close(actual, expected, **tolerances_for(device))


@mark.parametrize("zero_bufs", [True, False], ids=["zero_bufs", "none_bufs"])
@mark.parametrize("hyper", SGD_CASES.values(), ids=SGD_CASES)
@mark.parametrize("K, collapsed", ORDERS, ids=ORDER_IDS)
def test_sgd(
    zero_bufs: bool, hyper: dict[str, Any], K: int, collapsed: bool, device: str
):
    """The jet of the SGD kernel's training loop matches the hand-written loop's."""
    kernel, ref = partial(sgd, foreach=False, **hyper), partial(_sgd_ref, **hyper)
    init = partial(_sgd_state, zero_bufs=zero_bufs)
    _assert_jet_matches(kernel, ref, init, K, collapsed, device)


@mark.parametrize("kernel", [adam, adamw], ids=["adam", "adamw"])
@mark.parametrize("hyper", ADAM_CASES.values(), ids=ADAM_CASES)
@mark.parametrize("K, collapsed", ORDERS, ids=ORDER_IDS)
def test_adam(
    kernel: Callable, hyper: dict[str, Any], K: int, collapsed: bool, device: str
):
    """The jet of an Adam kernel's training loop matches the hand-written loop's."""
    ref = partial(_adam_ref, decoupled_weight_decay=kernel is adamw, **hyper)
    kernel = partial(kernel, foreach=False, **hyper)
    init = partial(_adam_state, amsgrad=hyper["amsgrad"])
    _assert_jet_matches(kernel, ref, init, K, collapsed, device)


@mark.parametrize("case", ["plain", "amsgrad"])
@mark.parametrize("K, collapsed", ORDERS, ids=ORDER_IDS)
def test_adam_zero_gradient(case: str, K: int, collapsed: bool, device: str):
    """An entry whose gradient jet is exactly zero stays where it is, without NaN.

    A zero input feature gives its column of ``W1`` such a gradient: there Adam
    divides zero by the square root of zero, which has no derivatives. The other
    entries train as if the feature did not exist, which is the reference.
    """
    (params, batches), hyper = _setup(device), ADAM_CASES[case]
    live = arange(params[0].shape[1], device=device) != DEAD
    train = partial(_train, init=partial(_adam_state, amsgrad=hyper["amsgrad"]))
    kernel = partial(adam, foreach=False, **hyper)
    kernel = partial(train, batches=[[x * live, y] for x, y in batches], step=kernel)

    def ref(params: list[Tensor]):
        (W1, *rest), live_batches = params, [[x[:, live], y] for x, y in batches]
        step = partial(_adam_ref, decoupled_weight_decay=False, **hyper)
        return train([W1[:, live], *rest], live_batches, step=step)

    jet_args = make_jet_args((params,), K, collapsed)
    oracle = rev_collapsed_jet if collapsed else _rev_jet
    actual = jet(kernel, (params,), collapsed=collapsed)(*jet_args)
    for got, want in zip(actual, oracle(ref)(*jet_args)):  # parameters, then moments
        got = [
            tuple(c[..., live] for c in g) if i == 0 else g for i, g in enumerate(got)
        ]
        assert_close(got, want, **tolerances_for(device))
    # At the dead entries, the parameter keeps its jet and the moments are zero.
    new_W1, *moments = (group[0] for group in actual if group)
    for c, c_old in zip(new_W1, jet_args[0][0]):
        assert_close(c[..., ~live], c_old[..., ~live], rtol=0, atol=0)
    assert all((c[..., ~live] == 0).all() for moment in moments for c in moment)
