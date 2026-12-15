"""Taylor mode through a training loop with PyTorch's functional optimizer kernels.

``torch.optim.sgd.sgd``, ``torch.optim.adam.adam`` and ``torch.optim.adamw.adamw``
update the parameters and state tensors they are given in place, so the traced
loop clones the parameters first. The reference is the same loop with the
kernel's update written out of place by hand, in the nested reverse-mode oracle.
An SGD momentum buffer that starts at ``None`` is seeded with the detached first
gradient, a constant. The optimizer classes (``torch.optim.SGD``, ...) are not
supported.

``test_step_with_batch_norm`` does not use a kernel: it writes one SGD step on a
model with batch norm by hand and compares with the oracle.
"""

from copy import deepcopy
from functools import partial
from typing import Any, Callable

from pytest import mark
from torch import Tensor, manual_seed, maximum, rand, tanh, tensor, zeros_like
from torch.func import functional_call, grad
from torch.nn import BatchNorm1d, Linear, Sequential, Tanh
from torch.nn.functional import mse_loss
from torch.optim.adam import adam
from torch.optim.adamw import adamw
from torch.optim.sgd import sgd
from torch.testing import assert_close
from torch.utils._pytree import tree_map

from jet import freeze, jet
from jet._jet import _rev_jet
from test.test_torchvision import ORDER_IDS, ORDERS
from test.utils import (
    assert_jet_matches_oracle,
    device_kw,
    make_jet_args,
    rev_collapsed_jet,
    tolerances_for,
)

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
ADAM = dict(
    lr=0.01,
    beta1=0.9,
    beta2=0.999,
    eps=1e-8,
    weight_decay=0,
    maximize=False,
    amsgrad=False,
)
ADAM_CASES = {
    "plain": ADAM,
    "weight_decay": ADAM | dict(weight_decay=0.1),
    "maximize": ADAM | dict(maximize=True),
    # With a small ``beta2``, old and new second moments both win the maximum.
    "amsgrad": ADAM | dict(amsgrad=True, beta2=0.5),
}
#: Run a test on the kernel's single-tensor and its multi-tensor (foreach) path.
FOREACH = mark.parametrize("foreach", [False, True], ids=["single", "foreach"])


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


def _step(
    params: list, state: tuple, constants: tuple, x: Tensor, y: Tensor, kernel: Callable
):
    """One step of ``kernel``: the new parameters, state and constants."""
    params, state, constants = tree_map(Tensor.clone, (params, state, constants))
    kernel(params, grad(_loss)(params, x, y), *state, *constants)
    return params, state, constants


def _constant(t: Tensor, like: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    """Turn ``t`` into a jet with zero coefficients, in the order and mode of ``like``."""
    # In collapsed mode, all coefficients but the last lead with the directions.
    leading = [c.shape[: c.ndim - like[0].ndim] for c in like[1:]]
    return (t, *(t.new_zeros((*lead, *t.shape)) for lead in leading))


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


@FOREACH
@mark.parametrize("zero_bufs", [True, False], ids=["zero_bufs", "none_bufs"])
@mark.parametrize("hyper", SGD_CASES.values(), ids=SGD_CASES)
@mark.parametrize("K, collapsed", ORDERS, ids=ORDER_IDS)
def test_sgd(
    foreach: bool, zero_bufs: bool, hyper: dict, K: int, collapsed: bool, device: str
):
    """The jet of the SGD kernel's training loop matches the hand-written loop's."""
    kernel, ref = partial(sgd, foreach=foreach, **hyper), partial(_sgd_ref, **hyper)
    init = partial(_sgd_state, zero_bufs=zero_bufs)
    _assert_jet_matches(kernel, ref, init, K, collapsed, device)


@FOREACH
@mark.parametrize("kernel", [adam, adamw], ids=["adam", "adamw"])
@mark.parametrize("hyper", ADAM_CASES.values(), ids=ADAM_CASES)
@mark.parametrize("K, collapsed", ORDERS, ids=ORDER_IDS)
def test_adam(
    foreach: bool, kernel: Callable, hyper: dict, K: int, collapsed: bool, device: str
):
    """The jet of an Adam kernel's training loop matches the hand-written loop's."""
    ref = partial(_adam_ref, decoupled_weight_decay=kernel is adamw, **hyper)
    kernel = partial(kernel, foreach=foreach, **hyper)
    init = partial(_adam_state, amsgrad=hyper["amsgrad"])
    _assert_jet_matches(kernel, ref, init, K, collapsed, device)


#: The kernels that are also traced one step at a time, and what builds their state.
STEPWISE = {
    "sgd": (partial(sgd, **SGD_CASES["momentum"]), partial(_sgd_state, zero_bufs=True)),
    "adam": (partial(adam, **ADAM), partial(_adam_state, amsgrad=False)),
}


@FOREACH
@mark.parametrize("frozen", [False, True], ids=["jet", "frozen"])
@mark.parametrize("kernel, init", STEPWISE.values(), ids=STEPWISE)
@mark.parametrize("K, collapsed", ORDERS, ids=ORDER_IDS)
def test_stepwise(
    foreach: bool,
    frozen: bool,
    kernel: Callable,
    init: Callable,
    K: int,
    collapsed: bool,
    device: str,
):
    """A step traced once and called on its own outputs matches the whole loop."""
    (params, batches), kernel = _setup(device), partial(kernel, foreach=foreach)
    state, constants = init(params)
    mock = (params, state, constants, *batches[0])
    jet_step = jet(partial(_step, kernel=kernel), mock, collapsed=collapsed)
    jet_args = make_jet_args((params,), K, collapsed)
    constant = partial(_constant, like=jet_args[0][0])

    def step(jet_params: list, jet_state: tuple, *constants: tuple | Tensor):
        """The jet of one step. Constants and batch are tensors, not jets."""
        *out, jet_constants = jet_step(
            jet_params, jet_state, *tree_map(constant, constants)
        )
        return (*out, tuple([c for c, *_ in group] for group in jet_constants))

    args = (*jet_args, tree_map(constant, state), constants)
    if frozen:
        step = freeze(step, (*args, *batches[0]))
    # The frozen step is traced at step count 0 and also called at later counts: a
    # count baked into the trace would be silently wrong there.
    for batch in batches:
        args = step(*args, *batch)
    train = partial(_train, batches=batches, step=kernel, init=init)
    expected = jet(train, (params,), collapsed=collapsed)(*jet_args)
    assert_close((args[0], *args[1]), expected, **tolerances_for(device))
    assert_close(args[2], tree_map(lambda c: c + len(batches), constants))


@mark.parametrize("K, collapsed", ORDERS, ids=ORDER_IDS)
def test_step_with_batch_norm(K: int, collapsed: bool, device: str):
    """The jet of an SGD step with batch norm and a validation loss matches the oracle.

    The buffers are passed in, cloned, and returned. The new running statistics
    depend on the parameters and the batch, and the validation loss in eval mode
    depends on the new running statistics.
    """
    model = Sequential(Linear(3, 2), BatchNorm1d(2), Tanh(), Linear(2, 1))
    eval_model = deepcopy(model).eval()

    def loss(params: dict, buffers: dict, x: Tensor, y: Tensor, module: Sequential):
        """Mean squared error and the buffers after the forward pass."""
        buffers = tree_map(Tensor.clone, buffers)
        return mse_loss(functional_call(module, (params, buffers), (x,)), y), buffers

    def step(params: dict, buffers: dict, batch: tuple, validation: tuple):
        """One SGD step on ``batch``, then the loss on ``validation`` in eval mode."""
        grads, buffers = grad(loss, has_aux=True)(params, buffers, *batch, model)
        params = {name: p - SGD["lr"] * grads[name] for name, p in params.items()}
        return loss(params, buffers, *validation, eval_model)[0], params, buffers

    def args():
        """Sample parameters, buffers, a training batch and a validation batch."""
        params = {name: rand(p.shape) for name, p in model.named_parameters()}
        buffers = {name: rand(b.shape) for name, b in model.named_buffers()}
        X_train, y_train = rand(4, 3), rand(4, 1)
        X_val, y_val = rand(5, 3), rand(5, 1)
        return params, buffers, (X_train, y_train), (X_val, y_val)

    config = {"f": lambda _: step, "args_fn": args}
    assert_jet_matches_oracle(config, K, collapsed, device)
