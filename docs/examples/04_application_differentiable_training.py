"""# Application: Differentiable Training

In this example, we will use Taylor mode to compute how a perturbation of the
training pipeline changes the result of training. We will write the trained
parameters as a function of the perturbation, and compute the Taylor expansion of
this function by propagating a jet through the entire training loop.

We will see that this allows us to answer counterfactual questions of the form

<blockquote style="text-align: center;">
What would the trained model look like, and how would it behave, had we trained
the model under a perturbation?
</blockquote>

Let's get the imports out of the way.
"""

from collections.abc import Callable
from math import factorial
from shutil import which

from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap
from torch import (
    Tensor,
    arange,
    eye,
    float64,
    isin,
    linspace,
    manual_seed,
    meshgrid,
    ones_like,
    rand,
    randn,
    stack,
    tensor,
    zeros,
    zeros_like,
)
from torch.func import grad, hessian, jacrev, vmap
from torch.linalg import solve
from tueplots import bundles

from jet import capture_graph, jet

# Use the parameter space figure as the gallery thumbnail.
# mkdocs_gallery_thumbnail_number = 2

_ = manual_seed(0)  # make deterministic

DTYPE = float64
USETEX = which("latex") is not None  # use LaTeX in figures if available

# %%
#
# ## Introduction
#
# We train a model with parameters $\boldsymbol{\theta}$ by minimizing a loss
# $\mathcal{L}(\boldsymbol{\theta}, \epsilon)$. The scalar $\epsilon \in
# \mathbb{R}$ is a perturbation of the training pipeline, and $\epsilon = 0$ is the
# unperturbed pipeline. Training turns each value of $\epsilon$ into trained
# parameters. We call this function the parameter response,
# $$
# \boldsymbol{\theta}^\star(\epsilon)
# = \arg\min_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta}, \epsilon)\,.
# $$
# We want to know how the trained parameters react to the perturbation, without
# training again for every value of $\epsilon$. To do that, we write down the Taylor
# expansion of the parameter response around the unperturbed pipeline,
# $$
# \boldsymbol{\theta}^\star(\epsilon)
# = \boldsymbol{\theta}_0 + \boldsymbol{\theta}_1 \epsilon
# + \frac{1}{2} \boldsymbol{\theta}_2 \epsilon^2 + \ldots
# \qquad \text{with} \qquad
# \boldsymbol{\theta}_k = \left.
# \frac{\mathrm{d}^k \boldsymbol{\theta}^\star(\epsilon)}{\mathrm{d} \epsilon^k}
# \right|\_{\epsilon = 0}\,.
# $$
# The $\boldsymbol{\theta}_k$ are exactly the Taylor coefficients that Taylor mode
# computes. We view training as a function $\epsilon \mapsto
# \boldsymbol{\theta}^\star(\epsilon)$ and feed it the jet $(\epsilon_0, \epsilon_1,
# \epsilon_2, \dots) = (0, 1, 0, \dots)$ of the curve $\epsilon(t) = t$. The output
# is the jet $(\boldsymbol{\theta}_0, \boldsymbol{\theta}_1, \boldsymbol{\theta}_2,
# \dots)$, i.e. the leading derivatives of the parameter response function
# $\boldsymbol{\theta}^\star(\epsilon)$.

# %%
#
# ## Setup: Removing Data Points
#
# As a concrete perturbation, we re-weight a group of training data points. This is
# a common perturbation to assess the influence of this data on a model's behavior
# (e.g. such a group could be all data points that come from one unreliable source).
# We follow the formulation of influence functions
# ([Koh & Liang, 2017](https://arxiv.org/abs/1703.04730)) and add $\epsilon$ times
# their losses to the training loss. Let $\mathbb{D}$ be the training data set with
# $N = \lvert \mathbb{D} \rvert$ data points and per-datum losses
# $\ell_n(\boldsymbol{\theta})$, which include the regularization, and let
# $\mathbb{G} \subseteq \mathbb{D}$ be the group with $G = \lvert \mathbb{G} \rvert$
# data points. We write $n \in \mathbb{G}$ if data point $n$ is in the group. The
# perturbed loss is
# $$
# \mathcal{L}(\boldsymbol{\theta}, \epsilon)
# = \frac{1}{N} \sum_{n=1}^N \ell_n(\boldsymbol{\theta})
# + \epsilon \sum_{n \in \mathbb{G}} \ell_n(\boldsymbol{\theta})\,.
# $$
# Two values of $\epsilon$ have a simple meaning.
#
# - $\epsilon = 0$ is training on $\mathbb{D}$, without perturbation.
# - $\epsilon = -\frac{1}{N}$ removes the group from the loss, as if we had deleted
#   it from the data set and trained on $\mathbb{D} \setminus \mathbb{G}$.
#
# In general, a negative $\epsilon$ down-weights the group, and a positive
# $\epsilon$ up-weights it. The weight $\frac{1}{N} + \epsilon$ of a data point in
# the group must not be negative, so $\epsilon \ge -\frac{1}{N}$.
#
# We will train a simple linear regression with L2 regularization of strength
# $\lambda$. The model $f_{\boldsymbol{\theta}}(x) = w x + b$ with parameters
# $\boldsymbol{\theta} = (w, b)^\top \in \mathbb{R}^2$ has a weight $w$ and a bias
# $b$, and
# $\ell_n(\boldsymbol{\theta}) = \frac{1}{2} (f_{\boldsymbol{\theta}}(x_n) -
# y_n)^2 + \frac{\lambda}{2} \lVert \boldsymbol{\theta} \rVert^2$ is the square
# loss with the regularization. This example has two advantages. First, there are
# only two parameters, so we can plot everything in parameter space. Second, we
# know the minimizer of the loss exactly, which allows us to verify our results.
# With the feature matrix $\mathbf{\Phi} \in \mathbb{R}^{N \times 2}$ whose rows
# are $(x_n, 1)$, the targets $\mathbf{y} \in \mathbb{R}^N$, and the diagonal
# matrix $\mathbf{C}(\epsilon)$ that contains the weights of the data points
# ($\frac{1}{N} + \epsilon$ in the group, $\frac{1}{N}$ otherwise), the loss is
# $$
# \mathcal{L}(\boldsymbol{\theta}, \epsilon)
# = \frac{1}{2}
# (\mathbf{\Phi} \boldsymbol{\theta} - \mathbf{y})^\top
# \mathbf{C}(\epsilon)
# (\mathbf{\Phi} \boldsymbol{\theta} - \mathbf{y})
# + (1 + \epsilon G) \frac{\lambda}{2} \lVert \boldsymbol{\theta} \rVert^2\,.
# $$
# Setting its gradient to zero gives the minimizer
# $$
# \boldsymbol{\theta}^\star(\epsilon)
# = \left(
# \mathbf{\Phi}^\top \mathbf{C}(\epsilon) \mathbf{\Phi}
# + (1 + \epsilon G) \lambda \mathbf{I}
# \right)^{-1}
# \mathbf{\Phi}^\top \mathbf{C}(\epsilon) \mathbf{y}\,.
# $$
#
# Let's set up a synthetic data set. The data points scatter around a line. The
# three data points of the group sit at the left end, above the line:

N = 10  # number of training data points
GROUP = [0, 1, 2]  # indices of the data points we re-weight
G = len(GROUP)  # number of data points in the group
LAMBDA = 0.1  # strength of the L2 regularization
EPS_REMOVE = -1 / N  # the perturbation that removes the group

x = 2 * rand(N, dtype=DTYPE) - 1
y = 1.5 * x + 0.5 + 0.2 * randn(N, dtype=DTYPE)
# move the group to the left end, above the line
x[GROUP] = tensor([-1.0, -0.9, -0.8], dtype=DTYPE)
y[GROUP] = tensor([-0.5, -0.4, -0.3], dtype=DTYPE)

Phi = stack([x, ones_like(x)], dim=1)  # feature matrix, has shape [N, 2]
IN_GROUP = isin(arange(N), tensor(GROUP)).to(DTYPE)  # one in the group, zero else


def loss(theta: Tensor, eps: Tensor) -> Tensor:
    """Evaluate the training loss with a re-weighted group of data points.

    Args:
        theta: The parameters (weight and bias). Has shape `[2]`.
        eps: The perturbation that re-weights the group. A scalar tensor.

    Returns:
        The perturbed training loss. A scalar tensor.
    """
    weights = 1 / N + eps * IN_GROUP
    # per-datum losses, which include the regularization
    per_datum = (Phi @ theta - y) ** 2 / 2 + LAMBDA / 2 * (theta**2).sum()
    return (weights * per_datum).sum()


def theta_star(eps: Tensor) -> Tensor:
    """Compute the minimizer of the perturbed training loss in closed form.

    Args:
        eps: The perturbation that re-weights the group. A scalar tensor.

    Returns:
        The parameters that minimize the perturbed training loss. Has shape `[2]`.
    """
    weights = 1 / N + eps * IN_GROUP
    reg = (1 + eps * G) * LAMBDA * eye(2, dtype=DTYPE)
    return solve(Phi.T @ (weights.unsqueeze(1) * Phi) + reg, Phi.T @ (weights * y))


# %%
#
# Let's look at how removing the group changes the model. The animation
# down-weights the group from $\epsilon = 0$ to $\epsilon = -\frac{1}{N}$ and shows
# the model that minimizes the loss for the current $\epsilon$. The left panel
# shows this model as a line in data space, next to the unperturbed model in black.
# The data points of the group fade with their weight $\frac{1}{N} + \epsilon$. The
# right panel shows the model as a point in parameter space, on top of the level
# sets of the unperturbed loss $\mathcal{L}(\boldsymbol{\theta}, 0)$. The color
# encodes $\epsilon$:

eps0 = tensor(0.0, dtype=DTYPE)  # the unperturbed pipeline

# unperturbed loss on a grid in parameter space
ws = linspace(0.98, 1.28, 50, dtype=DTYPE)  # values of the weight
bs = linspace(0.4, 0.46, 50, dtype=DTYPE)  # values of the bias
grid = stack(meshgrid(ws, bs, indexing="xy"), dim=-1)
losses = vmap(vmap(lambda theta: loss(theta, eps0)))(grid)

# exact minimizers while we down-weight the group until it is removed
eps_path = linspace(0, EPS_REMOVE, 401, dtype=DTYPE)
theta_path = stack([theta_star(eps) for eps in eps_path])

# color code of ε: plasma without its yellow end, which is hard to see on white
CMAP = ListedColormap(plt.get_cmap("plasma_r")(linspace(0.3, 1, 256)))
EPS_COLORS = {"cmap": CMAP, "vmin": EPS_REMOVE, "vmax": 0}
xs = tensor([-1.1, 1.1], dtype=DTYPE)

with plt.rc_context(bundles.neurips2024(usetex=USETEX)):
    fig, (ax_data, ax_param) = plt.subplots(ncols=2, dpi=150)
    ax_data.set_xlabel("$x$")
    ax_data.set_ylabel("$y$")
    ax_param.set_xlabel("Weight $w$")
    ax_param.set_ylabel("Bias $b$")

    rest = IN_GROUP == 0  # the data points outside the group
    ax_data.plot(x[rest], y[rest], "o", color="gray", label="Other training data")
    w, b = theta_path[0]
    ax_data.plot(xs, w * xs + b, color="black", label="Unperturbed model")
    ax_param.contour(ws, bs, losses, levels=20, colors="lightgray", zorder=0)
    ax_param.plot(w, b, "s", color="black")

    # these change during the animation
    (group,) = ax_data.plot(x[GROUP], y[GROUP], "o", color="C3", label="Group")
    (model,) = ax_data.plot([], [])
    text = ax_data.text(0.05, 0.95, "", transform=ax_data.transAxes, va="top")
    trail = ax_param.scatter([], [], c=[], s=4, **EPS_COLORS)

    fig.colorbar(trail, ax=ax_param, label=r"Perturbation $\epsilon$")
    fig.legend(loc="outside upper center", ncols=3)


def update(frame: int) -> None:
    """Draw the model that minimizes the loss for one perturbation.

    Args:
        frame: Index of the perturbation in `eps_path`.
    """
    eps, (w, b) = eps_path[frame], theta_path[frame]
    color = trail.to_rgba(eps)
    model.set_data(xs, w * xs + b)
    model.set_color(color)
    text.set_text(rf"Model for $\epsilon = {eps:.3f}$")
    text.set_color(color)
    trail.set_offsets(theta_path[: frame + 1])
    trail.set_array(eps_path[: frame + 1])
    # the group fades with its weight 1/N + ε, but stays faintly visible
    group.set_alpha(max(float(1 + N * eps), 0.1))


animation = FuncAnimation(fig, update, frames=range(0, len(eps_path), 20))

# %%
#
# ## Training
#
# We train with gradient descent. Starting from $\boldsymbol{\theta}^{(0)} =
# \mathbf{0}$, each step updates the parameters with learning rate $\eta$,
# $$
# \boldsymbol{\theta}^{(s+1)}
# = \boldsymbol{\theta}^{(s)} - \eta \nabla_{\boldsymbol{\theta}}
# \mathcal{L}(\boldsymbol{\theta}^{(s)}, \epsilon)\,.
# $$
# The superscript in parentheses counts the training steps, while the subscript of
# a Taylor coefficient is its order. We write the update by hand to keep the example
# minimal. Taylor mode also works through PyTorch's functional optimizers, such as
# `torch.optim.sgd.sgd` and `torch.optim.adam.adam`. The training function repeats
# this step and maps the perturbation to the trained parameters:

STEPS = 100  # number of gradient descent steps
LR = 1.0  # learning rate


def step(theta: Tensor, eps: Tensor) -> Tensor:
    """Perform one gradient descent step on the perturbed training loss.

    Args:
        theta: The current parameters. Has shape `[2]`.
        eps: The perturbation that re-weights the group. A scalar tensor.

    Returns:
        The updated parameters. Has shape `[2]`.
    """
    return theta - LR * grad(loss)(theta, eps)


def train(eps: Tensor) -> Tensor:
    """Minimize the perturbed training loss with gradient descent.

    Args:
        eps: The perturbation that re-weights the group. A scalar tensor.

    Returns:
        The trained parameters. Has shape `[2]`.
    """
    theta = zeros(2, dtype=DTYPE)
    for _ in range(STEPS):
        theta = step(theta, eps)
    return theta


# %%
#
# With this learning rate and number of steps, gradient descent converges, so we can
# treat the trained parameters as the minimizer $\boldsymbol{\theta}^\star(\epsilon)$.
# Let's verify this for the unperturbed pipeline:

if train(eps0).allclose(theta_star(eps0)):
    print("Trained parameters match the exact minimizer!")
else:
    raise ValueError(f"{train(eps0)} does not match {theta_star(eps0)}!")

# %%
#
# ## Taylor Expansion of the Trained Parameters
#
# Now we can compute the Taylor coefficients of the trained parameters. We take the
# jet of the training function and evaluate it on the jet $(0, 1, 0, \dots)$ of the
# perturbation:

K = 4  # highest order of the Taylor expansion

train_jet = jet(train, (eps0,))

# Taylor coefficients (ε₀, ε₁, ..., ε_K) = (0, 1, 0, ..., 0) of the curve ε(t) = t.
# `None` stands for a coefficient that is zero.
eps_jet = (eps0, ones_like(eps0), *(K - 1) * [None])

# Taylor coefficients (θ₀, θ₁, ..., θ_K) of the trained parameters
theta_jet = train_jet(eps_jet)

for k, theta_k in enumerate(theta_jet):
    print(f"θ_{k} = {theta_k}")

# %%
#
# With the Taylor coefficients, we can approximate the trained parameters for
# other values of $\epsilon$ without training again. An expansion of order $k$ uses
# the coefficients $\boldsymbol{\theta}_0, \dots, \boldsymbol{\theta}_k$:


def taylor(coefficients: tuple[Tensor, ...], eps: Tensor) -> Tensor:
    """Evaluate a Taylor expansion around zero.

    Args:
        coefficients: The Taylor coefficients, starting with order zero.
        eps: The point at which to evaluate the expansion, or a tensor of points.

    Returns:
        The value of the Taylor expansion at `eps`.
    """
    return sum(c * eps**k / factorial(k) for k, c in enumerate(coefficients))


# %%
#
# Let's look at them in parameter space. We follow the exact minimizer and its
# Taylor approximations while we down-weight the group from $\epsilon = 0$ to
# $\epsilon = -\frac{1}{N}$. Like in the animation, the color encodes $\epsilon$ and
# the level sets show the unperturbed loss $\mathcal{L}(\boldsymbol{\theta}, 0)$:

with plt.rc_context(bundles.neurips2024(usetex=USETEX)):
    fig, ax = plt.subplots(dpi=150)
    ax.set_xlabel("Weight $w$")
    ax.set_ylabel("Bias $b$")

    # level sets of the unperturbed loss, on the same grid as in the animation
    ax.contour(ws, bs, losses, levels=20, colors="lightgray", zorder=0)
    # same ticks and limits as in the animation
    ax.set_xticks(ax_param.get_xticks())
    ax.set_xlim(ax_param.get_xlim())
    ax.set_yticks(ax_param.get_yticks())
    ax.set_ylim(ax_param.get_ylim())
    ax.plot(*theta_path[0], "s", color="black")

    # exact parameter response and its Taylor approximations
    paths = {"Exact": theta_path}
    for k in range(1, K + 1):
        approx = [taylor(theta_jet[: k + 1], eps) for eps in eps_path]
        paths[f"Order {k}"] = stack(approx)

    for label, path in paths.items():
        colored = ax.scatter(*path.T, c=eps_path, s=4, **EPS_COLORS)
        # mark and name the parameters without the group
        marker = "*" if label == "Exact" else "o"
        ax.plot(*path[-1], marker, color=colored.to_rgba(EPS_REMOVE))
        ax.annotate(label, path[-1], xytext=(5, 0), textcoords="offset points")

    fig.colorbar(colored, label=r"Perturbation $\epsilon$")

# %%
#
# The parameter response is a curve and the first-order approximation moves along
# the tangent of this curve at $\epsilon = 0$. It leaves the curve and does not go
# far enough. Each additional order brings the approximation closer to the exact
# result. Removing the whole group is a large perturbation, and even the
# fourth-order approximation does not reach the exact result.

# %%
#
# ## From Parameters to the Loss
#
# Often, we are not interested in the parameters themselves, but in a quantity
# that depends on them. One example is the loss on test data that the model has
# not seen during training,
# $$
# \mathcal{L}_\text{test}(\boldsymbol{\theta}^\star(\epsilon))
# = \mathcal{L}\_{\text{test},0} + \mathcal{L}\_{\text{test},1} \epsilon
# + \frac{1}{2} \mathcal{L}\_{\text{test},2} \epsilon^2 + \ldots
# $$
# To obtain its Taylor coefficients $\mathcal{L}_{\text{test},k}$, we simply
# evaluate the test loss after training, and take the jet of the composition. Taylor
# mode then propagates the coefficients of the perturbation through training into
# the parameters, and from there into the test loss. The first-order coefficient
# $\mathcal{L}_{\text{test},1}$ is the sensitivity of the test loss to re-weighting
# the group. Influence functions use this derivative to measure the effect of
# training data on the test loss.
#
# Let's draw test data from the same line as the training data:

N_TEST = 50

x_test = 2 * rand(N_TEST, dtype=DTYPE) - 1
y_test = 1.5 * x_test + 0.5 + 0.2 * randn(N_TEST, dtype=DTYPE)
Phi_test = stack([x_test, ones_like(x_test)], dim=1)


def test_loss(theta: Tensor) -> Tensor:
    """Evaluate the loss on the test data.

    Args:
        theta: The parameters (weight and bias). Has shape `[2]`.

    Returns:
        The mean square loss on the test data. A scalar tensor.
    """
    return ((Phi_test @ theta - y_test) ** 2).mean() / 2


def train_and_test(eps: Tensor) -> Tensor:
    """Train on the perturbed training loss, then evaluate the test loss.

    Args:
        eps: The perturbation that re-weights the group. A scalar tensor.

    Returns:
        The test loss of the trained parameters. A scalar tensor.
    """
    return test_loss(train(eps))


# Taylor coefficients of the test loss, from order zero to K
loss_jet = jet(train_and_test, (eps0,))(eps_jet)

for k, loss_k in enumerate(loss_jet):
    print(f"L_test,{k} = {loss_k:.4f}")

# %%
#
# The first-order coefficient is positive. Up-weighting the group increases the
# test loss, and down-weighting it decreases the test loss.
#
# Finally, let's compare the Taylor approximations of different order with the
# exact test loss, which we obtain from the exact minimizer. The right panel shows
# the relative error of each approximation:

epsilons = linspace(EPS_REMOVE, -EPS_REMOVE, 100, dtype=DTYPE)
exact_losses = stack([test_loss(theta_star(eps)) for eps in epsilons])

with plt.rc_context(bundles.neurips2024(usetex=USETEX)):
    fig, (ax, ax_error) = plt.subplots(ncols=2, dpi=150)
    ax.set_ylabel("Test loss")
    ax_error.set_ylabel("Relative error of the test loss")
    ax_error.set_yscale("log")

    for axis in (ax, ax_error):
        axis.set_xlabel(r"Perturbation $\epsilon$")
        # name the two directions of the perturbation above the panel
        axis.axvline(0, color="lightgray", zorder=0)
        top = axis.secondary_xaxis("top")
        middles = [EPS_REMOVE / 2, -EPS_REMOVE / 2]
        top.set_xticks(middles, ["Down-weighting", "Up-weighting"])
        top.tick_params(length=0)

    ax.plot(epsilons, exact_losses, color="black", label="Exact")
    for k in range(1, K + 1):
        approx_losses = taylor(loss_jet[: k + 1], epsilons)
        kwargs = {"color": f"C{k - 1}", "linestyle": "--"}
        ax.plot(epsilons, approx_losses, label=f"Order {k}", **kwargs)
        errors = (approx_losses - exact_losses).abs() / exact_losses
        ax_error.plot(epsilons, errors, **kwargs)

    ax_error.set_ylim(bottom=1e-6)  # the errors vanish at ε = 0

    fig.legend(loc="outside upper center", ncols=K + 1)

# %%
#
# Close to the unperturbed pipeline ($\epsilon \approx 0$), all approximations
# agree with the exact test loss. Further away, the order of the Taylor expansion
# matters and higher orders follow the exact curve over a larger range of
# $\epsilon$. The right panel shows that each additional order reduces the error for
# every $\epsilon \neq 0$. E.g. when training without the group ($\epsilon =
# -\frac{1}{N}$), the relative error of the test loss predicted via Taylor mode is
# about 15 % for the first-order and below 1 % for the fourth-order approximation.

# %%
#
# ## Advanced Topics
#
# The sections above cover the main idea. The following ones show how to scale it to
# longer training runs and to other optimizers, and how it relates to the implicit
# function theorem.
#
# ### Tracing a Single Training Step
#
# So far, we took the jet of the entire training loop. To do so, `jet` traces the
# function it is given into a graph of operations. For the training function, this
# graph contains every training step. Let's count its operations:


def num_ops(f: Callable[..., Tensor], mock_args: tuple[Tensor, ...]) -> int:
    """Count the operations in the trace of a function.

    Args:
        f: The function to trace.
        mock_args: Example arguments of `f`, used for tracing.

    Returns:
        The number of operations in the traced graph.
    """
    graph, _ = capture_graph(f, mock_args)
    return sum(node.op == "call_function" for node in graph.graph.nodes)


ops_train = num_ops(train, (eps0,))
print(f"Operations in the trace of the training loop: {ops_train}")

# %%
#
# Tracing the entire loop has three drawbacks:
#
# 1. The trace grows with the number of training steps.
# 2. We must fix the number of training steps in advance.
# 3. The trace contains all data that the loop reads. This is fine here, because
#    every step uses the full training set. With mini-batches however, the batch of
#    every step would be stored in the trace, and we could not train on other
#    batches without tracing again.
#
# We can avoid all of these problems, because jets compose: the output jet of one
# function is a valid input jet of the next. So instead of taking the jet of the
# whole training loop, we can compute the jet of a single training step and then
# execute it in a for-loop, which will give the same result. With mini-batches, the
# step also takes the batch as an argument, whose coefficients are all `None`. The
# jet of the function `step` from above maps the jets of the current parameters and
# the perturbation to the jet of the updated parameters:

theta_init = zeros(2, dtype=DTYPE)  # the parameters before training
step_jet = jet(step, (theta_init, eps0))

ops_step = num_ops(step, (theta_init, eps0))
print(f"Operations in the trace of one training step: {ops_step}")
print(f"Multiplied by the number of training steps: {STEPS * ops_step}")
print(f"Operations in the trace of the training loop: {ops_train}")

# %%
#
# The trace of the training loop is as large as the traces of all its steps
# together. Its one additional operation creates the initial parameters. The trace
# of a single step is smaller by a factor of the number of training steps, and it
# does not change if we train for longer. Now we call the jet of the step in a
# normal Python loop:

# The initial parameters do not depend on ε, so their higher coefficients are zero
theta_step_jet = (theta_init, *K * [None])

for _ in range(STEPS):
    theta_step_jet = step_jet(theta_step_jet, eps_jet)

# %%
#
# The result is the same as with the jet of the entire loop:

if all(a.allclose(b) for a, b in zip(theta_step_jet, theta_jet)):
    print("Taylor coefficients match the jet of the entire training loop!")
else:
    raise ValueError(f"{theta_step_jet} does not match {theta_jet}!")

# %%
#
# ### Optimizers with State
#
# Many optimizers keep a state between training steps, e.g. the momentum buffer of
# SGD or the moment estimates of Adam. This state depends on the perturbation, just
# like the parameters do. So we need to treat them in the same way: a step maps both
# the state and parameters to the updated state and parameters, and their jets
# travel through the loop together. Let's look at gradient descent with momentum
# $\mu$ and a buffer $\mathbf{m}$ that starts at $\mathbf{m}^{(0)} = \mathbf{0}$,
# $$
# \mathbf{m}^{(s+1)}
# = \mu \mathbf{m}^{(s)} + \nabla_{\boldsymbol{\theta}}
# \mathcal{L}(\boldsymbol{\theta}^{(s)}, \epsilon)\,,
# \qquad
# \boldsymbol{\theta}^{(s+1)}
# = \boldsymbol{\theta}^{(s)} - \eta \mathbf{m}^{(s+1)}\,.
# $$

MOMENTUM = 0.5


def momentum_step(theta: Tensor, buffer: Tensor, eps: Tensor) -> tuple[Tensor, Tensor]:
    """Perform one step of gradient descent with momentum on the perturbed loss.

    Args:
        theta: The current parameters. Has shape `[2]`.
        buffer: The current momentum buffer. Has shape `[2]`.
        eps: The perturbation that re-weights the group. A scalar tensor.

    Returns:
        The updated parameters and the updated momentum buffer.
    """
    buffer = MOMENTUM * buffer + grad(loss)(theta, eps)
    return theta - LR * buffer, buffer


momentum_step_jet = jet(momentum_step, (theta_init, zeros_like(theta_init), eps0))

# The initial parameters and the initial buffer do not depend on ε
theta_momentum_jet = (theta_init, *K * [None])
buffer_jet = (zeros_like(theta_init), *K * [None])

for _ in range(STEPS):
    theta_momentum_jet, buffer_jet = momentum_step_jet(
        theta_momentum_jet, buffer_jet, eps_jet
    )

# %%
#
# Momentum takes a different path through parameter space, but it converges to the
# same minimizer $\boldsymbol{\theta}^\star(\epsilon)$. The Taylor coefficients of
# the trained parameters are therefore the same as for gradient descent:

if all(a.allclose(b) for a, b in zip(theta_momentum_jet, theta_jet)):
    print("Taylor coefficients match those of gradient descent!")
else:
    raise ValueError(f"{theta_momentum_jet} does not match {theta_jet}!")

# %%
#
# The same holds for the buffers of a neural network, e.g. the running mean and
# variance of batch normalization in training mode. The training step takes them as
# an argument and returns their updated values, and their jets travel through the
# loop next to the jets of the parameters. The documentation of [`jet`][jet.jet]
# has an example.

# %%
#
# ### Connection to the Implicit Function Theorem
#
# Influence functions obtain the first-order coefficient $\boldsymbol{\theta}_1$
# without differentiating through training. They use that training is minimizing a
# function, and that the gradient vanishes at the minimizer:
# $$
# \nabla\_{\boldsymbol{\theta}}
# \mathcal{L}(\boldsymbol{\theta}^\star(\epsilon), \epsilon) = \mathbf{0}\,.
# $$
# We differentiate this stationarity condition w.r.t. $\epsilon$. The gradient
# depends on $\epsilon$ in two ways, through the minimizer and directly, so the
# chain rule gives two terms,
# $$
# \nabla^2\_{\boldsymbol{\theta}}
# \mathcal{L}(\boldsymbol{\theta}^\star(\epsilon), \epsilon)
# \frac{\mathrm{d} \boldsymbol{\theta}^\star(\epsilon)}{\mathrm{d} \epsilon}
# + \frac{\partial}{\partial \epsilon} \nabla\_{\boldsymbol{\theta}}
# \mathcal{L}(\boldsymbol{\theta}^\star(\epsilon), \epsilon)
# = \mathbf{0}\,.
# $$
# The partial derivative only acts on the second argument of the loss. Now we
# evaluate this equation at $\epsilon = 0$. The minimizer is $\boldsymbol{\theta}_0$
# and its derivative is $\boldsymbol{\theta}_1$, so
# $$
# \mathbf{H} \boldsymbol{\theta}\_1 + \mathbf{g}\_1 = \mathbf{0}
# \qquad \text{with} \qquad
# \mathbf{H}
# = \nabla^2\_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta}\_0, 0)\,,
# \quad
# \mathbf{g}\_1
# = \frac{\partial}{\partial \epsilon} \nabla\_{\boldsymbol{\theta}}
# \mathcal{L}(\boldsymbol{\theta}\_0, \epsilon) \Big\rvert\_{\epsilon = 0}\,.
# $$
# $\mathbf{H}$ is the Hessian of the loss, and $\mathbf{g}_1$ is the derivative of
# its gradient w.r.t. the perturbation. Solving for the first-order coefficient
# gives $\boldsymbol{\theta}_1 = - \mathbf{H}^{-1} \mathbf{g}_1$. This formula
# follows from the implicit function theorem
# ([Krantz & Parks, 2002](https://doi.org/10.1007/978-1-4612-0059-8)). It relies on
# three assumptions:
#
# 1. The loss is twice continuously differentiable.
# 2. Training has converged, so the gradient at the trained parameters is zero.
# 3. The Hessian $\mathbf{H}$ is invertible.
#
# All three hold in our example. And since our loss is strongly convex, its
# minimizer is unique. With our learning rate, training converges to it with and
# without momentum. Let's verify that the formula gives the same first-order
# coefficient as Taylor mode:

theta_0 = train(eps0)  # the trained parameters of the unperturbed pipeline

# Hessian of the loss w.r.t. the parameters, has shape [2, 2]
H = hessian(loss)(theta_0, eps0)
# derivative of the gradient w.r.t. the perturbation, has shape [2]
g_1 = jacrev(grad(loss), argnums=1)(theta_0, eps0)
theta_1_ift = -solve(H, g_1)

if theta_1_ift.allclose(theta_jet[1]):
    print("First-order coefficient matches the implicit function theorem!")
else:
    raise ValueError(f"{theta_1_ift} does not match {theta_jet[1]}!")

# %%
#
# Taylor mode does not need the last two assumptions, because it differentiates the
# training run itself. If training has not converged, or if the loss has many
# minima like for a neural network, the trained parameters depend on the optimizer,
# its initialization, and the number of training steps. The jet then gives the
# Taylor coefficients of exactly this training run. It also gives the higher orders
# in the same way, while the formulas of the implicit function theorem become more
# complicated with every order.
#
# If you want to know more about what changes when we go from linear regression to
# neural networks, where the loss is no longer strongly convex, have a look at
# [Bae et al., 2022](https://arxiv.org/abs/2209.05364). They study what influence
# functions compute in that setting.
