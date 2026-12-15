# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added/New

- An input whose Taylor coefficients are all `None` is a constant. This allows
  integer inputs such as labels, indices and masks
  ([PR](https://github.com/f-dangel/torch-jet/pull/389)).
- The first coefficient of an input jet may be `None` (a symbolic zero), like
  the higher ones
  ([PR](https://github.com/f-dangel/torch-jet/pull/388)).
- New example in the documentation that differentiates through training. It
  shows how re-weighting a group of training data changes the trained parameters
  and the test loss. Its advanced topics are the jet of a single training step,
  optimizers with state, and the connection to the implicit function theorem
  ([PR](https://github.com/f-dangel/torch-jet/pull/386),
  [PR](https://github.com/f-dangel/torch-jet/pull/392)).
- Batch norm:
  - In training mode without running statistics (`track_running_stats=False`)
    ([PR](https://github.com/f-dangel/torch-jet/pull/169),
    [PR](https://github.com/f-dangel/torch-jet/pull/374)).
  - In training mode with running statistics, if the model's buffers are passed
    in and returned (`torch.func.functional_call`). The new statistics are part
    of the jet. The docstring of `jet` has an example
    ([PR](https://github.com/f-dangel/torch-jet/pull/363),
    [PR](https://github.com/f-dangel/torch-jet/pull/382)).
  - In eval mode with running statistics that are jets, e.g. the ones that a
    training step returns
    ([PR](https://github.com/f-dangel/torch-jet/pull/370)).
- The `add` and `sub` rules take `alpha` (`x.add(y, alpha=a)` computes
  `x + a * y`)
  ([PR](https://github.com/f-dangel/torch-jet/pull/342)).
- Rule for `detach`
  ([PR](https://github.com/f-dangel/torch-jet/pull/354)).
- Add a rule for `aten.sqrt.default`
  ([PR](https://github.com/f-dangel/torch-jet/pull/344)).
- Add a rule for `lerp` (`aten.lerp.Scalar` and `aten.lerp.Tensor`)
  ([PR](https://github.com/f-dangel/torch-jet/pull/345)).
- Add a rule for `aten.addcdiv.default`
  ([PR](https://github.com/f-dangel/torch-jet/pull/346)).
- Add rules for the comparisons `eq`, `ne`, `lt`, `le`, `gt` and `ge` of a jet
  with a tensor or a number
  ([PR](https://github.com/f-dangel/torch-jet/pull/355)).
- Add a rule for `aten.maximum.default`
  ([PR](https://github.com/f-dangel/torch-jet/pull/348),
  [PR](https://github.com/f-dangel/torch-jet/pull/357)).
- Add rules for the `_foreach_*` ops that PyTorch's functional SGD, Adam and
  AdamW kernels use with `foreach=True`
  ([PR](https://github.com/f-dangel/torch-jet/pull/350),
  [PR](https://github.com/f-dangel/torch-jet/pull/352)).
- Add a rule for `item()` (`aten._local_scalar_dense.default`)
  ([PR](https://github.com/f-dangel/torch-jet/pull/356)).
- Add rules for `aten.mv.default` (matrix-vector product) and
  `aten.dot.default` (dot product of two vectors)
  ([PR](https://github.com/f-dangel/torch-jet/pull/358)).

### Fixed/Removed

- `jet`, `laplacian`, `bilaplacian`, `capture_graph` and `freeze` raise an
  error if they are called inside a `torch.func` transform such as `grad` or
  `vmap`, or inside a function that one of them traces. The result could be
  wrong without an error, e.g. a zero gradient. Build them outside and call the
  result inside
  ([PR](https://github.com/f-dangel/torch-jet/pull/391)).
- Fix an `AttributeError` in jets of some functions that use `x**0`, and `nan`
  coefficients for ops that are singular at a constant, e.g.
  `sqrt(zeros_like(x))`
  ([PR](https://github.com/f-dangel/torch-jet/pull/387)).
- A jet raises an error if one of its rules returns a Taylor coefficient of the
  wrong shape. Such a bug in a rule could give a wrong result without an error
  ([PR](https://github.com/f-dangel/torch-jet/pull/384)).
- `jet`, `capture_graph` and `freeze` raise a clear error for a function that
  needs the value of a tensor that the trace computes, e.g. in `float(t)`, or
  in batch norm in training mode with `momentum=None` and its buffers passed in
  ([PR](https://github.com/f-dangel/torch-jet/pull/364)).
- `jet` raises for a function that writes in place into one of its arguments or
  into a tensor it closes over, e.g. the weight of `Embedding(max_norm=...)`.
  Such a write used to run on every call of the jet, or to raise only there
  ([PR](https://github.com/f-dangel/torch-jet/pull/365)).
- `add` and `sub` with `alpha` and an integer constant as second operand match
  PyTorch: the product of `alpha` and the constant no longer wraps around in the
  constant's dtype
  ([PR](https://github.com/f-dangel/torch-jet/pull/368)).
- Require PyTorch 2.15 or newer. With older versions, `torch.compile` drops the
  `alpha` of an `add` next to a matrix product
  ([pytorch/pytorch#199698](https://github.com/pytorch/pytorch/issues/199698)),
  so a compiled jet could be wrong without an error
  ([PR](https://github.com/f-dangel/torch-jet/pull/375)).
- A jet of a jet of a product works again: the fused `addcmul` that the
  Leibniz rule emits since [PR 318](https://github.com/f-dangel/torch-jet/pull/318)
  has a rule of its own, a composition of `mul` and `add`
  ([PR](https://github.com/f-dangel/torch-jet/pull/324)).
- `jet`, `capture_graph` and `freeze` are correct when the same tensor is
  passed for several mock arguments or coefficients: the trace used to merge
  them into one input, which gave wrong results without an error
  ([PR](https://github.com/f-dangel/torch-jet/pull/340)).
- A jet returns plain `list` and `dict` containers instead of `torch.fx`'s
  immutable ones, so its output can be modified and passed back in as an
  argument
  ([PR](https://github.com/f-dangel/torch-jet/pull/341)).
- `freeze` works on the jet of an Adam step whose step count is an input
  ([PR](https://github.com/f-dangel/torch-jet/pull/353)).
- `common_subexpression_elimination` no longer merges independent random draws
  (two `randn` calls, two dropouts) into one
  ([PR](https://github.com/f-dangel/torch-jet/pull/361)).
- `common_subexpression_elimination` no longer merges operations whose
  constants differ only in type or in the sign of zero (`x + 1` and `x + 1.0`,
  `x * 0.0` and `x * -0.0`)
  ([PR](https://github.com/f-dangel/torch-jet/pull/361)).
- The backward of `relu`, `threshold`, `hardtanh` and `relu6` with a constant
  `grad_output` and a Taylor-expanded input no longer raises in a following
  `zeros_like` or `cat`
  ([PR](https://github.com/f-dangel/torch-jet/pull/372)).

### Internal

- A test takes a jet through one SGD step on a model with batch norm and its
  validation loss in eval mode, with the buffers passed in and out
  ([PR](https://github.com/f-dangel/torch-jet/pull/371)).
- Jets of products such as `matmul` and convolution take fewer operations per
  call from second order on
  ([PR](https://github.com/f-dangel/torch-jet/pull/369)).
- Docs: the parameter vector in the PINN example renders in bold
  ([PR](https://github.com/f-dangel/torch-jet/pull/376)).
- The peak-memory test expects `matmul` to fail on CUDA, where PyTorch takes
  workspace memory for a matrix product since 2.15
  ([PR](https://github.com/f-dangel/torch-jet/pull/378)).
- Jets of `add` and `sub` with `alpha` take fewer operations per call
  ([PR](https://github.com/f-dangel/torch-jet/pull/368)).
- A jet through exact `gelu` runs fewer operations per call, and its primal is
  exactly `gelu(x)`
  ([PR](https://github.com/f-dangel/torch-jet/pull/367)).
- Jets of `relu`, `threshold`, `hardtanh` and `relu6` take fewer operations per
  call
  ([PR](https://github.com/f-dangel/torch-jet/pull/373)).
- An eager jet in standard mode has less overhead per linear op
  ([PR](https://github.com/f-dangel/torch-jet/pull/366)).
- The test oracle substitutes `batch_norm` without running statistics by its
  definition, since the fused op has no valid third derivative in training mode
  ([PR](https://github.com/f-dangel/torch-jet/pull/360)).
- Docs: types and PyTorch objects on the API page link to the PyTorch and
  Python documentation
  ([PR](https://github.com/f-dangel/torch-jet/pull/362)).
- Docs: fix rendering glitches on the API page and in the examples
  ([PR](https://github.com/f-dangel/torch-jet/pull/359)).
- A test takes a jet through one SGD or Adam step at a time, with the optimizer
  state passed in and out
  ([PR](https://github.com/f-dangel/torch-jet/pull/352)).
- Tests take jets through a training loop with PyTorch's functional Adam and
  AdamW kernels `torch.optim.adam.adam` and `torch.optim.adamw.adamw` (weight
  decay, maximize)
  ([PR](https://github.com/f-dangel/torch-jet/pull/347)).
- Tests take jets through a training loop with PyTorch's functional SGD kernel
  `torch.optim.sgd.sgd` (momentum, dampening, weight decay, Nesterov,
  maximize; momentum buffers that start at zero or at `None`)
  ([PR](https://github.com/f-dangel/torch-jet/pull/343)).
- Comments and docstrings that no longer matched the code are corrected
  ([PR](https://github.com/f-dangel/torch-jet/pull/339)).
- The primitive tests draw the primals of their jet operands with one
  `rand_jet_args` helper instead of five hand-written copies, an unused test
  helper is gone, and the validation tests' `_ones_args`, which builds zeros,
  is called `_zero_jet`
  ([PR](https://github.com/f-dangel/torch-jet/pull/338)).
- `generate_multi_indices` is a two-argument recursion, the Bi-Laplacian
  computes the weights of its three direction sets once instead of on every
  call, and the reverse-mode reference `_rev_jet` builds its Taylor path
  without intermediate lists
  ([PR](https://github.com/f-dangel/torch-jet/pull/336)).
- The interpreter looks for jets among keyword arguments too, so an op without
  a rule that receives a jet by keyword raises the "No jet rule" error instead
  of a type error from PyTorch. Constant and jet outputs share one code path
  when they are turned into plain tuples, and one pass over the traced graph
  replaces in-place ops and `view`
  ([PR](https://github.com/f-dangel/torch-jet/pull/335)).
- Rules read the primal of a jet-or-constant operand through one `_primal`
  helper. The convolution bias is reshaped by the `reshape` rule and batch
  norm builds its channel view inline, which removes two single-caller
  helpers; `gelu` rejects an unknown `approximate` before it builds anything
  ([PR](https://github.com/f-dangel/torch-jet/pull/337)).
- Layer norm with Taylor-expanded weight and bias holds one coefficient-sized
  temporary tensor less per order: it scales and shifts through the fused
  `addcmul` rule, on one code path with batch norm
  ([PR](https://github.com/f-dangel/torch-jet/pull/333)).
- `test_div_self_is_exact` passes on CUDA again: it only requires the
  composition `x * x**-1` to be inexact, as its roundoff there fell below the
  former lower bound
  ([PR](https://github.com/f-dangel/torch-jet/pull/334)).
- `addcmul` of three jets, and with it the affine part of batch norm with
  Taylor-expanded parameters, holds one coefficient-sized temporary tensor
  less per order: the summand starts each Leibniz sum, so the product's jet
  never exists on its own
  ([PR](https://github.com/f-dangel/torch-jet/pull/332),
  [PR](https://github.com/f-dangel/torch-jet/pull/383)).
- A collapsed matrix product whose matrix is shared by all directions holds
  one direction-sized temporary tensor less: the product joins the running
  sum in one out-of-place `addmm`
  ([PR](https://github.com/f-dangel/torch-jet/pull/331)).
- Elementwise rules hold one temporary tensor less per Faà di Bruno term: a
  partition's product joins the running sum, scaled by the outer derivative,
  in one out-of-place `addcmul`, and the product-free single-block term joins
  last
  ([PR](https://github.com/f-dangel/torch-jet/pull/322)).
- The peak-memory tests share one `assert_peak_memory` helper and case table,
  measure with the device's allocator, which also sees the copies a kernel
  makes of its operands, and assert the exact peak for every mode and order
  ([PR](https://github.com/f-dangel/torch-jet/pull/315),
  [PR](https://github.com/f-dangel/torch-jet/pull/325),
  [PR](https://github.com/f-dangel/torch-jet/pull/327),
  [PR](https://github.com/f-dangel/torch-jet/pull/329)).
- Collapsed-mode division holds two direction-sized temporary tensors less:
  the binomial factor scales the reduced term after its sum over the
  directions, and an unreduced term joins the running sum in one `addcmul`
  ([PR](https://github.com/f-dangel/torch-jet/pull/319),
  [PR](https://github.com/f-dangel/torch-jet/pull/326)).
- Elementwise products hold one temporary tensor less per Leibniz term: a
  product joins the running sum in one out-of-place `addcmul` instead of
  being formed first
  ([PR](https://github.com/f-dangel/torch-jet/pull/318)).
- The eval-mode batch norm rule holds fewer temporary tensors: it scales the
  activation jet once, by the weight folded into the per-channel scale,
  instead of twice
  ([PR](https://github.com/f-dangel/torch-jet/pull/316)).
- Collapsed-mode products hold one direction-sized temporary tensor less:
  the Leibniz rule scales a term by its binomial factor after, not before,
  summing it over the directions
  ([PR](https://github.com/f-dangel/torch-jet/pull/317)).
- Test the improved memory consumption of the streamed `log_softmax` rule
  ([PR](https://github.com/f-dangel/torch-jet/pull/313)).
- The `log_softmax` rule streams the exp jet through its row sums, so it
  holds no more than its output jet
  ([PR](https://github.com/f-dangel/torch-jet/pull/311)).
- Elementwise rules hold fewer temporary tensors
  ([PR](https://github.com/f-dangel/torch-jet/pull/312)).
- `_apply_linear` takes an optional primal, replacing `_apply_linear_coeffs`
  ([PR](https://github.com/f-dangel/torch-jet/pull/314)).

## [1.1.0] - 2026-11-03

Jets now run on torchvision's CNNs and on transformers, and are composable with
`vmap`, `grad`, `vjp`, `jvp`, and `torch.compile` (via `jet.freeze`). A Taylor
coefficient known to be zero can be passed as `None`, which `laplacian` and
`bilaplacian` use for efficiency.

### Added/New

- Support jets of gradients (Taylor mode through a function that calls
  `torch.func.grad` or `torch.func.vjp`) by adding jet rules for the ATen ops
  autograd's backward pass emits:
  - `aten.convolution_backward.default`, the backward of `convolution`
    ([PR](https://github.com/f-dangel/torch-jet/pull/261)).
  - `aten.copy.default` and `aten.as_strided_scatter.default`, the backward of
    `as_strided` (linear in the copied source, jointly linear in the tensor
    being written and the source)
    ([PR](https://github.com/f-dangel/torch-jet/pull/271)); like `as_strided`,
    `as_strided_scatter` gives correct values for coefficients laid out
    differently from the primal
    ([PR](https://github.com/f-dangel/torch-jet/pull/285)).
  - `aten.index_put.default`, which with `new_zeros`
    ([PR](https://github.com/f-dangel/torch-jet/pull/279)) forms the backward
    of fancy indexing `x[idx]` (jointly linear in the tensor being written and
    the values) ([PR](https://github.com/f-dangel/torch-jet/pull/280)).
  - `aten.avg_pool2d_backward.default`, `aten._adaptive_avg_pool2d_backward.default`,
    `aten.max_pool2d_with_indices_backward.default` and the fused
    `aten.max_pool2d_backward.default` (MPS), the backwards of the pooling ops
    (linear in the incoming gradient; max pooling scatters to the arg-max
    positions of the primal input) ([PR](https://github.com/f-dangel/torch-jet/pull/264)).
  - `aten.sigmoid_backward.default` through its ATen decomposition, which
    needs a new rule for `aten.rsub.Scalar` (`other - alpha * self`)
    ([PR](https://github.com/f-dangel/torch-jet/pull/269)).
  - `aten.mse_loss_backward.default` through its ATen decomposition (one
    product), and `aten.nll_loss_backward.default` as a rule that is linear in
    `grad_output` (the target, class weights, and `total_weight` must be
    constants) ([PR](https://github.com/f-dangel/torch-jet/pull/267)).
  - `aten.embedding_dense_backward.default`, the backward of `embedding`
    (linear in the incoming gradient) ([PR](https://github.com/f-dangel/torch-jet/pull/275)).
  - `aten._softmax_backward_data.default` and
    `aten._log_softmax_backward_data.default`, the backward ops of `softmax`
    and `log_softmax`, through their ATen decomposition; on MPS and CUDA this
    also covers the VJP of `F.scaled_dot_product_attention`, which takes the
    math path there ([PR](https://github.com/f-dangel/torch-jet/pull/265)).
  - `aten.select_backward.default`, `aten.slice_backward.default` and
    `aten.upsample_bilinear2d_backward.default`, the backwards of `select`,
    `slice` and bilinear upsampling (linear in the incoming gradient)
    ([PR](https://github.com/f-dangel/torch-jet/pull/260)).
  - `aten.native_layer_norm_backward.default` and
    `aten.native_batch_norm_backward.default` (eval mode) are traced through
    their ATen decomposition, whose ops all have rules; `jet.tracing.DECOMPOSED`
    lists the backward ops handled this way ([PR](https://github.com/f-dangel/torch-jet/pull/262)).
  - `aten.gelu_backward.default`, the backward of `gelu` (exact and `"tanh"`),
    through the generic rule and new derivative tables: the exact one in
    closed form via Hermite polynomials, the `"tanh"` one by composing
    `tanh`'s table with the cubic inside
    ([PR](https://github.com/f-dangel/torch-jet/pull/258)).
  - `aten.threshold.default` (forward); `aten.threshold_backward.default` now
    supports any threshold through the shared table ([PR](https://github.com/f-dangel/torch-jet/pull/263)).
  - `aten.hardswish_backward.default`, `aten.hardsigmoid_backward.default`,
    `aten.hardtanh_backward.default` and `aten.threshold_backward.default`
    (the backward of `relu`), all through one generic rule that reuses each
    activation's derivative table shifted by one order ([PR](https://github.com/f-dangel/torch-jet/pull/257)).
  - The constants `aten.empty_like.default` and `aten.fill.Scalar`, which
    autograd's backward of `silu` emits ([PR](https://github.com/f-dangel/torch-jet/pull/259)).
  - `aten.tanh_backward.default`, the backward of `tanh` ([PR](https://github.com/f-dangel/torch-jet/pull/255)).
- `aten.ones_like.default`, the constant autograd seeds its backward pass with
  (first step towards jets of gradients) ([PR](https://github.com/f-dangel/torch-jet/pull/251)).
- `jet.freeze(f, args)` traces a function (e.g. a jet function) once for
  fixed arguments and returns a callable on the same pytree, which
  `torch.compile` can handle; the order, direction count, shapes, dtypes,
  and devices are fixed, unlike the plain jet callable
  ([PR](https://github.com/f-dangel/torch-jet/pull/252)).
- Support transformer architectures in Taylor mode (`nn.TransformerEncoder`,
  torchvision's ViT, and Hugging Face's GPT-2, BERT, and LLaMA; see
  `test/test_transformer_encoder.py` and `test/test_huggingface.py`) by adding
  jet rules for the ATen ops they need:
  - Grouped-query attention (`F.scaled_dot_product_attention` with
    `enable_gqa=True`, e.g. LLaMA) ([PR](https://github.com/f-dangel/torch-jet/pull/240)).
  - End-to-end tests on tiny Hugging Face transformers (GPT-2 with and without
    the language model head, BERT; `sdpa` and `eager` attention), built from
    configs with random weights; `transformers` joins the `test` extra
    ([PR](https://github.com/f-dangel/torch-jet/pull/239)).
    - LLaMA (rotary position embeddings, grouped-query attention); a test case
      may carry its own `assert_close` tolerances, since LLaMA runs its RMSNorm
      and eager softmax in float32 whatever the model dtype
      ([PR](https://github.com/f-dangel/torch-jet/pull/241)).
  - `aten.alias.default` (`x[:, 0:]`, the no-op view Hugging Face's language
    model heads use to keep all logits) ([PR](https://github.com/f-dangel/torch-jet/pull/236)).
  - `aten.constant_pad_nd.default` (`F.pad` with `mode="constant"`, including
    cropping via negative padding) ([PR](https://github.com/f-dangel/torch-jet/pull/233)).
  - `aten.mul.Scalar`, the overload decompositions such as the sdpa math path
    call ([PR](https://github.com/f-dangel/torch-jet/pull/232)).
  - End-to-end tests for `nn.TransformerEncoder` (post-norm, pre-norm, GELU)
    and torchvision's `vit_b_16` ([PR](https://github.com/f-dangel/torch-jet/pull/231)).
  - Scaled dot-product attention: `F.scaled_dot_product_attention` with
    default arguments (eval mode, `dropout_p == 0`) ([PR](https://github.com/f-dangel/torch-jet/pull/226)).
    - `aten._safe_softmax.default`, the softmax of the math attention path
      ([PR](https://github.com/f-dangel/torch-jet/pull/228)).
    - Composed sub-rules fall through to the native op on constant inputs, so
      attention with only a jet `value` works
      ([PR](https://github.com/f-dangel/torch-jet/pull/227)).
    - An adapter for the fused MPS op
      ([PR](https://github.com/f-dangel/torch-jet/pull/224)).
    - `attn_mask`, `is_causal`, and `scale`
      ([PR](https://github.com/f-dangel/torch-jet/pull/223)).
  - `aten._fused_rms_norm.default`, the op `torch.nn.RMSNorm` lowers to on
    CUDA/MPS ([PR](https://github.com/f-dangel/torch-jet/pull/214)).
  - `aten.embedding.default`
    ([PR](https://github.com/f-dangel/torch-jet/pull/217)); the `padding_idx` row is a
    constant, like in autograd's gradient, so the Taylor coefficients at its
    positions are zero ([PR](https://github.com/f-dangel/torch-jet/pull/276)).
  - `aten.masked_fill.Scalar` and `aten.masked_fill.Tensor` ([PR](https://github.com/f-dangel/torch-jet/pull/221)).
  - `aten.where.self` ([PR](https://github.com/f-dangel/torch-jet/pull/219));
    with a Python scalar operand, it and `masked_fill` keep a half-precision
    jet's dtype (e.g. the causal mask of `scaled_dot_product_attention` in
    bfloat16)
    ([PR](https://github.com/f-dangel/torch-jet/pull/234)).
  - The view/indexing ops `aten.select.int`, `aten.slice.Tensor`,
    `aten._to_copy.default`, and `aten.index.Tensor` ([PR](https://github.com/f-dangel/torch-jet/pull/218)).
  - `aten._softmax.default` ([PR](https://github.com/f-dangel/torch-jet/pull/215)).
    - Both it and `_log_softmax` honour `half_to_float` (promote to float32
      like the ATen op) ([PR](https://github.com/f-dangel/torch-jet/pull/220)).
  - `aten.bmm.default`, the op batched `matmul` lowers to ([PR](https://github.com/f-dangel/torch-jet/pull/216)).
  - `aten.rsqrt.default` and `aten.add.Scalar` ([PR](https://github.com/f-dangel/torch-jet/pull/211)).
- Support torchvision's CNN architectures in Taylor mode (AlexNet, VGG, ResNet,
  SqueezeNet, DenseNet, GoogLeNet, RegNet, MNASNet, MobileNet V2/V3,
  ShuffleNet V2, EfficientNet, ConvNeXt, and the FCN/DeepLabV3/LRASPP
  segmentation heads; see `test/test_torchvision.py`) by adding jet rules for
  the ATen ops they need:
  - the linear view ops `aten.transpose.int`, `aten.permute.default`,
    `aten.expand.default`, and `aten.clone.default` (`channel_shuffle`)
    ([PR](https://github.com/f-dangel/torch-jet/pull/195)).
  - `aten.hardtanh.default` (incl. `relu6`; MobileNetV2)
    ([PR](https://github.com/f-dangel/torch-jet/pull/196)).
  - End-to-end tests on nine CNNs (AlexNet, VGG11-BN, ResNet18, SqueezeNet,
    DenseNet121, GoogLeNet, RegNet, MNASNet, MobileNetV2) against the nested
    reverse-mode oracle on every device
    ([PR](https://github.com/f-dangel/torch-jet/pull/197)).
  - `aten.cudnn_batch_norm.default`, the overload eval-mode batch norm lowers
    to on CUDA ([PR](https://github.com/f-dangel/torch-jet/pull/198)).
  - `aten.hardsigmoid.default` (MobileNetV3)
    ([PR](https://github.com/f-dangel/torch-jet/pull/200)).
  - `aten.hardswish.default` and `aten.silu.default` (EfficientNet,
    MobileNetV3) ([PR](https://github.com/f-dangel/torch-jet/pull/201)).
  - `aten.split.Tensor`, which `chunk` lowers to (ShuffleNetV2)
    ([PR](https://github.com/f-dangel/torch-jet/pull/202)).
  - `aten.upsample_bilinear2d.default` (`F.interpolate(mode="bilinear")` with
    `size=` or `scale_factor=`, either `align_corners`; FCN, DeepLabV3, LRASPP)
    ([PR](https://github.com/f-dangel/torch-jet/pull/203)).
  - `aten.native_layer_norm.default`, with Taylor-expanded affine parameters
    too (ConvNeXt) ([PR](https://github.com/f-dangel/torch-jet/pull/204)).
  - `aten.erf.default` ([PR](https://github.com/f-dangel/torch-jet/pull/207)).
  - `aten.as_strided.default`, to which the in-place `as_strided_` that
    adaptive average pooling emits on channels_last inputs is mapped (ConvNeXt)
    ([PR](https://github.com/f-dangel/torch-jet/pull/208)); each coefficient is
    copied into the primal's memory layout before it is viewed like the
    primal, so coefficients laid out differently (transposed, expanded) give
    correct values, and a view that reads storage outside the input's elements
    raises `NotImplementedError`
    ([PR](https://github.com/f-dangel/torch-jet/pull/284)).
  - `aten.gelu.default` (exact and `approximate="tanh"`; ConvNeXt)
    ([PR](https://github.com/f-dangel/torch-jet/pull/209)).
  - ConvNeXt-Tiny in the end-to-end tests, completing the list above
    ([PR](https://github.com/f-dangel/torch-jet/pull/212)).

### Fixed/Removed

- The random directions of a randomized Laplacian are drawn on the CPU and
  moved to the device, so every backend sees the same directions for a given
  seed; the Monte-Carlo convergence test passes on MPS, where the device's
  own stream drew a set that did not converge
  ([PR](https://github.com/f-dangel/torch-jet/pull/305)).
- `laplacian` and `bilaplacian` pass their zero Taylor coefficients as stride-0
  views of a scalar instead of dense tensors, so they no longer allocate one
  input-sized buffer (`bilaplacian`: one of shape `(R, *input)` and one of the
  input's shape) per call
  ([PR](https://github.com/f-dangel/torch-jet/pull/282)); the Taylor-mode and
  Laplacian tutorials use the pattern
  ([PR](https://github.com/f-dangel/torch-jet/pull/283)).
- Collapsed Faà di Bruno terms sum the direction dim out of the product of
  inner coefficients *before* multiplying by the outer derivative, so autograd
  saves the summed product instead of the direction-batched one; restores the
  eager differentiable peak memory of the collapsed Laplacian/Bi-Laplacian
  benchmarks to the values measured before the interpreter rewrite
  ([PR](https://github.com/f-dangel/torch-jet/pull/253)).
- `capture_graph` rewrites `aten.view` to `aten.reshape`, so a captured graph
  compiles with inductor even when it lays out a tensor in another stride
  order than the trace assumed (e.g. the key/value cache in GPT-2)
  ([PR](https://github.com/f-dangel/torch-jet/pull/246)).
- `aten.cat.default` in collapsed mode no longer fails on a 1-D empty constant
  operand, which `cat` skips (Hugging Face's empty key/value cache, e.g. GPT-2)
  ([PR](https://github.com/f-dangel/torch-jet/pull/237)).

### Internal

- The transformer-encoder tests run the encoder on its plain path, which a
  jet takes anyway; PyTorch's fused CUDA fast path computes `gelu` with the
  tanh approximation, so the reference disagreed with the jet
  ([PR](https://github.com/f-dangel/torch-jet/pull/307)).
- The attention-substitute tests expect the missing double backward on the
  CPU and on CUDA in `float32`; CUDA in `float64` takes the
  twice-differentiable math path
  ([PR](https://github.com/f-dangel/torch-jet/pull/308)).
- Ruff now ignores the magic trailing comma, so a construct that fits on one line is
  collapsed by `ruff format` and flagged by `make lint` and CI
  ([PR](https://github.com/f-dangel/torch-jet/pull/303)).
- Symbolic zeros: a `JetTuple` coefficient of order two or higher may be
  `None`, a zero known by construction (never inferred from values). Every
  rule skips the terms a `None` would contribute, and the interpreter
  materializes `None` as dense zeros only at the output. In steps:
  - the contract and a test module that feeds every case a symbolic-zero
    tail and compares against dense zeros
    ([PR](https://github.com/f-dangel/torch-jet/pull/296));
  - the linear helpers pass `None` through
    ([PR](https://github.com/f-dangel/torch-jet/pull/297));
  - the Leibniz, Faà di Bruno and division recurrences drop every term with
    a `None` factor and return `None` when all terms vanish
    ([PR](https://github.com/f-dangel/torch-jet/pull/298));
  - the additive rules, `cat`, `where`, `masked_fill`, `embedding`, the
    jointly linear rules and the constant-output rules pass `None` through;
    a constant-output rule returns `None` above order one
    ([PR](https://github.com/f-dangel/torch-jet/pull/299));
  - an input coefficient of order two or higher may be `None` (the validator
    and `freeze` accept it); the collapsed Laplacian and Bi-Laplacian pass
    `None` for their zero input coefficients
    ([PR](https://github.com/f-dangel/torch-jet/pull/300));
  - every rule handles `None`, so the interim opt-in marker and the
    interpreter's materialization before unmarked rules are gone; the test
    covers the backward rules too
    ([PR](https://github.com/f-dangel/torch-jet/pull/301)).
- The interpreter names the derivative order and the number of collapsed
  directions `K` and `R`, like every other module
  ([PR](https://github.com/f-dangel/torch-jet/pull/302)).
- The scaled-dot-product-attention composition is folded into the MPS
  kernel adapter, its only caller since attention traces on the math path
  elsewhere; it calls `jet_mm` and a local `repeat_interleave` rule, so the
  registry drops the `matmul` and `repeat_interleave` entries tracing never
  produces ([PR](https://github.com/f-dangel/torch-jet/pull/295)).
- The `nll_loss_backward` and `where` rules and the bias gradient of the
  convolution backward composition build their constant-or-jet dispatch
  with `_deflinear` instead of spelling it out
  ([PR](https://github.com/f-dangel/torch-jet/pull/294)).
- Build every zero Taylor coefficient through one `_zero_coeff` helper
  (a stride-0 expanded view); `_coeff` resolves an operand's coefficient
  for both `cat` and `_pair_linear`, replacing their per-rule copies, and
  the Laplacian rules use the same helper
  ([PR](https://github.com/f-dangel/torch-jet/pull/293)).
- `_pair_linear` takes an optional primal function instead of a batched
  variant nothing passed; the `as_strided_scatter` rule uses it for the native
  primal rather than computing and discarding a copy, and `_check_view`
  resolves the view's offset for both `as_strided` rules
  ([PR](https://github.com/f-dangel/torch-jet/pull/292)).
- Test case builders resolve their jet and constant operands with one
  `pick_operands` helper instead of five copies of the same loop
  ([PR](https://github.com/f-dangel/torch-jet/pull/291)).
- The unary pointwise test cases come from one table of ops and input
  samplers instead of one comprehension per op
  ([PR](https://github.com/f-dangel/torch-jet/pull/290)).
- The `scaled_dot_product_attention` test cases sweep the jet/constant operand
  patterns and the options separately (13 cases) instead of their product (43);
  the two axes are independent in the op's decomposition
  ([PR](https://github.com/f-dangel/torch-jet/pull/289)).
- The rule registry stores one rule per op instead of a `{collapsed: rule}`
  pair of the same rule; the interpreter and compositions call it directly
  ([PR](https://github.com/f-dangel/torch-jet/pull/287)); compositions no
  longer compute and pass a `collapsed` flag to fetch their sub-rules
  ([PR](https://github.com/f-dangel/torch-jet/pull/288)).
- In the VJP sweep (`test/test_backward.py`), a case listed in `UNSUPPORTED`
  is now expected to raise `NotImplementedError` only in the cells that reach a
  rule; the collapsed `K < 2` cells check the mode's guard as before
  ([PR](https://github.com/f-dangel/torch-jet/pull/281)).
- Attention is traced on its math path, so jets of the attention VJP work on
  every device:
  - `jet` traces its function under the math attention backend
    (`sdpa_kernel(SDPBackend.MATH)`), so the trace of
    `F.scaled_dot_product_attention` contains the math-path ops instead of a
    fused op (MPS keeps its math kernel)
    ([PR](https://github.com/f-dangel/torch-jet/pull/272)).
  - Remove the adapters for the fused scaled-dot-product-attention ops (CPU,
    CUDA flash and memory-efficient) and their layout helper, which no longer
    appear in a trace ([PR](https://github.com/f-dangel/torch-jet/pull/273)).
- Primitive cases for a transposed and a dilated strided convolution; the
  VJP sweep picks them up too ([PR](https://github.com/f-dangel/torch-jet/pull/266)).
- The `nll_loss` test cases also cover an ignored target (`ignore_index`)
  ([PR](https://github.com/f-dangel/torch-jet/pull/277)).
- The exact `gelu` forward rule is one elementwise rule over the closed-form
  derivative table from PR 258 instead of a composition of
  `erf` / `mul` / `add` rules (one Faà di Bruno pass, no products of jets);
  the `"tanh"` variant stays a composition
  ([PR](https://github.com/f-dangel/torch-jet/pull/268)).
- Type annotations of the composition rules in `jet/compositions.py` name
  the accepted types (`Tensor | JetTuple`, `| None` where allowed) instead of
  `object` ([PR](https://github.com/f-dangel/torch-jet/pull/274)).
- Tests of jets of VJPs over every primitive case (`test/test_backward.py`), with
  the cases whose backward op lacks a rule marked as strict expected failures
  ([PR](https://github.com/f-dangel/torch-jet/pull/256)).
- Docs: the README names the commit the paper's benchmark numbers come from
  ([PR](https://github.com/f-dangel/torch-jet/pull/254)).
- Docs: a section on composing `jet` with PyTorch's function transforms,
  and which direction is not implemented yet ([PR](https://github.com/f-dangel/torch-jet/pull/247)).
- Tests that PyTorch's function transforms apply to a jet
  (`test/test_transforms.py`): `vmap` over the input coefficients; replaces
  the sdpa-adapter-only `vmap` test
  ([PR](https://github.com/f-dangel/torch-jet/pull/248)).
  - `grad` and `vjp` w.r.t. primals and coefficients
    ([PR](https://github.com/f-dangel/torch-jet/pull/249)).
  - `jvp` w.r.t. primals and coefficients
    ([PR](https://github.com/f-dangel/torch-jet/pull/250)).
- Collapsed-mode `embedding` indexes the batched table instead of vmapping the
  op, which no longer copies the whole `(R, V, D)` table and lowers peak
  memory ([PR](https://github.com/f-dangel/torch-jet/pull/244)).
- `_leibniz` skips the multiply when the binomial factor is 1, which removes
  many trivial nodes from the jet graph and speeds up eager Taylor mode
  ([PR](https://github.com/f-dangel/torch-jet/pull/243)).
- The test oracle's substitutes also reach calls made inside PyTorch functions
  such as `F.multi_head_attention_forward`, which the torch-function mode does
  not intercept ([PR](https://github.com/f-dangel/torch-jet/pull/230)).
- The test oracle substitutes a plain-torch `scaled_dot_product_attention`,
  since the fused CPU kernel has no double backward
  ([PR](https://github.com/f-dangel/torch-jet/pull/222)).
- Make division numerically more stable
  ([PR](https://github.com/f-dangel/torch-jet/pull/225)).
- Normalization test cases are generated by one loop (`_norm_cases`) from
  per-normalization grids, no behaviour change
  ([PR](https://github.com/f-dangel/torch-jet/pull/210)).
- Test CI runs the unit and model suites as separate jobs with pytest-xdist;
  `make test-unit` / `make test-models` targets (~6.5 min instead of ~11 min
  per run) ([PR](https://github.com/f-dangel/torch-jet/pull/213)).
- Shared building blocks for normalization rules (`_standardize`, `_affine`)
  and their tests; batch norm uses them, no behaviour change
  ([PR](https://github.com/f-dangel/torch-jet/pull/206)).
- Cap the torchvision CNN tests at Taylor order 3 and drop their collapsed
  `K < 2` cells; every rule stays tested at `K=5` in the unit tests
  ([PR](https://github.com/f-dangel/torch-jet/pull/205)).
- Run the test oracle under a substitution mode that swaps ops PyTorch cannot
  differentiate twice (first: MPS `max_pool2d`) for equivalent ones, so every
  torchvision model is checked against the oracle on every device
  ([PR](https://github.com/f-dangel/torch-jet/pull/199)).

## [1.0.0] - 2026-06-12

First stable release: the public API (`jet`, `laplacian`, `bilaplacian`) is now
covered by [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Note that
`jet` builds on PyTorch's tracing internals (`make_fx`, FX, ATen overloads), so
future PyTorch releases may still require raising the minimum supported version.

### Added/New

- Ship a `py.typed` marker so type checkers use the bundled type annotations
  ([PR](https://github.com/f-dangel/torch-jet/pull/189)).

- Support `torch.stack` (`aten.stack.default`) in Taylor mode (both standard and
  collapsed modes)
  ([PR](https://github.com/f-dangel/torch-jet/pull/187)).

- Support division in Taylor mode (`aten.div.Tensor`), including a
  Taylor-expanded divisor (e.g. `a / b`), so `x / 2.0` and similar expressions
  work
  ([PR](https://github.com/f-dangel/torch-jet/pull/182)).

- **Backward-incompatible.** Flatten the public API: all public functions are
  now importable from the top level (e.g. `from jet import laplacian`)
  ([PR](https://github.com/f-dangel/torch-jet/pull/172)).

- Support `aten.t.default` (matrix transpose) in Taylor mode (both standard and
  collapsed modes)
  ([PR](https://github.com/f-dangel/torch-jet/pull/168)).

- Support a Taylor-expanded bias in `aten.convolution` (both standard and
  collapsed modes), removing the restriction that the bias must be a constant
  `Tensor` or `None`
  ([PR](https://github.com/f-dangel/torch-jet/pull/160)).

- Support classic torchvision CNNs in Taylor mode by adding jet rules for the
  ATen ops they need:
  - `aten.relu.default`
    ([PR](https://github.com/f-dangel/torch-jet/pull/144)).
  - `aten.convolution.default`
    ([PR](https://github.com/f-dangel/torch-jet/pull/145)).
  - `aten.max_pool2d_with_indices.default` and `aten.max_pool2d.default`
    ([PR](https://github.com/f-dangel/torch-jet/pull/159)).
  - `aten._adaptive_avg_pool2d.default`
    ([PR](https://github.com/f-dangel/torch-jet/pull/149)).
  - `aten.mean.dim` and `aten.mean.default`
    ([PR](https://github.com/f-dangel/torch-jet/pull/150)).
  - `aten.avg_pool2d.default`
    ([PR](https://github.com/f-dangel/torch-jet/pull/151)).
  - `aten.cat.default` (dispatch now also detects jets nested in `list` args)
    ([PR](https://github.com/f-dangel/torch-jet/pull/154)).
  - `aten.native_batch_norm.default` in eval mode (affine per channel);
    training mode is deferred until PyTorch fixes its fused op's incorrect
    higher-order autograd in training ([pytorch/pytorch#186256](https://github.com/pytorch/pytorch/issues/186256))
    ([PR](https://github.com/f-dangel/torch-jet/pull/157)).

- Support loss functions in Taylor mode by adding jet rules for the ATen ops
  they need:
  - `aten.neg.default`
    ([PR](https://github.com/f-dangel/torch-jet/pull/155)).
  - `aten.mse_loss.default`
    ([PR](https://github.com/f-dangel/torch-jet/pull/146)).
  - `aten.div.Scalar`
    ([PR](https://github.com/f-dangel/torch-jet/pull/156)).
  - `aten.exp.default`
    ([PR](https://github.com/f-dangel/torch-jet/pull/162)).
  - `aten.log.default`
    ([PR](https://github.com/f-dangel/torch-jet/pull/163)).
  - `aten._log_softmax.default`
    ([PR](https://github.com/f-dangel/torch-jet/pull/152)).
  - `aten.nll_loss_forward.default`, together with `_log_softmax` this enables
    `nn.CrossEntropyLoss`
    ([PR](https://github.com/f-dangel/torch-jet/pull/153)).

- Support a Taylor-expanded bias in `aten.addmm` (both standard and collapsed
  modes), removing the restriction that the bias must be a constant `Tensor`
  ([PR](https://github.com/f-dangel/torch-jet/pull/147)).

- **Backward-incompatible.** Replace the `Laplacian` / `Bilaplacian`
  `nn.Module`s with `laplacian()` / `bilaplacian()` function transforms that
  return plain Python callables. They take `mock_args` as a tuple matching
  `f`'s positional arguments (mirroring `jet()`) and return a callable taking
  one positional argument per argument of `f`; the propagation regime is
  selected via a `collapsed` flag. Only single-tensor functions (one tensor
  in, one tensor out) are supported for now; a non-single-tensor input or
  output raises `NotImplementedError`
  ([PR](https://github.com/f-dangel/torch-jet/pull/143)).
  Earlier in this release the `nn.Module`s were replaced by the function
  transforms ([PR #123](https://github.com/f-dangel/torch-jet/pull/123)), and
  the `use_collapsing` flag was renamed to `collapsed` (bundled with merging
  the two jet interpreters into one;
  [PR #132](https://github.com/f-dangel/torch-jet/pull/132)). The two
  signatures were later reordered so `collapsed` precedes `randomization` (and
  `weighting`) for positional consistency
  ([PR #183](https://github.com/f-dangel/torch-jet/pull/183)).

- Add jet rules for `aten.zeros_like.default`, `aten._unsafe_view.default`,
  and `aten.squeeze.dims`. Op dispatch now forwards kwargs to the
  registered rule. Together with the collapsed Leibniz fix in PR #141
  this unblocks `laplacian(laplacian(f))`
  ([PR](https://github.com/f-dangel/torch-jet/pull/140)).

- **Backward-incompatible.** Merge `collapsed_jet` into `jet` as a
  ``collapsed: bool = False`` flag (``jet(f, mock_args, collapsed=True)``
  replaces ``collapsed_jet(f, mock_args)``). The single transform now
  presents both propagation regimes — standard and collapsed — matching
  the paper's framing of collapsed mode as a *mode of* Taylor mode rather
  than a separate algorithm
  ([PR](https://github.com/f-dangel/torch-jet/pull/135)).
  Earlier in this release `collapsed_jet` was introduced as a separate
  transform ([PR](https://github.com/f-dangel/torch-jet/pull/129)) and
  then evolved alongside `jet()` (callable-return + drop `derivative_order`
  in [PR #134](https://github.com/f-dangel/torch-jet/pull/134); per-arg
  primal+coeffs bundling in [PR #130](https://github.com/f-dangel/torch-jet/pull/130)).

- **Backward-incompatible.** `jet()`, `laplacian()`, and `bilaplacian()`
  now return plain Python callables (was `GraphModule`). `jet()` also
  drops its `derivative_order` argument (now inferred per call from the
  input jet tuples). To bake any of these into a `GraphModule` for graph
  passes (CSE, `torch.compile`, etc.), apply `capture_graph` to it
  yourself — graph capture is now a single explicit step at the user's
  chosen point. `capture_graph(f, mock_args)` now takes one tuple of
  positional pytrees (was variadic tensors) and returns `(mod, in_spec)`;
  use `mod(*in_spec.flatten_up_to(args))` to call the captured graph
  ([PR](https://github.com/f-dangel/torch-jet/pull/134))

- **Backward-incompatible.** Bundle each argument's primal with its Taylor
  coefficients. The transforms `jet()` and `rev_jet()` now
  take one argument per argument of `f`, where each tensor leaf is a tuple
  `(x_0, x_1, ..., x_K)` (primal followed by Taylor coefficients), and return a
  pytree mirroring `f`'s output with each leaf a tuple `(f_0, f_1, ..., f_K)`.
  This replaces the previous arg-major `jet_f(primals, taylor_coeffs)` /
  `(primals_out, taylor_coeffs_out)` convention—a jet is now a single
  self-contained object. Inputs and outputs may be arbitrary
  `tuple`/`list`/`dict` pytrees. For a 3-jet of a two-argument function
  `f(x, y)`:

  ```python
  # before: arg-major (primals, taylor_coeffs) -> (primals_out, taylor_coeffs_out)
  f0, (f1, f2, f3) = jet_f((x, y), ((x1, x2, x3), (y1, y2, y3)))

  # after: one (primal, *coeffs) jet per argument -> one (f0, *coeffs) jet out
  f0, f1, f2, f3 = jet_f((x, x1, x2, x3), (y, y1, y2, y3))
  ```

  ([PR](https://github.com/f-dangel/torch-jet/pull/130))

- **Backward-incompatible.** Switch FX tracing from `symbolic_trace` to `make_fx`.
  `jet()` and `simplify()` now require a `mock_x` tensor argument for concrete
  tracing. Laplacians use PyTorch's built-in `torch.func.vmap` instead of a custom
  batching implementation. Remove `replicate` and `sum_vmapped` from `jet.utils`
  ([PR](https://github.com/f-dangel/torch-jet/pull/122))

- **Backward-incompatible.** Support general functions with multiple inputs and
  pytree I/O in `jet()` and `rev_jet()`. `jet()` now accepts `mock_args` as a
  tuple and returns a `GraphModule` `jet_f(primals, series)` that returns
  `(primals_out, series_out)`
  ([PR](https://github.com/f-dangel/torch-jet/pull/126))

### Fixed/Removed

- Fix the `collapsed=False` uncollapse path so it agrees with the collapsed
  semantics for a non-zero highest-order coefficient `c_K`
  ([PR](https://github.com/f-dangel/torch-jet/pull/184)).

- Fix a crash when raising a jet to an integer-valued `float` exponent (e.g.
  `x ** 2.0`), which previously surfaced an opaque scipy `ValueError`
  ([PR](https://github.com/f-dangel/torch-jet/pull/179)).

- Correctly handle broadcasting in `add` / `sub` between operands of different
  rank (similar to #141). In collapsed mode, two Taylor-expanded operands of
  different primal rank collided the direction dim `R` (e.g. `x + y` with shapes
  `(4,)` and `(3, 4)`); and, in both standard and collapsed mode, a jet combined
  with a larger constant did not broadcast its coefficients up to the result
  shape. A broadcasting stress matrix now covers every dispatch branch
  (`JJ` / `JC` / `CJ`) of `add` / `sub` / `mul`
  ([PR](https://github.com/f-dangel/torch-jet/pull/166),
  [PR](https://github.com/f-dangel/torch-jet/pull/167)).

- Fix Taylor-mode coefficients for power functions with non-positive exponents.
  `_pow_derivatives` no longer truncates the derivatives of negative integer
  exponents (e.g. `x ** -2`), and Faà di Bruno now materializes a structurally
  zero coefficient as an explicit zero tensor instead of leaking ``None`` --
  which previously broke constant elementwise outputs such as `x ** 0`
  ([PR](https://github.com/f-dangel/torch-jet/pull/164)).

- Fix the failing Read the Docs build by removing the gallery example's
  "Unsupported Operations" subsection
  ([PR](https://github.com/f-dangel/torch-jet/pull/158)).

- Fix collapsed-mode Leibniz misaligning the leading direction dim `R` when
  product operands have different primal ranks (`cjet_mul` / `cjet_mm` /
  `cjet_addmm`). Right-aligned PyTorch broadcasting collided one operand's
  `R` against a middle primal dim of the other; `vmap(binary_op,
  in_dims=...)` now aligns `R` per-direction explicitly
  ([PR](https://github.com/f-dangel/torch-jet/pull/141)).

- Constant output leaves in collapsed mode are now wrapped with the correct
  shape: coefficients `c_1..c_{K-1}` are `(R, *S)` and `c_K` is `S`. Previously
  all zero coefficients were `S`-shaped, silently producing wrong shapes for
  functions whose outputs include constants (e.g., `f(x) = (sin(x), ones(4))`)
  ([PR](https://github.com/f-dangel/torch-jet/pull/134))

- **Backward-incompatible.** `laplacian()` now returns only the Laplacian
  instead of the `(value, Jacobian, Laplacian)` tuple. Collapsing is now handled
  inside the interpreter rather than by PullSum graph rewrites, so `simplify()`
  no longer accepts the `pull_sum` argument and only performs common-subexpression
  and dead-code elimination
  ([PR](https://github.com/f-dangel/torch-jet/pull/129))

### Internal

- Cap the supported `torch` range at `<3` to guard against an untested
  major-version ATen change
  ([PR](https://github.com/f-dangel/torch-jet/pull/188)).

- Document the `weighting` argument of `laplacian` with a runnable
  weighted-Laplacian example
  ([PR](https://github.com/f-dangel/torch-jet/pull/191)).

- Exclude the experiments (`jet/exp`) from coverage and drop the coverage
  failure gate
  ([PR](https://github.com/f-dangel/torch-jet/pull/189)).

- Publish to PyPI via Trusted Publishing (OIDC) and validate the build with
  `twine check` plus an install/import smoke test before upload
  ([PR](https://github.com/f-dangel/torch-jet/pull/190)).

- Replace the coupled `collapsed`/`K` test parametrization with two independent
  pytest fixtures
  ([PR](https://github.com/f-dangel/torch-jet/pull/186)).

- Raise the minimum supported `torch` to 2.10 (older versions lower
  eval-mode batch norm to an unsupported op overload), test against a
  torch-version matrix (`2.10.*` and latest), and enforce a coverage floor in CI
  ([PR](https://github.com/f-dangel/torch-jet/pull/185)).

- Add a CI-verified README quickstart and a live supported-operators list to
  the introductory tutorial
  ([PR](https://github.com/f-dangel/torch-jet/pull/181)).

- Drop an unreachable interpreter dispatch branch and add a direct unit test
  for the fused `aten.max_pool2d` rule
  ([PR](https://github.com/f-dangel/torch-jet/pull/180)).

- Pin a minimum `torch` version, declare `pydot` (needed by `visualize_graph`)
  as a runtime dependency, and drop the unused `einops`/`numpy` core deps
  ([PR](https://github.com/f-dangel/torch-jet/pull/178)).
  - **Backward-incompatible.** Move `pydot` out of the core dependencies into
    an optional `[viz]` extra; install it with `pip install jet-for-pytorch[viz]`
    ([PR](https://github.com/f-dangel/torch-jet/pull/188)).

- De-duplicate every remaining standard/collapsed primitive rule into a single
  mode-agnostic body
  ([PR](https://github.com/f-dangel/torch-jet/pull/177)).

- De-duplicate the composite op rules and reorganize the jet rules by role into
  `primitives` and `compositions`
  ([PR](https://github.com/f-dangel/torch-jet/pull/176)).

- Replace the two op-dispatch tables with a single `RULES` registry and
  de-duplicate rules shared across standard and collapsed modes
  ([PR](https://github.com/f-dangel/torch-jet/pull/174)).

- Unify the two internal jet tuple types into a single `JetTuple`
  ([PR](https://github.com/f-dangel/torch-jet/pull/175)).

- Improve docstrings
  ([PR](https://github.com/f-dangel/torch-jet/pull/173)).

- Make `jet_add` / `jet_sub` (and collapsed) total over constant operands:
  `add` / `sub` on two constants now return the plain result instead of
  indexing a non-jet operand, completing the `{jet, constant}` totality that
  #170 gave the product ops
  ([PR](https://github.com/f-dangel/torch-jet/pull/171)).

- Extract an `_apply_bilinear(op, a, b)` combinator (standard and collapsed
  modes) for product-like jet ops
  ([PR](https://github.com/f-dangel/torch-jet/pull/170)).

- Drop the redundant primal from the `_*_derivatives` helpers' return value.
  Each helper already stored the primal at `dn[0]` and also returned it as a
  separate first element; the helpers now return just the derivative dict and
  `_jet_elementwise` / `_cjet_elementwise` / `jet_pow` / `cjet_pow` read the
  primal from `dn[0]`
  ([PR](https://github.com/f-dangel/torch-jet/pull/165)).

- API doc cleanups: rename `rev_jet` to `_rev_jet` to mark it internal (a
  reference implementation used only for testing `jet`, absent from the public
  API docs), document the previously-undocumented `visualize_graph` helper in
  `api.md`, and fix the Laplacian docstring formula (the Hessian trace was
  written `\sum_{i=d}^D` but sums over `x_d`; corrected to `\sum_{d=1}^D`)
  ([PR](https://github.com/f-dangel/torch-jet/pull/161)).

- Add JAX-style `deflinear(prim)` / `defzero(prim)` helpers in
  `jet/operations.py` and `jet/collapsed_operations.py` to bulk-register
  linear and constant-output ops. Drops the per-op `jet_view` /
  `jet_unsqueeze` / `jet_squeeze` / `jet_squeeze_dims` / `jet_zeros_like`
  functions and their `cjet_*` mirrors; adding a new op in either category
  is now a one-line edit
  ([PR](https://github.com/f-dangel/torch-jet/pull/142)).

- Annotate pytree-shaped signatures with a new `PyTree[Leaf]` recursive alias
  and a `Jet = tuple[Tensor, ...]` alias in `jet/utils.py`
  ([PR](https://github.com/f-dangel/torch-jet/pull/138)).

- Slim the test suite into per-concern layers
  ([PR](https://github.com/f-dangel/torch-jet/pull/136)).

- Parametrize the test suite over available devices (CPU + CUDA + MPS,
  auto-detected). MPS uses `float32` with relaxed `assert_close`
  tolerances since the framework doesn't support `float64`
  ([PR](https://github.com/f-dangel/torch-jet/pull/139)).

- Drop the `is_batched` parameter from the experiment harness functions
  (`laplacian_function` / `bilaplacian_function` in
  `jet/exp/exp01_benchmark_laplacian/execute.py` and the four matching JAX
  functions in `jet/exp/exp04_jax_benchmark/execute.py`)
  ([PR](https://github.com/f-dangel/torch-jet/pull/137))

- Extract input validation into `jet/validation.py` (entry point:
  `validate_input_jet`); the `JetInterpreter` now owns both ends of the
  type boundary (wrapping inputs in `placeholder()`, unwrapping outputs in
  `run()`) so `jet/__init__.py` no longer imports the internal
  `JetTuple`/`CollapsedJetTuple` dispatch types
  ([PR](https://github.com/f-dangel/torch-jet/pull/134))

- Trace with fake tensors (`tracing_mode="fake"`, `_allow_non_fake_inputs=True`)
  via a shared `_make_fx` partial in `jet/tracing.py`. Fake mode skips kernel
  execution and just propagates shape/dtype
  ([PR](https://github.com/f-dangel/torch-jet/pull/133))

- **Backward-incompatible.** Remove the `verbose` argument from `jet()`.
  Replace `JetTransformer` (graph rewriting via `torch.fx.Transformer`) with
  `JetInterpreter` (execution-time dispatch via `torch.fx.Interpreter`).
  `jet()` still returns a `GraphModule` (the interpreter closure is traced
  with `make_fx`). Removes `analyze_dependencies`,
  `_replace_operations_with_taylor`, and `jet_transformer.py` (~250 lines).
  No changes to `laplacian()`, `bilaplacian()`, or `simplify()`
  ([PR](https://github.com/f-dangel/torch-jet/pull/125))

- **Backward-incompatible.** Rewrite tracing and simplification to operate on
  ATen-level ops. Remove `jet/vmap.py` (custom `traceable_vmap`),
  `jet/signature_parser.py`, and related utilities (`replicate`, `sum_vmapped`,
  `standardize_signature`). Simplification rules now match `aten.sum.dim_IntList`
  nodes and use `node.meta["tensor_meta"].shape` for shape reasoning
  ([PR](https://github.com/f-dangel/torch-jet/pull/122))

- Also benchmark compiled Laplacian functions in example 02
  ([PR](https://github.com/f-dangel/torch-jet/pull/123))

## [0.0.1] - 2025-11-14

Today, we are releasing a cleaned up version of the library used in the experiments for our NeurIPS 2025 paper.
The repository also hosts the LaTeX source for the paper and poster.

[Unreleased]: https://github.com/f-dangel/torch-jet/compare/1.1.0...HEAD
[1.1.0]: https://github.com/f-dangel/torch-jet/compare/1.0.0...1.1.0
[1.0.0]: https://github.com/f-dangel/torch-jet/compare/0.0.1...1.0.0
[0.0.1]: https://github.com/f-dangel/torch-jet/releases/tag/0.0.1
