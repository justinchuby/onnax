# onnax

**JAX-inspired transformations for ONNX graphs.** Batch independent examples
with `vmap`, differentiate with `grad`, `jvp`, and `vjp`, and export ordinary
ONNX models. Built on [ONNX IR](https://github.com/onnx/ir-py).

[Documentation](https://www.justinchuby.com/onnax/) · [Quickstart](https://www.justinchuby.com/onnax/guide.html) · [API Reference](https://www.justinchuby.com/onnax/api.html) · [Examples](https://github.com/justinchuby/onnax/tree/main/examples) · [WebGPU Jelly Playground](https://www.justinchuby.com/onnax/jelly/)

## Install

Requires Python 3.11+:

```shell
python -m pip install onnax
```

Include the optional PyTorch autograd integration (`onnax.torch`):

```shell
python -m pip install "onnax[torch]"
```

To install from source:

```shell
git clone https://github.com/justinchuby/onnax.git
cd onnax
python -m pip install .
```

## Transform a model

Build a scalar-loss graph, then generate gradient, batched, directional, and
Hessian-vector-product ONNX models:

```python
import onnx_ir as ir

from onnax import grad, jvp, vjp, vmap

x = ir.val("x", dtype=ir.DataType.FLOAT, shape=[2])
weight = ir.val("weight", dtype=ir.DataType.FLOAT, shape=[2])
tape = ir.tape.Tape()
prediction = tape.op("Mul", [x, weight])
prediction.name = "prediction"
squared = tape.op("Mul", [prediction, prediction])
squared.name = "squared"
loss = tape.op("ReduceSum", [squared], {"keepdims": 0})
loss.name = "loss"
model = ir.Model(
    ir.Graph(
        [x, weight],
        [loss],
        nodes=tape.nodes,
        opset_imports={"": 24},
        name="linear_loss",
    ),
    ir_version=10,
)
gradient = grad(model, inputs=["weight"], output="loss")
per_example = vmap(gradient, in_axes=(0, None))
pushforward = jvp(model, inputs=["x"], outputs=["loss"])
pullback = vjp(model, inputs=["weight"], outputs=["loss"])
hvp = jvp(gradient, inputs=["weight"])
ir.save(per_example, "per_example.onnx")
ir.save(hvp, "hvp.onnx")
```

### Core transformations

| Function | Pass | Output |
| --- | --- | --- |
| `grad(model, inputs=..., output=...)` | `GradPass` | Primal outputs + scalar-loss gradients (implicit unit seed) |
| `jvp(model, inputs=..., outputs=...)` | `JvpPass` | Primal outputs + Jacobian-vector products (appends tangent inputs) |
| `vjp(model, inputs=..., outputs=...)` | `VjpPass` | Primal outputs + vector-Jacobian products (appends cotangent inputs) |
| `vmap(model, in_axes=..., out_axes=0)` | `VmapPass` | Batched graph mapping independent examples or directions |

Key contracts:

- **Source-preserving containers:** Functional transforms accept `ir.Model`,
  `ir.Graph`, `ir.GraphView`, and `onnx.ModelProto`, returning the matching
  container (`GraphView` returns an independent `ir.Graph`) without mutating
  inputs.
- **Name-based selection:** Inputs and outputs are selected by graph or
  initializer name rather than positional `argnums`. Omitted selections default
  to runtime `FLOAT`/`DOUBLE` graph inputs and outputs; explicitly selected
  initializers keep their stored primal values.
- **Composable derivatives:** Compose `vmap(grad(...))` for per-example
  gradients, `jvp(grad(...))` for Hessian-vector products, and `vjp(grad(...))`
  for transposed mixed products in implicit differentiation.
- **Broad ONNX coverage (opsets 18–28):** Covers elementwise math and
  activations, variadic extrema and reductions, linear algebra (`MatMul`,
  `Gemm`), convolutions, pooling, image resizing, indexing, layout ops, and
  [fused transformer operators](https://www.justinchuby.com/onnax/fused-autodiff.html)
  (`Attention`, `RMSNormalization`, `LayerNormalization`, `RotaryEmbedding`,
  `Swish`).

See the [Quickstart](https://www.justinchuby.com/onnax/guide.html),
[API Reference](https://www.justinchuby.com/onnax/api.html), and runnable
examples for [batching](https://github.com/justinchuby/onnax/blob/main/examples/vmap.py),
[autodiff and HVPs](https://github.com/justinchuby/onnax/blob/main/examples/autodiff.py),
[per-example gradients](https://github.com/justinchuby/onnax/blob/main/examples/per_example_gradients.py),
and the interactive [WebGPU Jelly playground](https://www.justinchuby.com/onnax/jelly/).

## Train with PyTorch

`onnax.torch.OnnxModule` connects an ONNX graph to PyTorch autograd so standard
PyTorch optimizers or Hugging Face `Trainer` can update selected parameters while
ONNX sessions execute forward and VJP graphs:

```python
import torch

from onnax.torch import OnnxModule

weights = {"weight": torch.tensor([1.0, 2.0])}
with OnnxModule("model.onnx", weights, outputs=["prediction"]) as model:
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    optimizer.zero_grad()
    loss = (model(x=torch.tensor([3.0, 4.0])) - 10.0).square().mean()
    loss.backward()
    optimizer.step()
    model.export("trained-module")
```

Use `save_activations=True` to reuse forward intermediates during backward,
`eager_gradients=True` to evaluate a scalar ONNX loss and its gradients in one
session call, or `CheckpointedModule` to split large models across named
activation checkpoints. See the
[PyTorch training guide](https://www.justinchuby.com/onnax/torch.html) and
[model workflows](https://www.justinchuby.com/onnax/models.html).

## Optimize generated models

Compose transformations first, then optimize a cloned copy for deployment with
the optional `onnxscript` optimizer:

```python
import onnx_ir as ir
from onnxscript import optimizer

per_example = ir.load("per_example.onnx")
optimized = optimizer.optimize(per_example.clone(), onnx_shape_inference=False)
ir.save(optimized, "per_example.optimized.onnx")
```

Keep the unoptimized transform output when applying further differentiation, and
validate optimized deployment graphs on representative inputs.

onnax also ships targeted graph passes for derivative workloads:

- **`HoistLinearCoefficientsPass`** factors elementwise linear islands (such as
  `a * v + b * v -> v * (a + b)`) to expose direction-independent work before
  CSE in repeated HVP or JVP evaluations (opt-in floating-point reassociation):

```python
import onnx_ir as ir
from onnxscript import optimizer

from onnax import HoistLinearCoefficientsPass

hvp = ir.load("hvp.onnx")
# The model above appends one direction input; inspect names for other models.
direction = hvp.graph.inputs[-1].name
factored = HoistLinearCoefficientsPass(inputs=[direction])(hvp).model
optimized = optimizer.optimize(factored, onnx_shape_inference=False)
ir.save(optimized, "hvp.optimized.onnx")
```

- **`FuseAttentionVJPPass`** and **`FuseBroadcastAdjointsPass`** package
  generated attention pullbacks and dynamic broadcast reductions into portable
  `pkg.onnax` local functions so runtimes with native kernels can dispatch fused
  implementations while standard ONNX runtimes execute the fallback function body.
  See [Graph optimization and memory](https://www.justinchuby.com/onnax/fused-autodiff.html).

## Extend transformation rules

Register custom operator rules globally with `@onnax.register_jvp`,
`@onnax.register_vjp`, and `@onnax.register_batching`:

```python
from collections.abc import Mapping, Sequence

import onnx_ir as ir

import onnax


@onnax.register_jvp("example", "Square", since_version=1, until_version=1)
def square_jvp(
    ctx: onnax.AutodiffContext, node: ir.Node, tangents: Mapping[int, ir.Value]
) -> Sequence[ir.Value]:
    x = ctx.input(node)
    return [ctx.op("Mul", ctx.op("Mul", ctx.scalar(x, 2), x), tangents[0])]
```

Rules are keyed by `(domain, op_type)` and an inclusive opset interval, use
public `AutodiffContext` and `BatchingContext` helpers, and can override
built-in rules within their registered version range. See
[`examples/custom_rules.py`](https://github.com/justinchuby/onnax/blob/main/examples/custom_rules.py)
for a complete JVP, VJP, and batching extension example.

## Development

Install development, training, and documentation dependencies with
[uv](https://docs.astral.sh/uv/):

```shell
uv sync --group dev --group training
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

Build the Sphinx documentation site locally:

```shell
uv sync --group docs
uv run sphinx-build -W --keep-going -b html docs docs/_build/html
```

Contributor conventions:

- Use absolute imports and native `onnx_ir` APIs (`ir.Graph`, `ir.tape.Tape`,
  `ir.val`, `ir.tensor`) rather than `onnx.helper` or `onnx.numpy_helper`.
- Disable runtime graph optimizations in numerical ONNX Runtime tests so tests
  exercise the generated graphs directly.
- Make user-facing errors actionable: state what failed, show relevant actual vs.
  expected metadata (never tensor contents), and give a concrete fix.

See the [training tutorials](https://www.justinchuby.com/onnax/training.html) and
[roadmap](https://www.justinchuby.com/onnax/roadmap.html) for ongoing workloads.

## License

[MIT](https://github.com/justinchuby/onnax/blob/main/LICENSE).
