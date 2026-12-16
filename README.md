# Spinther.jl

*σπινθήρ*, a spark: the spark that lights [Lux](https://github.com/LuxDL/Lux.jl).

Build a machine-learning framework from nothing, in Julia: tensors, automatic differentiation, layers, training,
convolutions, attention and transformers, then profiling, quantisation and acceleration. Each module is a notebook where
you write the code, tested after each exercise; the package holds it, written, for later modules.

Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). It follows TinyTorch's
modules, in Julia's style: tensors are Julia arrays of `Float32`, operations are functions, and the batch is the
last dimension, as Julia stores arrays by column.

| Module | Notebook |
|---|---|
| 01 Tensor | `notebooks/01_tensor.ipynb` |
| 02 Activations | `notebooks/02_activations.ipynb` |
| 03 Layers | `notebooks/03_layers.ipynb` |
| 04 Losses | `notebooks/04_losses.ipynb` |
| 05 DataLoader | `notebooks/05_dataloader.ipynb` |
| 06 Autograd | `notebooks/06_autograd.ipynb` |
| 07 Optimisers | `notebooks/07_optimisers.ipynb` |
| 08 Training | `notebooks/08_training.ipynb` |
| 09 Convolutions | `notebooks/09_convolutions.ipynb` |

```julia
using Spinther

W = tensor([0.1 0.3 0.5; 0.2 0.4 0.6])
X = tensor([1 4; 2 5; 3 6])                # two samples, as columns
Y = add(matmul(W, X), tensor([0.1, 0.2]))   # a dense layer you wrote
```

Each module is written in `course/`; `julia scripts/build_course.jl` writes its notebook, its code in `src/` and
tests in `test/modules/`.

The code is under the MIT licence. The text of the course is adapted from TinyTorch's and, as it is, licensed
CC BY-NC-SA 4.0. Both licences, and TinyTorch's, are in `LICENSE`.
