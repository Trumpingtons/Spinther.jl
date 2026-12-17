# Spinther.jl

*σπινθήρ*, a spark: the spark that lights [Lux](https://github.com/LuxDL/Lux.jl).

Build a machine-learning framework from nothing, in Julia: tensors, automatic differentiation, layers, training,
convolutions, attention and transformers, then profiling, quantisation and acceleration. Each module is a notebook where
you write the code, tested after each exercise; the package holds it, written, for later modules.

Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). It follows TinyTorch's
modules, in Julia's style: tensors are Julia arrays of `Float32`, operations are functions, and the batch is the
last dimension.

The notebooks, in `notebooks/`: 01 Tensor, 02 Activations, 03 Layers, 04 Losses, 05 DataLoader, 06 Autograd,
07 Optimisers, 08 Training, 09 Convolutions, 10 Tokenisation, 11 Embeddings, 12 Attention, 13 Transformers, 14 Profiling, 15 Quantisation, 16 Compression, 17 Acceleration, 18 Memoisation, 19 Benchmarking, 20 Capstone; 21 AlphaZero and 22 Proof Search, still empty.

```julia
using Spinther

W = tensor([0.1 0.3 0.5; 0.2 0.4 0.6])
X = tensor([1 4; 2 5; 3 6])                # two samples, as columns
Y = add(matmul(W, X), tensor([0.1, 0.2]))   # a dense layer you wrote
```

Each module is written in `course/`; `julia scripts/build_course.jl` writes its notebook, its code in `src/` and
tests in `test/modules/`. The vignette, `vignette/Spinther.tex`, sets each module beside the work where its idea began.

The code is under the MIT licence. The text of the course is adapted from TinyTorch's and, as it is, licensed
CC BY-NC-SA 4.0. Both licences, and TinyTorch's, are in `LICENSE`.
