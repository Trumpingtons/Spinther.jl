# Module 14 of Spinther: Profiling.
# The source of notebooks/14_profiling.ipynb, src/profiling.jl and test/modules/14_profiling.jl, written from it by
# scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 14: Profiling

Welcome to Module 14! Modules 01 to 13 built a framework; Modules 14 to 20 measure it and change it on the evidence.
You are about to build the instruments: counts of parameters and operations, the roofline that says which limit a
computation is under, and measurements of time and memory that can be trusted.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 14: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: A framework from tensors to a language model: `Linear`, `Conv2d`, `Sequential`, `MultiHeadAttention`,
`TransformerBlock`, `GPT` (Modules 01 to 13).
**You'll Build**: `count_flops` for each kind of layer, `arithmetic_intensity`, `measure_latency`,
`measure_allocations`, `training_memory`, `profile` and `profile_training`, and `weight_distribution`.
**You'll Enable**: Quantisation (Module 15), compression (Module 16), acceleration (Module 17), the key-value cache
(Module 18) and benchmarking (Module 19): each measures its gain with these functions.

**Connection Map**:
```
The framework (01-13) → Profiling → decide what to change → Quantisation, Compression, Acceleration, Caching (15-18)
                         measure first
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Count a model's parameters and floating-point operations from its description, without running it
2. Place a computation on the roofline of your own machine, measured: bound by memory or by arithmetic
3. Measure time by the median of warm runs, and memory by what a call allocates
4. Estimate the memory of training from a parameter count, and measure what a backward pass costs against the forward
5. Find where a language model's time goes, and how far its rate is from your machine's peak
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/14_profiling.ipynb`.
**Building Side:** The same code is in the package, in `src/profiling.jl`.

```julia
using Spinther   # count_flops, arithmetic_intensity, measure_latency, profile, and Modules 01 to 13
```

**Why this matters:**
- **Learning:** nothing here takes part in a forward pass: a profiler is an instrument pointed at the framework from
  outside, and the rest of the course argues from what it measures
- **Building:** Modules 15 to 19 measure each change with these functions
- **Comparison:** TinyTorch gathers its measurements in a `Profiler` class, and estimates the backward pass as twice
  the forward. Here they are functions, dispatched on the type of layer, as Julia does; the memory is what a call
  allocates, which Julia's `@allocated` counts, where TinyTorch's `tracemalloc` gives Python's peak; and the backward
  pass is measured, since Module 06's autograd can run it
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: Modules 03 (Layers), 06 (Autograd), 09 (Convolutions), 12 (Attention) and 13 (Transformers).

**External Dependencies**: Julia's standard library `Random`.

**Spinther Dependencies**: `Layer`, `Linear`, `Sequential`, `setup`, `parameter_count` and `parameter_arrays` of
Module 03, `value_and_gradient` of Module 06, `Conv2d`, `MaxPool2d`, `AvgPool2d`, `BatchNorm2d`, `output_size` and
`simple_cnn` of Module 09, `MultiHeadAttention` of Module 12, and `LayerNorm`, `MLP`, `TransformerBlock` and `GPT` of
Module 13. All from the package.

**Dependency Flow**:
```
a layer and its input size → count_flops ──┐
a call of the layer → measure_latency, measure_allocations ──┼──→ profile → GFLOP/s, intensity, the bound
the machine → its peak and its bandwidth (📊) ──┘
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **6.9.1 Arithmetic intensity across workloads** (p. 327): the operations of convolutions, recurrent networks and
  transformers for each byte they move.
- **8.3.4 Arithmetic intensity** (p. 422) and **8.5 Identifying Bottlenecks** (p. 434): why a large matrix product
  runs near the peak while a softmax or a layer normalisation waits for bytes, and how to find what limits a training
  step.
- **10.6.1 Profiling and opportunity analysis** (p. 594): the layers with the most operations are not always those
  with the most time; static footprint against dynamic allocation.
- **11.6.1 The roofline model** (p. 640), **11.6.2 Hardware ridge points**, and **11.6.4 Optimisation by intensity
  regime** (p. 647): the two ceilings, where they meet, and what to do on each side.
=#

# %% [markdown]
#=
Your code uses earlier modules' functions; it imports them from the package, so that this module works whether or not
you finished those.
=#

# %%
using Spinther: Layer, Linear, Sequential, setup, parameter_count, parameter_arrays, value_and_gradient, sum_along
using Spinther: Conv2d, MaxPool2d, AvgPool2d, BatchNorm2d, output_size, simple_cnn, relu, flatten, matmul
using Spinther: MultiHeadAttention, LayerNorm, MLP, TransformerBlock, GPT, next_token_loss
using Spinther: causal_mask
using Random

# %% export
export count_flops, arithmetic_intensity, measure_latency, measure_allocations, parameter_bytes, training_memory
export profile, profile_training, quick_profile, weight_distribution

# %% [markdown]
#=
## 💡 Introduction: Why Profile?

A model is slow, or runs out of memory, or costs too much to serve. Without measurements, the choice of what to change
is a guess; engineers routinely spend weeks on code that takes 2% of the time. Amdahl's law bounds the gain:
$$S = \frac{1}{(1 - f) + f / s}$$
for a part that takes the fraction $f$ of the time made $s$ times faster. A part of 2% made infinitely fast gives
$S = 1.02$.

| Step | Aim | Measure | Then |
|:---|:---|:---|:---|
| **1. Measure** | where the time and memory go | time, memory, operations | find the largest $f$ |
| **2. Analyse** | why | operations for each byte, against the machine | bound by memory or by arithmetic |
| **3. Change** | remove the limit | quantise, fuse, cache | |
| **4. Check** | the gain, and the same results | time again, outputs compared | keep or undo |
=#

# %% [markdown]
#=
## 📐 Foundations: What to Measure

### 1. Parameters: Static Memory

$$\text{memory} = P \times 4 \text{ bytes in Float32}$$

| Layer | Weights | Biases | Parameters |
|:---|:---|:---|:---|
| `Linear(in => out)` | $(out, in)$ | $out$ | $in \cdot out + out$ |
| `Conv2d((k_h, k_w), C_{in} => C_{out})` | $(k_h, k_w, C_{in}, C_{out})$ | $C_{out}$ | $C_{out}(C_{in} k_h k_w + 1)$ |
| `LayerNorm(D)` | scale $D$ | bias $D$ | $2D$ |
| `Embedding(V => D)` | $(D, V)$ | | $VD$ |

Module 03's `parameter_count` gives them from a layer's description, without making the arrays.

### 2. Operations: Arithmetic Work

A multiply-add counts as 2 floating-point operations (FLOPs). For a product of $(M, K)$ and $(K, N)$:
$$\text{FLOPs} = 2MKN$$
and for a convolution, $2 \cdot H_\text{out} W_\text{out} \cdot C_\text{in} k_h k_w \cdot C_\text{out}$ for each image.
This module counts the multiply-adds of products and convolutions, and leaves out biases, activations, softmaxes and
normalisations, as most published counts do: their operations are few, which does not make them fast, as they
are bound by memory.

### 3. Arithmetic Intensity and the Roofline

A computation moves bytes and does operations. Its **arithmetic intensity** is the ratio:
$$I = \frac{\text{FLOPs}}{\text{bytes moved}}$$
A machine has a peak of operations, $P_\text{peak}$ FLOP/s, and a bandwidth from its memory, $B$ bytes/s. A
computation cannot go faster than either allows:
$$P \le \min(P_\text{peak},\; I \times B)$$
The two ceilings meet at the **ridge point**, $I_\text{ridge} = P_\text{peak} / B$. Below it a computation waits for
memory; above it, for arithmetic.

| Computation | FLOPs | Bytes (Float32) | $I$ |
|:---|:---|:---|:---|
| `Linear(n => n)`, one column | $2n^2$ | $4n^2$ for the weights | 0.5 |
| `Linear(n => n)`, $B$ columns | $2n^2 B$ | $4n^2$, still, plus the columns | about $0.5B$ |
| an elementwise function | 1 to 8 for each element | 8 for each element, read and write | 0.125 to 1 |

The weights of a layer are read once whatever the batch, so batching raises the intensity: one column is far below any
ridge, and no better code can help it, as the weights must travel either way. 📊 measures your machine's ridge.

### 4. The Memory of Training

| Pool | Size | Lives |
|:---|:---|:---|
| **Weights** | $4P$ bytes | always |
| **Gradients** | $4P$ | from the backward pass to the update |
| **Adam's moments** (Module 07) | $8P$ | always, while training |
| **Activations** | grows with the batch, the length and the depth | from the forward pass to the backward |

Weights, gradients and Adam: 16 bytes for each parameter, four times the weights, before any activation.

### 5. Time: Measured with Care

A first call in Julia compiles the function; caches are cold; other programs interrupt. So: run once or more before
timing (**warm-up**); time many runs; report the **median**, which outliers do not move. The runs reuse the same input,
which stays in cache: the median is a warm best case, and a request that arrives cold is slower.
=#

# %% [markdown]
#=
## 🏗️ Implementation: Counting Operations

`count_flops(layer, input_size)` returns the operations of a call of `layer` on an input of that size, and the size of
its output: `(; flops, size)`. The size lets a `Sequential` pass each layer's output size to the next. A function in a
chain (an activation, `flatten`) does no multiply-add; its output size is found by running it on zeros, which is
cheap. Pooling and batch normalisation do none either; their sizes are given.
=#

# %% export
"""
    count_flops(layer, input_size) -> (; flops, size)

The floating-point operations of a call of `layer` on an input of size `input_size`, a multiply-add counting 2 (the
multiply-adds of products and convolutions; biases, activations, softmaxes and normalisations left out), and the size
of its output.
"""
function count_flops end

count_flops(f::Function, input_size::Tuple) = (; flops = 0, size = size(f(zeros(Float32, input_size))))

function count_flops(layer::Union{MaxPool2d, AvgPool2d}, input_size::Tuple)
	H, W, C, N = input_size
	sizes = ntuple(d -> output_size(input_size[d], layer.window[d], layer.stride[d], layer.padding[d]), 2)
	return (; flops = 0, size = (sizes..., C, N))
end

count_flops(::BatchNorm2d, input_size::Tuple) = (; flops = 0, size = input_size)

"""
    count_flops(layer::Linear, input_size)

`2 × in × out` for each column of the input: `(in,)` is one column, `(in, B)` or `(in, T, B)` are `B` or `T B`.
"""
function count_flops(layer::Linear, input_size::Tuple)
	# TODO: The operations of the product, and the output's size.
	#
	# APPROACH:
	# 1. `columns = prod(input_size[2:end]; init = 1)`
	# 2. `flops = 2 * layer.in_features * layer.out_features * columns`
	# 3. The output's size: `(layer.out_features, input_size[2:end]...)`
	#
	# EXAMPLE:
	# >>> count_flops(Linear(784 => 256), (784, 32))
	# (flops = 12845056, size = (256, 32))
	# BEGIN SOLUTION
	columns = prod(input_size[2:end]; init = 1)
	return (; flops = 2 * layer.in_features * layer.out_features * columns,
		size = (layer.out_features, input_size[2:end]...))
	# END SOLUTION
end

"""
    count_flops(layer::Conv2d, input_size)

For images `(H, W, C_in, N)`: `2 × H_out × W_out × C_in × k_h × k_w × C_out × N`.
"""
function count_flops(layer::Conv2d, input_size::Tuple)
	# TODO: The output's height and width by Module 09's `output_size`, then the operations.
	#
	# APPROACH:
	# 1. `H, W, C, N = input_size`
	# 2. `H_out = output_size(H, layer.kernel[1], layer.stride[1], layer.padding[1])`, and `W_out` the same with [2]
	# 3. `flops = 2 * H_out * W_out * C * prod(layer.kernel) * layer.out_channels * N`
	# 4. The output's size: `(H_out, W_out, layer.out_channels, N)`
	#
	# EXAMPLE:
	# >>> count_flops(Conv2d((3, 3), 3 => 16; padding = 1), (32, 32, 3, 1))
	# (flops = 884736, size = (32, 32, 16, 1))
	# BEGIN SOLUTION
	H, W, C, N = input_size
	H_out = output_size(H, layer.kernel[1], layer.stride[1], layer.padding[1])
	W_out = output_size(W, layer.kernel[2], layer.stride[2], layer.padding[2])
	return (; flops = 2 * H_out * W_out * C * prod(layer.kernel) * layer.out_channels * N,
		size = (H_out, W_out, layer.out_channels, N))
	# END SOLUTION
end

"""
    count_flops(model::Sequential, input_size)

The sum over the layers of the chain, each counted on the size of the output of the one before.
"""
function count_flops(model::Sequential, input_size::Tuple)
	# TODO: Walk the layers, adding their operations and passing on the size.
	#
	# APPROACH:
	# 1. `flops, current = 0, input_size`
	# 2. For each `layer` in `model.layers`: `counted = count_flops(layer, current)`; add `counted.flops`;
	#    `current = counted.size`
	# 3. Return `(; flops, size = current)`
	# BEGIN SOLUTION
	flops, current = 0, input_size
	for layer in model.layers
		counted = count_flops(layer, current)
		flops += counted.flops
		current = counted.size
	end
	return (; flops, size = current)
	# END SOLUTION
end

# %% [markdown]
#=
### The Operations of a Transformer

The counts of Modules 12 and 13's layers are given, from their formulas, for vectors $(D, T, B)$:

| Layer | FLOPs |
|:---|:---|
| `MultiHeadAttention` | $8D^2 TB$ for the four projections, $4T^2 DB$ for the scores and the mixture |
| `MLP` | $4 D h\, TB$, $h$ the hidden width ($16D^2 TB$ for $h = 4D$) |
| `TransformerBlock` | the two: $24D^2 TB + 4T^2 DB$; the textbook's $12Sd^2$ multiply-adds and its attention |
| `GPT` on ids $(T, B)$ | the blocks, and the head, $2DV\, TB$; the embedding's lookup does none |
=#

# %% export
count_flops(::LayerNorm, input_size::Tuple) = (; flops = 0, size = input_size)

function count_flops(layer::MultiHeadAttention, input_size::Tuple)
	D, T = input_size[1], input_size[2]
	B = prod(input_size[3:end]; init = 1)
	return (; flops = 8 * D^2 * T * B + 4 * T^2 * D * B, size = input_size)
end

count_flops(layer::MLP, input_size::Tuple) =
	(; flops = 4 * layer.dimension * layer.hidden * prod(input_size[2:end]; init = 1), size = input_size)

function count_flops(block::TransformerBlock, input_size::Tuple)
	return (; flops = count_flops(block.attention, input_size).flops + count_flops(block.mlp, input_size).flops,
		size = input_size)
end

function count_flops(model::GPT, input_size::Tuple)
	D, V = model.norm.dimension, model.embedding.token.vocabulary
	vectors = (D, input_size...)
	blocks = sum(block -> count_flops(block, vectors).flops, model.blocks)
	return (; flops = blocks + 2 * D * V * prod(input_size), size = (V, input_size...))
end

# %% [markdown]
#=
### 🧪 Unit Test: Counting Operations

**What we're testing**: a `Linear` layer on one column and on a batch, a convolution with padding and with a stride,
`simple_cnn` of Module 09 through `Sequential`, and the transformer's counts against the formulas
**Why it matters**: operations are what a roofline divides; a count off by the batch is off by orders of magnitude
**Expected**: the numbers worked out by hand below
=#

# %% test
using Random: Xoshiro

function test_unit_count_flops()
	println("🧪 Unit Test: Counting Operations...")
	@assert count_flops(Linear(784 => 256), (784, 32)) == (; flops = 2 * 784 * 256 * 32, size = (256, 32))
	@assert count_flops(Linear(784 => 256), (784,)) == (; flops = 2 * 784 * 256, size = (256,)) "One column"
	@assert count_flops(Linear(64 => 10), (64, 5, 3)).flops == 2 * 64 * 10 * 15 "Every column of (in, T, B)"
	println("  ✓ Linear")
	@assert count_flops(Conv2d((3, 3), 3 => 16; padding = 1), (32, 32, 3, 8)) ==
		(; flops = 2 * 32 * 32 * 3 * 9 * 16 * 8, size = (32, 32, 16, 8))
	@assert count_flops(Conv2d((3, 3), 3 => 16; stride = 2), (32, 32, 3, 1)).size == (15, 15, 16, 1) "No padding, stride 2"
	println("  ✓ Conv2d")
	cnn = count_flops(simple_cnn(), (32, 32, 3, 1))
	@assert cnn.size == (10, 1)
	@assert cnn.flops == 2 * 32 * 32 * 27 * 16 + 2 * 16 * 16 * 144 * 32 + 2 * 2048 * 10 == 3_284_992 "Two convolutions, a Linear"
	@assert count_flops(simple_cnn(), (32, 32, 3, 4)).flops == 4 * cnn.flops "In proportion to the batch"
	println("  ✓ Sequential: simple_cnn, 3,284,992 for an image")
	@assert count_flops(MultiHeadAttention(64; heads = 8), (64, 10, 2)).flops == 8 * 64^2 * 20 + 4 * 100 * 64 * 2
	@assert count_flops(TransformerBlock(64; heads = 4), (64, 10, 2)).flops == 24 * 64^2 * 20 + 4 * 100 * 64 * 2
	gpt = GPT(100 => 32; layers = 2, heads = 4, max_length = 16)
	@assert count_flops(gpt, (16, 3)) == (; flops = 2 * (24 * 32^2 * 48 + 4 * 256 * 32 * 3) + 2 * 32 * 100 * 48,
		size = (100, 16, 3))
	println("  ✓ Attention, blocks, GPT")
	println("✅ Counting operations works correctly!")
end

test_unit_count_flops()

# %% [markdown]
#=
### Arithmetic Intensity

Operations divided by bytes, placed against a ridge point: `:memory` below it, `:compute` at or above, as 📐's
$I \ge I_\text{ridge}$.
=#

# %% export
"""
    arithmetic_intensity(flops, bytes; ridge) -> (; intensity, ridge, bound)

FLOPs for each byte moved, and the bound it puts the computation under on a machine whose ridge point is `ridge`
FLOP/byte: `:memory` below the ridge, `:compute` at or above it.
"""
function arithmetic_intensity(flops::Real, bytes::Real; ridge::Real)
	bytes > 0 || throw(ArgumentError("a computation moves some bytes: got $(bytes)"))
	# TODO: The ratio, and the bound.
	#
	# EXAMPLE:
	# >>> arithmetic_intensity(1_000_000, 2_000_000; ridge = 9.6)
	# (intensity = 0.5, ridge = 9.6, bound = :memory)
	# BEGIN SOLUTION
	intensity = flops / bytes
	return (; intensity, ridge, bound = intensity >= ridge ? :compute : :memory)
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Arithmetic Intensity

**What we're testing**: 📐's `Linear` layer at one column and at 32, and the boundary
**Why it matters**: the bound decides whether to remove operations or bytes
**Expected**: 0.5 is memory-bound on a ridge of 9.6, 16 compute-bound; exactly at the ridge, compute
=#

# %% test
function test_unit_arithmetic_intensity()
	println("🧪 Unit Test: Arithmetic Intensity...")
	n = 1000
	one_column = arithmetic_intensity(2n^2, 4n^2; ridge = 9.6)
	@assert one_column == (; intensity = 0.5, ridge = 9.6, bound = :memory)
	@assert arithmetic_intensity(2n^2 * 32, 4n^2; ridge = 9.6).bound == :compute "32 columns: 16 FLOP/byte"
	@assert arithmetic_intensity(96, 10; ridge = 9.6).bound == :compute "At the ridge"
	@assert try arithmetic_intensity(1, 0; ridge = 1); false catch e; e isa ArgumentError end
	println("✅ Arithmetic intensity works correctly!")
end

test_unit_arithmetic_intensity()

# %% [markdown]
#=
## 🏗️ Implementation: Measuring Time and Memory

### Latency

`measure_latency(f)` calls `f` `warmup` times untimed, then `iterations` times, each timed by `time_ns`, the clock of
nanoseconds; it returns the median, the minimum and the maximum, in milliseconds. The median is the report; the
minimum and maximum show the spread, which is the noise of the machine.
=#

# %% export
"""
    measure_latency(f; warmup = 10, iterations = 100) -> (; median, minimum, maximum)

Milliseconds of a call of `f()`: `warmup` calls untimed, then `iterations` timed, and their median, minimum and maximum.
"""
function measure_latency(f; warmup::Integer = 10, iterations::Integer = 100)
	(iterations >= 1 && warmup >= 0) || throw(ArgumentError("iterations must be at least 1 and warmup at least 0"))
	# TODO: Warm up, time each call, sort, take the median.
	#
	# APPROACH:
	# 1. Call `f()` `warmup` times
	# 2. `times = Float64[]`; for each iteration, `start = time_ns()`, `f()`, `push!(times, (time_ns() - start) / 1e6)`
	# 3. `sort!(times)`; the median is `times[(n + 1) ÷ 2]` for an odd `n`, the mean of `times[n ÷ 2]` and
	#    `times[n ÷ 2 + 1]` for an even one
	# 4. Return `(; median, minimum = first(times), maximum = last(times))`
	#
	# HINT: `isodd(n)` chooses between the two medians
	# BEGIN SOLUTION
	for _ in 1:warmup
		f()
	end
	times = Float64[]
	for _ in 1:iterations
		start = time_ns()
		f()
		push!(times, (time_ns() - start) / 1e6)
	end
	sort!(times)
	n = length(times)
	median = isodd(n) ? times[(n + 1) ÷ 2] : (times[n ÷ 2] + times[n ÷ 2 + 1]) / 2
	return (; median, minimum = first(times), maximum = last(times))
	# END SOLUTION
end

# %% [markdown]
#=
### Memory

Two measures, given. `parameter_bytes(ps)`, the bytes of the parameters' arrays: the static footprint.
`measure_allocations(f)`, the bytes that a call of `f` allocates, by Julia's `@allocated`, after a first call that
compiles it: the dynamic footprint. It counts every allocation, even of arrays freed before the call returns, so it
is more than the most memory held at once, and Julia's garbage collector decides when it is returned.
=#

# %% export
"""
    parameter_bytes(ps)

The bytes of the arrays of the parameters `ps`.
"""
parameter_bytes(ps) = sum(sizeof, parameter_arrays(ps); init = 0)

"""
    measure_allocations(f)

The bytes that a call of `f()` allocates, after a first call that compiles it.
"""
function measure_allocations(f)
	f()
	return @allocated f()
end

# %% [markdown]
#=
### The Memory of Training

`training_memory(parameters; optimiser)` estimates 📐's pools from a parameter count, before a training run exists:
weights and gradients of $4P$ bytes each, and the optimiser's state: none for `:sgd`, a velocity of $4P$ for
`:momentum`, two moments of $4P$ each for `:adam` (and AdamW, the same state).
=#

# %% export
"""
    training_memory(parameters; optimiser = :adam) -> (; weights, gradients, optimiser, total)

Bytes, in Float32, of the weights, the gradients and the optimiser's state (`:sgd`, `:momentum` or `:adam`) of a model
of `parameters` parameters; activations not included.
"""
function training_memory(parameters::Integer; optimiser::Symbol = :adam)
	optimiser in (:sgd, :momentum, :adam) || throw(ArgumentError(
		"unknown optimiser :$(optimiser): :sgd, :momentum or :adam (AdamW keeps Adam's state)"))
	# TODO: The three pools and their total.
	#
	# EXAMPLE:
	# >>> training_memory(1_000_000)
	# (weights = 4000000, gradients = 4000000, optimiser = 8000000, total = 16000000)
	# BEGIN SOLUTION
	weights = gradients = 4parameters
	state = optimiser == :sgd ? 0 : optimiser == :momentum ? 4parameters : 8parameters
	return (; weights, gradients, optimiser = state, total = weights + gradients + state)
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Time and Memory

**What we're testing**: the number of calls, the order of the median, minimum and maximum, the median of an even
count, the bytes of parameters and of an allocation, and the pools of training
**Why it matters**: the rest of the course trusts these numbers
**Expected**: 15 calls for 5 warm-ups and 10 runs; a `Linear(10 => 4)`'s 44 parameters in 176 bytes; 16 bytes for each
parameter with Adam
=#

# %% test
function test_unit_measurements()
	println("🧪 Unit Test: Time and Memory...")
	calls = Ref(0)
	work() = (calls[] += 1; sum(sqrt, 1:10_000))
	latency = measure_latency(work; warmup = 5, iterations = 10)
	@assert calls[] == 15 "5 warm-ups and 10 timed calls"
	@assert 0 <= latency.minimum <= latency.median <= latency.maximum
	@assert try measure_latency(work; iterations = 0); false catch e; e isa ArgumentError end
	println("  ✓ Latency: warm-ups, runs, and their order")
	ps, _ = setup(Xoshiro(1), Linear(10 => 4))
	@assert parameter_bytes(ps) == 4 * 44 == 176
	@assert measure_allocations(() -> zeros(Float32, 1000)) >= 4000 "An array of 1,000 Float32"
	@assert measure_allocations(() -> 1 + 1) == 0
	println("  ✓ Parameter bytes and allocations")
	@assert training_memory(1_000_000) == (; weights = 4_000_000, gradients = 4_000_000, optimiser = 8_000_000,
		total = 16_000_000)
	@assert training_memory(1_000; optimiser = :sgd).total == 8_000
	@assert training_memory(1_000; optimiser = :momentum).optimiser == 4_000
	@assert try training_memory(1; optimiser = :lion); false catch e; e isa ArgumentError end
	println("  ✓ The memory of training")
	println("✅ Time and memory work correctly!")
end

test_unit_measurements()

# %% [markdown]
#=
### A Profile

`profile(layer, ps, st, x)` puts the measurements together for one call of a layer on an input: its parameters and
their bytes, its operations, its median time, the bytes it allocates, and its rate, GFLOP/s, the operations divided by
the time. `profile_training` adds a backward pass: the time and the allocations of `value_and_gradient` of a loss of
the output, against the forward pass's, which TinyTorch's rule of thumb puts at 3 times.
=#

# %% export
"""
    profile(layer, ps, st, x; warmup = 3, iterations = 20)

`(; parameters, parameter_bytes, flops, latency_ms, allocated_bytes, gflops_per_second)` for a call of `layer` on `x`.
"""
function profile(layer, ps, st, x; warmup::Integer = 3, iterations::Integer = 20)
	# TODO: Count, time, measure, and divide.
	#
	# APPROACH:
	# 1. `call = () -> layer(x, ps, st)`
	# 2. `flops = count_flops(layer, size(x)).flops`
	# 3. `latency_ms = measure_latency(call; warmup, iterations).median`
	# 4. `allocated_bytes = measure_allocations(call)`
	# 5. Return the NamedTuple, with `parameters = parameter_count(layer)`, `parameter_bytes(ps)`, and
	#    `gflops_per_second = flops / (latency_ms / 1000) / 1e9`
	# BEGIN SOLUTION
	call = () -> layer(x, ps, st)
	flops = count_flops(layer, size(x)).flops
	latency_ms = measure_latency(call; warmup, iterations).median
	allocated_bytes = measure_allocations(call)
	return (; parameters = parameter_count(layer), parameter_bytes = parameter_bytes(ps), flops, latency_ms,
		allocated_bytes, gflops_per_second = flops / (latency_ms / 1000) / 1e9)
	# END SOLUTION
end

"""
    profile_training(layer, ps, st, x, loss; warmup = 2, iterations = 10)

`(; forward_ms, training_ms, time_ratio, forward_bytes, training_bytes, memory_ratio)`: a forward pass of `layer` on `x`
against a forward and backward pass, `value_and_gradient` of `loss(output)` with respect to `ps`.
"""
function profile_training(layer, ps, st, x, loss; warmup::Integer = 2, iterations::Integer = 10)
	# TODO: Time and measure both, and divide.
	#
	# APPROACH:
	# 1. `forward = () -> layer(x, ps, st)`
	# 2. `training = () -> value_and_gradient(p -> loss(first(layer(x, p, st))), ps)`
	# 3. The median time of each by `measure_latency`, the bytes of each by `measure_allocations`
	# 4. Return them with `time_ratio = training_ms / forward_ms` and `memory_ratio = training_bytes / forward_bytes`
	# BEGIN SOLUTION
	forward = () -> layer(x, ps, st)
	training = () -> value_and_gradient(p -> loss(first(layer(x, p, st))), ps)
	forward_ms = measure_latency(forward; warmup, iterations).median
	training_ms = measure_latency(training; warmup, iterations).median
	forward_bytes = measure_allocations(forward)
	training_bytes = measure_allocations(training)
	return (; forward_ms, training_ms, time_ratio = training_ms / forward_ms, forward_bytes, training_bytes,
		memory_ratio = training_bytes / forward_bytes)
	# END SOLUTION
end

# %% [markdown]
#=
### Two Helpers

`quick_profile` prints a profile. `weight_distribution` gives percentiles of the magnitudes of a model's weights:
Module 16 prunes the smallest, and its threshold is one of these.
=#

# %% export
"""
    quick_profile(layer, ps, st, x)

Prints the profile of a call of `layer` on `x`, and returns it.
"""
function quick_profile(layer, ps, st, x)
	p = profile(layer, ps, st, x)
	println("Profile of ", layer, " on ", size(x))
	println("  Parameters:  ", p.parameters, " (", round(p.parameter_bytes / 1e6; digits = 3), " MB)")
	println("  Operations:  ", round(p.flops / 1e6; digits = 3), " MFLOP")
	println("  Latency:     ", round(p.latency_ms; digits = 3), " ms, the median")
	println("  Allocated:   ", round(p.allocated_bytes / 1e6; digits = 3), " MB")
	println("  Rate:        ", round(p.gflops_per_second; digits = 3), " GFLOP/s")
	return p
end

"""
    weight_distribution(ps; percentiles = (10, 25, 50, 75, 90))

The magnitudes of all the parameters' numbers at the given percentiles, a `Dict`, and their count.
"""
function weight_distribution(ps; percentiles = (10, 25, 50, 75, 90))
	magnitudes = sort!(abs.(reduce(vcat, vec.(parameter_arrays(ps)))))
	at(q) = magnitudes[clamp(ceil(Int, q / 100 * length(magnitudes)), 1, length(magnitudes))]
	return (; count = length(magnitudes), percentiles = Dict(q => at(q) for q in percentiles))
end

# %% [markdown]
#=
### 🧪 Unit Test: A Profile

**What we're testing**: the fields of a profile, its rate against its own operations and time, a training profile,
and the percentiles of known weights
**Why it matters**: Modules 15 to 19 compare these numbers before and after each change
**Expected**: a rate equal to FLOPs over time; a backward pass that allocates more than a forward (its time is left to
📊: a run of a millisecond on a busy machine can be interrupted); the percentiles of 1 to 100
=#

# %% test
function test_unit_profile()
	println("🧪 Unit Test: A Profile...")
	layer = Linear(256 => 128)
	ps, st = setup(Xoshiro(2), layer)
	x = randn(Xoshiro(3), Float32, 256, 16)
	p = profile(layer, ps, st, x)
	@assert p.parameters == 256 * 128 + 128 && p.parameter_bytes == 4p.parameters
	@assert p.flops == 2 * 256 * 128 * 16
	@assert p.gflops_per_second ≈ p.flops / (p.latency_ms / 1000) / 1e9
	@assert p.allocated_bytes >= 4 * 128 * 16 "At least the output"
	println("  ✓ A profile of a Linear layer")
	t = profile_training(layer, ps, st, x, y -> sum_along(y); iterations = 5)
	@assert t.forward_ms > 0 && t.training_ms > 0
	@assert t.memory_ratio > 1 "A backward pass allocates more than the forward alone"
	println("  ✓ A training profile")
	w = weight_distribution((; a = Float32.(1:50), b = (; c = -Float32.(51:100))))
	@assert w.count == 100 && w.percentiles[10] == 10 && w.percentiles[50] == 50 && w.percentiles[90] == 90
	println("  ✓ The distribution of the weights")
	println("✅ A profile works correctly!")
end

test_unit_profile()

# %% [markdown]
#=
## 🔧 Integration: Profiling Module 13's Language Model

The profile of a `GPT` on a batch of 8 sequences of 64 tokens, by `quick_profile`, and the estimate of the memory of
training it with Adam.
=#

# %%
function profile_language_model()
	model = GPT(256 => 128; layers = 2, heads = 4, max_length = 64)
	ps, st = setup(Xoshiro(10), model)
	ids = rand(Xoshiro(11), 1:256, 64, 8)
	p = quick_profile(model, ps, st, ids)
	memory = training_memory(p.parameters)
	println("Training it with Adam: ", round(memory.total / 1e6; digits = 2), " MB of weights, gradients and moments, ",
		round(memory.total / p.parameter_bytes; digits = 1), " times the weights, before activations")
end

profile_language_model()

# %% [markdown]
#=
## 📊 Systems Analysis: Your Machine, Your Model

### The Roofline of Your Machine

The two ceilings, measured: the peak, by the largest product Julia's BLAS computes (a product of two $2048 \times 2048$
matrices, $2 \cdot 2048^3$ operations), and the bandwidth, by a copy of 256 MB, which reads and writes each byte. Then
a `Linear(1024 => 1024)` computed by BLAS at batches from 1 to 512 is placed on the roofline: its intensity, the
ceiling at that intensity, and the rate it reached. Your Module 01 `matmul` at a batch of 64 comes last.
=#

# %%
function analyze_roofline()
	println("📊 The Roofline of Your Machine")
	A, B = randn(Xoshiro(20), Float32, 2048, 2048), randn(Xoshiro(21), Float32, 2048, 2048)
	peak = 2 * 2048^3 / (measure_latency(() -> A * B; warmup = 1, iterations = 5).minimum / 1000) / 1e9
	source, target = rand(Float32, 2^26), zeros(Float32, 2^26)
	bandwidth = 2 * sizeof(source) / (measure_latency(() -> copyto!(target, source); warmup = 1, iterations = 5).minimum /
		1000) / 1e9
	ridge = peak / bandwidth
	println("Peak: ", round(peak; digits = 1), " GFLOP/s; bandwidth: ", round(bandwidth; digits = 1), " GB/s; ridge: ",
		round(ridge; digits = 1), " FLOP/byte")
	println(rpad("Batch", 7), lpad("FLOP/byte", 11), lpad("Bound", 9), lpad("Ceiling (GFLOP/s)", 19),
		lpad("Reached", 10), lpad("Share", 8))
	W = randn(Xoshiro(22), Float32, 1024, 1024)
	for batch in (1, 4, 16, 64, 512)
		x = randn(Xoshiro(23), Float32, 1024, batch)
		flops = 2 * 1024^2 * batch
		placed = arithmetic_intensity(flops, 4 * (1024^2 + 2 * 1024 * batch); ridge)
		ceiling = min(peak, placed.intensity * bandwidth)
		reached = flops / (measure_latency(() -> W * x; warmup = 3, iterations = 30).median / 1000) / 1e9
		println(rpad(batch, 7), lpad(round(placed.intensity; digits = 2), 11), lpad(placed.bound, 9),
			lpad(round(ceiling; digits = 1), 19), lpad(round(reached; digits = 1), 10),
			lpad(string(round(Int, 100reached / ceiling), "%"), 8))
	end
	x = randn(Xoshiro(24), Float32, 1024, 64)
	yours = 2 * 1024^2 * 64 / (measure_latency(() -> matmul(W, x); warmup = 1, iterations = 3).median / 1000) / 1e9
	println("Your matmul (Module 01) at a batch of 64: ", round(yours; digits = 2), " GFLOP/s")
end

analyze_roofline()

# %% [markdown]
#=
**What the measurement shows**: on the machine this course was written on, BLAS reached 84.9 GFLOP/s on the product of
two 2048 × 2048 matrices, and a copy moved 23.0 GB/s: a ridge of 3.7 FLOP/byte. The `Linear(1024 => 1024)` at a batch
of 1, 0.5 FLOP/byte, was bound by memory and reached 11.0 GFLOP/s, 96% of its ceiling of 11.5: the bytes of its
weights decided it, and better arithmetic would not have helped. From a batch of 16 it was bound by arithmetic; at 64
it reached 80.8 GFLOP/s, 95% of the peak. Your Module 01 `matmul`, at the same batch of 64, reached 0.39 GFLOP/s: about
200 times below BLAS, on the same machine, for the same operations. Its loops are correct and simple; BLAS splits the
product into blocks whose numbers stay in cache, and uses the processor's vector instructions. Every layer of the
course runs on your `matmul`: Module 17 measures what changes when it is replaced. Your numbers depend on your machine,
and on what else it is doing.
=#

# %% [markdown]
#=
### Where a Language Model's Time Goes

The profile of a whole model says how slow it is, not why. The table runs Module 13's `GPT` part by part on the same
batch, timing each part on the output of the one before, and sets each part's share of the time beside its share of
the operations. Where the two shares differ, a part is slower or faster for each operation than the rest.
=#

# %%
function analyze_time_by_part()
	println("📊 Where a Language Model's Time Goes (D = 128, 2 blocks, 4 heads, 8 × 64 tokens)")
	model = GPT(256 => 128; layers = 2, heads = 4, max_length = 64)
	ps, st = setup(Xoshiro(30), model)
	ids = rand(Xoshiro(31), 1:256, 64, 8)
	none = NamedTuple()
	mask = causal_mask(64)
	parts = Pair{String, Tuple{Float64, Int}}[]
	time_of(f) = measure_latency(f; warmup = 2, iterations = 7).median
	x = first(model.embedding(ids, ps.embedding, st.embedding))
	push!(parts, "Embedding" => (time_of(() -> model.embedding(ids, ps.embedding, st.embedding)), 0))
	vectors = size(x)
	for (l, (block, p)) in enumerate(zip(model.blocks, ps.blocks))
		h = first(block.norm1(x, p.norm1, none))
		push!(parts, "Block $l: norm1" => (time_of(() -> block.norm1(x, p.norm1, none)), 0))
		a = first(block.attention(h, p.attention, none; mask))
		push!(parts, "Block $l: attention" => (time_of(() -> block.attention(h, p.attention, none; mask)),
			count_flops(block.attention, vectors).flops))
		x = x .+ a
		h = first(block.norm2(x, p.norm2, none))
		push!(parts, "Block $l: norm2" => (time_of(() -> block.norm2(x, p.norm2, none)), 0))
		push!(parts, "Block $l: MLP" => (time_of(() -> block.mlp(h, p.mlp, none)), count_flops(block.mlp, vectors).flops))
		x = x .+ first(block.mlp(h, p.mlp, none))
	end
	push!(parts, "Final norm" => (time_of(() -> model.norm(x, ps.norm, none)), 0))
	h = first(model.norm(x, ps.norm, none))
	flat = reshape(h, 128, :)
	push!(parts, "Head" => (time_of(() -> model.head(flat, ps.head, none)), count_flops(model.head, size(flat)).flops))
	total_time = sum(first(last(part)) for part in parts)
	total_flops = sum(last(last(part)) for part in parts)
	println(rpad("Part", 22), lpad("Time (ms)", 11), lpad("Time", 8), lpad("Operations", 12))
	for (name, (milliseconds, flops)) in parts
		println(rpad(name, 22), lpad(round(milliseconds; digits = 2), 11),
			lpad(string(round(100milliseconds / total_time; digits = 1), "%"), 8),
			lpad(string(round(100flops / total_flops; digits = 1), "%"), 12))
	end
	println("Whole model: ", round(measure_latency(() -> model(ids, ps, st); warmup = 1, iterations = 5).median;
		digits = 1), " ms; the parts: ", round(total_time; digits = 1), " ms")
end

analyze_time_by_part()

# %% [markdown]
#=
**What the measurement shows**: here the time followed the operations: the two MLPs took 64.4% of the time for 57.2% of the
operations, the two attentions 28.1% for 35.8%, the head 7.1% for 7.1%, and the five normalisations and the embedding
together 0.4%. With your loop product at about 1 GFLOP/s, every product is so slow that nothing else counts. The whole
model took 422.2 ms, the parts 406.6 ms. Amdahl's law says where to begin: the products. Once they run near the peak
(Module 17), they shrink by a factor near 100, and the normalisations, softmaxes and copies, bound by memory, become a
share worth measuring: the textbook's case in 10.6.1, where the layers with the most operations are not those with the
most time.
=#

# %% [markdown]
#=
### What the Backward Pass Costs

The rule of thumb: a backward pass costs twice the forward, as it computes a gradient for the inputs and one for the
weights of each product, so a training step costs three times a forward pass. The table measures it with
`profile_training`, for a `Linear` layer, Module 09's convolutional network and Module 13's language model.
=#

# %%
function analyze_training_cost()
	println("📊 What the Backward Pass Costs")
	println(rpad("Model", 34), lpad("Forward (ms)", 14), lpad("Training (ms)", 15), lpad("× time", 8),
		lpad("× memory", 10))
	cnn = simple_cnn()
	gpt = GPT(256 => 64; layers = 2, heads = 4, max_length = 32)
	ids = rand(Xoshiro(40), 1:256, 32, 8)
	cases = (("Linear(512 => 512), 64 columns", Linear(512 => 512), randn(Xoshiro(41), Float32, 512, 64),
			y -> sum_along(y)),
		("simple_cnn, 8 images", cnn, randn(Xoshiro(42), Float32, 32, 32, 3, 8), y -> sum_along(y)),
		("GPT, D = 64, 8 × 32 tokens", gpt, ids, y -> next_token_loss(y, ids)))
	for (name, layer, x, loss) in cases
		ps, st = setup(Xoshiro(43), layer)
		t = profile_training(layer, ps, st, x, loss; iterations = 5)
		println(rpad(name, 34), lpad(round(t.forward_ms; digits = 2), 14), lpad(round(t.training_ms; digits = 2), 15),
			lpad(round(t.time_ratio; digits = 2), 8), lpad(round(t.memory_ratio; digits = 2), 10))
	end
end

analyze_training_cost()

# %% [markdown]
#=
**What the measurement shows**: a training step cost 2.86 times the forward pass for the `Linear` layer, 2.88 for the
language model and 3.56 for the convolutional network: the rule of 3 held, within the noise. The memory varied more:
the training step allocated 11.0 times the forward's bytes for the `Linear` layer, whose forward allocates only its
output while the backward pass records each operation and makes a gradient for each array; 3.0 for the language model;
and 2.0 for the convolutional network, whose forward already allocates much.
=#

# %% [markdown]
#=
### How Much a Measurement Moves

The same call, a `Linear(512 => 512)` on 32 columns, timed 200 times after warm-up: the spread of the runs is the
noise every comparison of Modules 15 to 19 must be larger than.
=#

# %%
function analyze_measurement_noise()
	println("📊 How Much a Measurement Moves (200 runs of the same call)")
	layer = Linear(512 => 512)
	ps, st = setup(Xoshiro(50), layer)
	x = randn(Xoshiro(51), Float32, 512, 32)
	for round_number in 1:3
		l = measure_latency(() -> layer(x, ps, st); warmup = 10, iterations = 200)
		println("Series ", round_number, ": minimum ", round(l.minimum; digits = 3), " ms, median ", round(l.median;
			digits = 3), " ms, maximum ", round(l.maximum; digits = 3), " ms, maximum ÷ minimum ",
			round(l.maximum / l.minimum; digits = 1))
	end
	steps = map(1:1000) do _
		start = time_ns()
		now = time_ns()
		while now == start
			now = time_ns()
		end
		now - start
	end
	println("The smallest step of the clock: ", minimum(steps), " ns")
end

analyze_measurement_noise()

# %% [markdown]
#=
**What the measurement shows**: in three series of 200 runs, taken while the machine was busy with other work, the minimum
stayed between 14.2 and 15.7 ms; the median moved from 19.6 to 25.3 ms, by 29%; the maximum reached 379.2 ms, 24 times
the minimum. An earlier run of the same analysis, on a quieter machine, gave medians of 11.1 to 11.6 ms and a maximum 1.3
to 4.2 times the minimum. A difference smaller than the movement of the median cannot be told from the noise; the
minimum, which interruptions only lengthen, moves least, and is what 📊's roofline used. The smallest step of
`time_ns` was 41 ns: the clock is not the limit.
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again; then the profile of each of the course's models: a `Sequential` of `Linear` layers, Module 09's
network, Module 13's language model, with the counts the formulas give and rates that are positive and finite.
=#

# %% test
function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_count_flops()
	test_unit_arithmetic_intensity()
	test_unit_measurements()
	test_unit_profile()
	println("Running integration scenarios...")
	gpt = GPT(64 => 32; layers = 2, heads = 4, max_length = 16)
	cases = ((Sequential(Linear(64 => 128, relu), Linear(128 => 10)), randn(Xoshiro(60), Float32, 64, 8),
			2 * (64 * 128 + 128 * 10) * 8),
		(simple_cnn(), randn(Xoshiro(61), Float32, 32, 32, 3, 2), 2 * 3_284_992),
		(gpt, rand(Xoshiro(62), 1:64, 16, 2), count_flops(gpt, (16, 2)).flops))
	for (model, x, flops) in cases
		ps, st = setup(Xoshiro(63), model)
		p = profile(model, ps, st, x; iterations = 5)
		@assert p.flops == flops && p.parameters == parameter_count(model) && p.parameter_bytes == 4p.parameters
		@assert isfinite(p.gflops_per_second) && p.gflops_per_second > 0 && p.allocated_bytes > 0
	end
	println("  ✓ A chain of Linear layers, simple_cnn and GPT profiled")
	@assert training_memory(parameter_count(gpt)).total == 16 * parameter_count(gpt)
	println("  ✓ The memory of training the language model with Adam: 16 bytes a parameter")
	println("🎉 ALL TESTS PASSED! Module 14 is complete.")
end

test_module()

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: Operations and Hardware

**Question**: a `Linear(1024 => 1024)` at a batch of 32. How many FLOPs? What is its intensity, counting the weights
only? On an A100 (19.5 TFLOP/s in Float32, 2,039 GB/s, a ridge near 9.6 FLOP/byte), which bound, and what rate at best?

**Consider**:
- $2 \times 1024^2 \times 32 = 67.1$ million; $67.1\text{ M} / 4.19\text{ MB} = 16$ FLOP/byte: above the ridge
- At a batch of 1, 0.5 FLOP/byte: $0.5 \times 2{,}039 = 1{,}020$ GFLOP/s at most, 5% of the peak
- 📊 placed the same layer on your machine's roofline

### Question 2: Memory and Precision

**Question**: a model of 125 million parameters, trained with Adam in Float32: how much memory before activations?
In 16-bit numbers for the weights and gradients, with Adam's moments and a master copy of the weights kept in Float32?

**Consider**:
- `training_memory(125_000_000)`: 2 GB, 16 bytes a parameter
- Mixed precision: 2 + 2 bytes for the 16-bit weights and gradients, 4 for the master weights, 8 for the moments: still
  16 bytes a parameter, as the textbook's 8.5 points out; what shrinks is the activations and the time

### Question 3: Where the Time Goes

**Question**: in 📊's language model, the time followed the operations. If the products ran 100 times faster, as
BLAS's do, what share would the normalisations, the softmaxes and the copies take?

**Consider**:
- The normalisations do no counted operation and still take time: they read and write every activation
- Your attention's permutations, masks and softmax: memory, not multiply-adds
- Amdahl's law: once the products are fast, the parts bound by memory are what is left

### Question 4: The Cost of Measuring

**Question**: how many runs does a comparison of two versions need, if their difference is 5%?

**Consider**:
- 📊's spread: the maximum was several times the minimum on a busy machine; the median moved less
- Warm-up removes compilation and cold caches; it cannot remove other programs
- Module 19 adds repeated series, confidence intervals, and comparisons that say when a difference is real

After these, consider: what surprised you most? Which trade-offs did you meet, operations or bytes, the median or the
minimum?
=#

# %% [markdown]
#=
## ⭐ Aha Moment: Know Your Model

**What you built:** instruments: counts of parameters and operations, a roofline, median times, allocations.

**Why it matters:** you cannot change well what you have not measured. Three models of the course, profiled: the
operations they need, the time they take, and the rate they reach, far below your machine's peak.
=#

# %%
function demo_profiling()
	println("🎯 AHA MOMENT: Know Your Model")
	println(rpad("Model", 30), lpad("Parameters", 12), lpad("MFLOP", 10), lpad("ms", 9), lpad("GFLOP/s", 10),
		lpad("Allocated (MB)", 16))
	cases = (("MLP 784 → 256 → 10, 32 images", Sequential(Linear(784 => 256, relu), Linear(256 => 10)),
			randn(Xoshiro(70), Float32, 784, 32)),
		("simple_cnn, 8 images", simple_cnn(), randn(Xoshiro(71), Float32, 32, 32, 3, 8)),
		("GPT, D = 128, 8 × 64 tokens", GPT(256 => 128; layers = 2, heads = 4, max_length = 64),
			rand(Xoshiro(72), 1:256, 64, 8)))
	for (name, model, x) in cases
		ps, st = setup(Xoshiro(73), model)
		p = profile(model, ps, st, x; iterations = 5)
		println(rpad(name, 30), lpad(p.parameters, 12), lpad(round(p.flops / 1e6; digits = 1), 10),
			lpad(round(p.latency_ms; digits = 2), 9), lpad(round(p.gflops_per_second; digits = 2), 10),
			lpad(round(p.allocated_bytes / 1e6; digits = 1), 16))
	end
	println("✨ Every later module starts from numbers like these!")
end

demo_profiling()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Profiling

Congratulations! You have built the instruments the rest of the course measures with.

### Key Accomplishments
- `count_flops` for `Linear`, `Conv2d` and `Sequential`, and for the layers of the transformer
- `arithmetic_intensity`, which places a computation against a ridge point
- `measure_latency`, the median of warm runs, `measure_allocations` and `parameter_bytes`
- `training_memory`, `profile`, `profile_training`, `quick_profile` and `weight_distribution`
- All tests pass (`test_module()`), up to profiles of three of the course's models

### Systems Insights Discovered
- **The roofline of your machine**: a ridge of 3.7 FLOP/byte; a `Linear` layer at a batch of 1 was bound by memory, from 16 by arithmetic; your loop `matmul` ran about 200 times below BLAS
- **Where the time goes**: with your loop product, the time followed the operations, the MLPs 64.4% of it; the normalisations' share will show once the products are fast
- **The backward pass**: a training step cost 2.86 to 3.56 times a forward pass, and allocated 2.0 to 11.0 times as much
- **Noise**: the median of the same call moved by 29% on a busy machine; the minimum by 10%

### Ready for Next Steps
You can now say where a model's time and memory go.

**Next**: Module 15 makes the weights smaller, from 32 bits to 8, and measures what that saves and what it costs in
accuracy.
=#
