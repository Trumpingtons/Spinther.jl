# Module 03 of Spinther: Layers.
# The source of notebooks/03_layers.ipynb, src/layers.jl and test/modules/03_layers.jl, written from it by
# scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 03: Layers

Welcome to Module 03! You are about to build the layers that networks are made of: a linear layer, with its weights
and its bias, dropout, and a container that chains layers into a network.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 03: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: Tensors (Module 01) and activations (Module 02).
**You'll Build**: `Linear`, `Dropout` and `Sequential`, with their parameters and their state kept apart from them,
as Lux keeps them.
**You'll Enable**: The losses of Module 04, which measure how wrong a network's output is, and the training of
Modules 06 to 08.

**Connection Map**:
```
Activations (Module 02) → Layers → Losses (Module 04)
(non-linearity)          (networks) (error)
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Write a linear layer, $\mathbf{y} = \mathbf{W}\mathbf{x} + \mathbf{b}$, and initialise its weights so that the
   signal neither grows nor vanishes
2. Write dropout, which zeroes units at random while training and does nothing at inference
3. Keep a layer's parameters and its state apart from the layer, as Julia's Lux does, and know why
4. Chain layers into a network, and count its parameters and the memory they take
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/03_layers.ipynb`.
**Building Side:** The same code is in the package, in `src/layers.jl`.

```julia
using Spinther   # Linear, Dropout, Sequential, setup, trainmode, testmode, and Modules 01 and 02
```

**Why this matters:**
- **Learning:** the parts of every network, with what they cost in memory and in time
- **Building:** Module 04's losses take the output of these layers, and Module 07's optimisers update their parameters
- **Comparison:** the interface is Lux's, so that what you write here reads as Lux does: `Linear` is Lux's `Dense`,
  `Sequential` its `Chain`, and `setup`, `trainmode` and `testmode` are Lux's own names
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: Modules 01 (Tensor) and 02 (Activations).

**External Dependencies**: Julia's standard library `Random`, for the random numbers of the initial weights and of
dropout, drawn from a generator you pass, so that every result can be repeated.

**Spinther Dependencies**: `tensor`, `add`, `multiply`, `matmul`, `memory_footprint` and `BYTES_PER_FLOAT32` of
Module 01, and `relu`, `sigmoid` and `softmax` of Module 02, from the package, so that this module works whether or
not you finished those.

**Dependency Flow**:
```
Module 01 (Tensor) → Module 02 (Activations) → Module 03 (Layers) → Module 04 (Losses)
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **5.3.2.3 Layers and connections** and **5.3.3 Parameters** (p. 196): a layer's weight matrix and bias, and how
  its parameters are counted.
- **5.4.5.3 Initialisation and numerical range** (p. 215): Xavier (Glorot) and He initialisation, which keep the
  signal's scale from layer to layer.
- **5.4.6.1 Overfitting, regularisation, and convergence** (p. 225): dropout, and the mask it costs at each step.
- **7.6.2 Mode-dependent behaviour** and **7.6.3 Hierarchical composition and serialisation** (p. 343): a layer
  that acts differently in training and in inference, and models built from layers nested in containers.

In *Speech and Language Processing* (Jurafsky and Martin), draft of 2026-08-19,
[web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/):

- **6.3 Feedforward Neural Networks** (p. 157): layers as weight matrices and bias vectors, in the notation of a
  whole network.
- **6.6.5 More details on learning** (p. 175): dropout.
=#

# %%
using Spinther: tensor, add, multiply, matmul, memory_footprint, BYTES_PER_FLOAT32, relu, sigmoid, softmax
using Random

# %% export
using Random: AbstractRNG, Xoshiro

export Layer, setup, initial_parameters, initial_states, apply, parameter_count, parameter_arrays
export set_training_mode, trainmode, testmode
export Linear, Dropout, should_apply_dropout, dropout_mask, Sequential

# %% [markdown]
#=
## 💡 Introduction: What are Neural Network Layers?

Layers are the building blocks that transform data as it flows through a network. Each has a computation, its
forward pass, and most have numbers to learn, their parameters:

- **Linear layers** apply a learned affine map: $\mathbf{y} = \mathbf{W}\mathbf{x} + \mathbf{b}$
- **Dropout layers** set units to zero at random while training, to regularise
- **Sequential containers** chain layers into one network

The data flows through them one representation after another, each sample a column, the batch last:

$$\mathbf{X} \in \mathbb{R}^{D_0 \times B} \xrightarrow{\text{Layer}_1} \mathbf{H}_1 \in \mathbb{R}^{D_1 \times B}
\xrightarrow{\text{Layer}_2} \mathbf{H}_2 \in \mathbb{R}^{D_2 \times B} \xrightarrow{\text{Layer}_3}
\hat{\mathbf{Y}} \in \mathbb{R}^{C \times B}$$

Linear layers project the representation into a new space, activations bend it, and dropout makes it spread over
many units instead of a few. In a trained network the projections are learned; here they are random, as nothing in
this module changes a weight: Module 07's optimisers will.
=#

# %% [markdown]
#=
## 📐 Foundations: Mathematical Background

### Linear Layer Mathematics

A linear layer computes, for a batch whose samples are the columns of $\mathbf{X}$:

$$\underbrace{\mathbf{W}}_{(D_{\text{out}}, D_{\text{in}})} \times \underbrace{\mathbf{X}}_{(D_{\text{in}}, B)} +
\underbrace{\mathbf{b}}_{(D_{\text{out}},)} = \underbrace{\mathbf{Y}}_{(D_{\text{out}}, B)}$$

**The weight's layout.** With the batch last, a sample is a column $\mathbf{x}$ and the layer is $\mathbf{W}\mathbf{x}$,
so the weight is stored $(D_{\text{out}}, D_{\text{in}})$, as in Lux, Flux and PyTorch. TinyTorch, whose batch is
first, stores it $(D_{\text{in}}, D_{\text{out}})$ and computes $\mathbf{X}\mathbf{W}$: the same arithmetic, the
matrix transposed. The bias, a vector, is a column in Julia and is added to every column of $\mathbf{W}\mathbf{X}$ by
your broadcasting of Module 01, with nothing to reshape.

### Weight Initialisation: Preserving Signal Variance

The weights start random, to break the symmetry between units (were they equal, every unit would compute the same
thing, and learn the same thing), and scaled, so that the signal neither explodes nor vanishes across the layers:

| Initialisation | Standard deviation $\sigma$ | Made for |
|:---|:---|:---|
| **LeCun (used here)** | $\sqrt{1 / D_{\text{in}}}$ | linear maps, sigmoid: keeps the variance of the output at that of the input |
| **Xavier / Glorot** | $\sqrt{2 / (D_{\text{in}} + D_{\text{out}})}$ | tanh: balances the forward and the backward pass |
| **He / Kaiming** | $\sqrt{2 / D_{\text{in}}}$ | ReLU: makes up for the half of the signal that ReLU sets to zero |

Spinther uses LeCun's, as TinyTorch does: on inputs of mean 0 and variance 1,
$\text{Var}(y_j) = \sum_{i=1}^{D_{\text{in}}} \text{Var}(w_{ji})\,\text{Var}(x_i) = D_{\text{in}} \cdot
\frac{1}{D_{\text{in}}} = 1$. The Systems Analysis section shows what happens when ReLU follows it, eight layers deep.

### Parameter Counting

$$\text{Parameters of Linear}(D_{\text{in}} \Rightarrow D_{\text{out}}) =
\underbrace{D_{\text{out}} \times D_{\text{in}}}_{\mathbf{W}} + \underbrace{D_{\text{out}}}_{\mathbf{b}}$$

$$\text{Linear}(784 \Rightarrow 256): 256 \times 784 + 256 = 200{,}704 + 256 = 200{,}960 \text{ parameters}$$

A classifier of two layers with ReLU between them:
- $\text{Linear}(784 \Rightarrow 256)$: $200{,}960$
- ReLU: $0$
- $\text{Linear}(256 \Rightarrow 10)$: $256 \times 10 + 10 = 2{,}570$
- **Total: $203{,}530$ parameters**, $203{,}530 \times 4$ bytes $\approx 814.1$ KB in `Float32`
=#

# %% [markdown]
#=
## 🏗️ Implementation: Layers in Julia's Own Style

TinyTorch's layers are objects, as PyTorch's are: a `Linear` holds its weight and its bias, and a `training` flag
that `model.train()` and `model.eval()` switch. Julia's Lux, which Spinther's layers follow, keeps three things apart:

| | What it is | Lux | Spinther |
|:---|:---|:---|:---|
| **The layer** | a description: sizes, activation, probability | `Dense(784 => 256, relu)` | `Linear(784 => 256, relu)` |
| **Its parameters** `ps` | the arrays it learns, a `NamedTuple` | `ps.weight`, `ps.bias` | the same |
| **Its state** `st` | what it does not learn but carries: a generator, a training flag | `st.rng`, `st.training` | the same |

```julia
layer = Linear(784 => 256, relu)
ps, st = setup(rng, layer)       # the parameters and the state, made from a random generator
y, st = layer(x, ps, st)         # the forward pass: the output, and the state for the next call
```

**Why keep them apart?**
- A layer called with the same `x`, `ps` and `st` gives the same `y`: a *pure function*. Module 06's automatic
  differentiation, and Julia's own (Enzyme, Zygote), differentiate it with respect to `ps`, an ordinary argument.
- An optimiser (Module 07) updates `ps`, a tree of arrays, without knowing which layer each came from.
- Nothing is hidden: switching to inference is a new state, `testmode(st)`, not a flag changed somewhere inside the
  model.

### The Layer Interface

Every layer is a subtype of `Layer`, Spinther's abstract type, and has three methods, each with a default for layers
that need nothing:

- `initial_parameters(rng, layer)`: its parameters, a `NamedTuple` of arrays (by default none)
- `initial_states(rng, layer)`: its state, a `NamedTuple` (by default none)
- `(layer)(x, ps, st)`: the forward pass, which returns the output and the state

and one more, `parameter_count(layer)`, the number of its parameters, which needs no arrays at all: you can count the
parameters of a model too large to fit in memory. A plain function, such as `relu`, can be put among layers: it has no
parameters and no state, and `apply` calls it on `x` alone.

The training flag lives in the state of the layers that read it, dropout's: `trainmode(st)` and `testmode(st)` give a
new state, with `training` set in every layer of a network, however deep. That walk through the tree of states is
TinyTorch's `set_training_mode`, done on data instead of objects. It is given; read it.
=#

# %% export
"""
    Layer

The abstract type of Spinther's layers. A layer is a description: its parameters and its state are made by
[`setup`](@ref) and passed to it at each call, `y, st = layer(x, ps, st)`.
"""
abstract type Layer end

"""
    initial_parameters(rng, layer)

The parameters of `layer`, a `NamedTuple` of arrays, drawn from the random generator `rng`; none by default.
"""
initial_parameters(::AbstractRNG, ::Union{Layer, Function}) = NamedTuple()

"""
    initial_states(rng, layer)

The state of `layer`, a `NamedTuple`; none by default.
"""
initial_states(::AbstractRNG, ::Union{Layer, Function}) = NamedTuple()

"""
    parameter_count(layer)

The number of parameters of `layer`, counted from its description, without making them; 0 by default.
"""
parameter_count(::Union{Layer, Function}) = 0

"""
    setup(rng, layer)

The parameters and the state of `layer`, `(ps, st)`, drawn from the random generator `rng`: the parameters first.
"""
setup(rng::AbstractRNG, layer) = (initial_parameters(rng, layer), initial_states(rng, layer))

"""
    apply(layer, x, ps, st)

The forward pass of `layer` on `x`: `(y, st)`. A function, such as `relu`, is applied to `x` and leaves the state as it
was.
"""
apply(layer::Layer, x, ps, st) = layer(x, ps, st)
apply(f::Function, x, ps, st) = (f(x), st)

function (layer::Layer)(x, ps, st)
	throw(ArgumentError(
		"No forward pass for $(typeof(layer))\n" *
		"  ❌ A layer needs a method (layer::$(nameof(typeof(layer))))(x, ps, st)\n" *
		"  💡 The forward pass says how the layer transforms x with its parameters ps and its state st\n" *
		"  🔧 Define it, returning the output and the state: return y, st"))
end

"""
    parameter_arrays(ps)

The arrays of the parameters `ps`, a `NamedTuple` of arrays, of `NamedTuple`s and of tuples (a stack of blocks), in
their order: the arrays themselves, not copies, so that changing them changes `ps`.
"""
parameter_arrays(ps) = collect_arrays!(AbstractArray[], ps)

collect_arrays!(arrays, x::AbstractArray) = push!(arrays, x)
function collect_arrays!(arrays, x::Union{NamedTuple, Tuple})
	foreach(value -> collect_arrays!(arrays, value), x)
	return arrays
end

"""
    set_training_mode(st, training)

The state `st` with `training` set to `training` wherever it is, in every layer of a network, however deep.
"""
function set_training_mode(st::NamedTuple, training::Bool)
	values = map(keys(st), Tuple(st)) do key, value
		key === :training ? training : value isa NamedTuple ? set_training_mode(value, training) : value
	end
	return NamedTuple{keys(st)}(values)
end

"""
    trainmode(st)

The state `st` for training: dropout drops.
"""
trainmode(st::NamedTuple) = set_training_mode(st, true)

"""
    testmode(st)

The state `st` for inference: dropout passes its input through.
"""
testmode(st::NamedTuple) = set_training_mode(st, false)

# %% [markdown]
#=
### Linear Layer: The Foundation of Neural Networks

A linear layer, which Lux calls `Dense` and others *fully connected*, applies an affine map, and then, if it is given
one, an activation:

$$\mathbf{y} = f(\mathbf{W}\mathbf{x} + \mathbf{b})$$

- $\mathbf{x} \in \mathbb{R}^{D_{\text{in}}}$: a sample, or $\mathbf{X} \in \mathbb{R}^{D_{\text{in}} \times B}$, a
  batch of them as columns
- $\mathbf{W} \in \mathbb{R}^{D_{\text{out}} \times D_{\text{in}}}$: the weights
- $\mathbf{b} \in \mathbb{R}^{D_{\text{out}}}$: the bias, added to each column
- $f$: an activation of Module 02, applied to the whole tensor, or `identity`, the default

Each row $j$ of $\mathbf{W}$ is a detector: $y_j = \sum_i w_{ji}\,x_i + b_j$ is large when $\mathbf{x}$ looks like
that row.

$$\begin{matrix}
\mathbf{W} & \times & \mathbf{X} & + & \mathbf{b} & = & \mathbf{Y} \\
[D_{\text{out}}, D_{\text{in}}] & & [D_{\text{in}}, B] & & [D_{\text{out}}] & & [D_{\text{out}}, B] \\
[10, 784] & \times & [784, 32] & + & [10] & = & [10, 32]
\end{matrix}$$

### Memory Footprint: Linear(784 ⇒ 256)

| Parameter | Size | Elements | Bytes in `Float32` |
|:---|:---|:---|:---|
| **Weight $\mathbf{W}$** | $(256, 784)$ | $200{,}704$ | $802.82$ KB |
| **Bias $\mathbf{b}$** | $(256,)$ | $256$ | $1.02$ KB |
| **Total** | | **$200{,}960$** | **$803.84$ KB** |

Every KB and MB of this module is decimal, 1 KB = 1000 bytes, as disk and network makers count. Divided by 1024
instead, the same weight is 784.0 KiB: the same bytes, another name.

The struct and its constructor, `Linear(784 => 256, relu; bias = true)`, which is Lux's, are given. You write its three
methods.
=#

# %% export
"""
    Linear(in => out, activation = identity; bias = true)

A linear layer: `activation(W * x + b)`, with weight `W` of size `(out, in)` and bias `b` of length `out`, or no bias.
`x` is a sample, a vector of length `in`, or a batch of them, the columns of a matrix. Lux calls it `Dense`.

```julia
layer = Linear(784 => 256, relu)
ps, st = setup(Xoshiro(1), layer)    # ps.weight, 256 × 784; ps.bias, 256
y, st = layer(x, ps, st)             # x of size (784, batch); y of size (256, batch)
```
"""
struct Linear{F} <: Layer
	in_features::Int
	out_features::Int
	activation::F
	use_bias::Bool
end

function Linear(mapping::Pair{<:Integer, <:Integer}, activation = identity; bias::Bool = true)
	return Linear(Int(first(mapping)), Int(last(mapping)), activation, bias)
end

function Base.show(io::IO, layer::Linear)
	print(io, "Linear(", layer.in_features, " => ", layer.out_features)
	layer.activation === identity || print(io, ", ", nameof(layer.activation))
	layer.use_bias || print(io, "; bias = false")
	print(io, ")")
end

"""
    initial_parameters(rng, layer::Linear)

The weight of `layer`, of size `(out, in)`, drawn from a normal distribution of standard deviation `sqrt(1 / in)`
(LeCun's initialisation), and its bias, zeros, unless the layer has none.

TODO: Make the weight and the bias.

APPROACH:
1. `scale = sqrt(1 / in)`, a `Float32`
2. `weight = randn(rng, Float32, out, in) .* scale`
3. With a bias, return `(weight = weight, bias = zeros(Float32, out))`; without, `(weight = weight,)`

EXAMPLE:
```julia
julia> ps = initial_parameters(Xoshiro(1), Linear(784 => 10));
julia> size(ps.weight), size(ps.bias)
((10, 784), (10,))
```

HINT: `(; weight)` is the `NamedTuple` `(weight = weight,)`.
"""
function initial_parameters(rng::AbstractRNG, layer::Linear)
	# BEGIN SOLUTION
	scale = sqrt(1.0f0 / layer.in_features)
	weight = randn(rng, Float32, layer.out_features, layer.in_features) .* scale
	layer.use_bias || return (; weight)
	return (; weight, bias = zeros(Float32, layer.out_features))
	# END SOLUTION
end

"""
    (layer::Linear)(x, ps, st)

The forward pass: `activation(W * x + b)` and the state, unchanged.

TODO: Compute the layer's output with your `matmul` and `add`.

APPROACH:
1. `y = matmul(ps.weight, x)`
2. With a bias, `y = add(y, ps.bias)`: broadcasting adds it to each column
3. Return `layer.activation(y), st`

EXAMPLE:
```julia
julia> layer = Linear(3 => 2);
julia> ps = (weight = Float32[1 0 0; 0 1 1], bias = Float32[10, 20]);
julia> first(layer(Float32[1, 2, 3], ps, NamedTuple()))
2-element Vector{Float32}:
 11.0
 25.0
```

HINT: The activation is applied to the whole tensor: each of Module 02 has a method for a tensor.
"""
function (layer::Linear)(x, ps, st)
	size(x, 1) == layer.in_features || throw(DimensionMismatch(
		"$(layer) expects $(layer.in_features) features, got $(size(x, 1))\n" *
		"  ❌ Input of size $(size(x))\n" *
		"  💡 Each sample is a column: its features run down the first dimension, the batch is the last\n" *
		"  🔧 Pass the input as (features, batch); a (batch, features) input needs transpose_dims"))
	# BEGIN SOLUTION
	y = matmul(ps.weight, x)
	if layer.use_bias
		y = add(y, ps.bias)
	end
	return layer.activation(y), st
	# END SOLUTION
end

"""
    parameter_count(layer::Linear)

The number of parameters of `layer`: `out × in` weights, and `out` biases if it has a bias.

TODO: Count them from the layer's sizes, without making them.
"""
function parameter_count(layer::Linear)
	# BEGIN SOLUTION
	return layer.out_features * layer.in_features + (layer.use_bias ? layer.out_features : 0)
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Linear Layer

**What we're testing**: the sizes and the scale of the initial weights, the forward pass, the bias, the activation
**Why it matters**: every network of the course is made of these
**Expected**: a weight of size $(256, 784)$ and standard deviation $\sqrt{1/784}$, zero biases, Julia's own
`W * x .+ b`
=#

# %% test
using Random: Xoshiro

function test_unit_linear_layer()
	println("🧪 Unit Test: Linear Layer...")
	rng = Xoshiro(3)
	layer = Linear(784 => 256)
	@assert layer.in_features == 784 && layer.out_features == 256 && layer.use_bias
	ps, st = setup(rng, layer)
	@assert size(ps.weight) == (256, 784) && size(ps.bias) == (256,) && eltype(ps.weight) == Float32
	spread = sqrt(sum(abs2, ps.weight) / length(ps.weight))
	expected = sqrt(1 / 784)
	@assert 0.95 * expected < spread < 1.05 * expected "Weight scale $(spread), not close to sqrt(1/784) = $(expected)"
	@assert all(iszero, ps.bias) "Biases start at zero"
	@assert st == NamedTuple()
	x = randn(rng, Float32, 784, 32)
	y, st_after = layer(x, ps, st)
	@assert size(y) == (256, 32) && y ≈ ps.weight * x .+ ps.bias
	@assert st_after == st
	ps_no_bias, _ = setup(rng, Linear(10 => 5; bias = false))
	@assert keys(ps_no_bias) == (:weight,)
	with_relu = Linear(3 => 2, relu)
	ps_relu = (weight = Float32[1 -1 0; -1 1 0], bias = Float32[0.5, -0.5])
	@assert first(with_relu(Float32[2, 1, 7], ps_relu, NamedTuple())) == Float32[1.5, 0]
	@assert sprint(show, with_relu) == "Linear(3 => 2, relu)"
	println("✅ Linear layer works correctly!")
end

test_unit_linear_layer()

# %% [markdown]
#=
### 🧪 Unit Test: Linear Edge Cases

**What we're testing**: one sample as a vector, a batch of one, an empty batch, large weights, an input of the wrong
size, no bias
**Why it matters**: edge cases are where a layer that works stops working, often at the last, smaller batch of a dataset
**Expected**: the right size at every edge, and a clear error for an input of the wrong size
=#

# %% test
function test_unit_edge_cases_linear()
	println("🧪 Unit Test: Linear Edge Cases...")
	rng = Xoshiro(4)
	layer = Linear(10 => 5)
	ps, st = setup(rng, layer)
	@assert size(first(layer(randn(rng, Float32, 10), ps, st))) == (5,) "One sample, a vector"
	@assert size(first(layer(randn(rng, Float32, 10, 1), ps, st))) == (5, 1) "A batch of one"
	@assert size(first(layer(zeros(Float32, 10, 0), ps, st))) == (5, 0) "An empty batch"
	large = (weight = fill(100.0f0, 5, 10), bias = zeros(Float32, 5))
	@assert first(layer(ones(Float32, 10), large, st)) == fill(1000.0f0, 5) "Ten inputs of 1 times ten weights of 100"
	wrong_size = try
		layer(randn(rng, Float32, 7, 4), ps, st)
		false
	catch error
		error isa DimensionMismatch && occursin("expects 10 features", sprint(showerror, error))
	end
	@assert wrong_size "An input of 7 features must be refused by a layer of 10"
	no_bias = Linear(10 => 5; bias = false)
	ps_no_bias, _ = setup(rng, no_bias)
	x = randn(rng, Float32, 10, 4)
	@assert first(no_bias(x, ps_no_bias, st)) ≈ ps_no_bias.weight * x
	println("✅ Edge cases handled correctly!")
end

test_unit_edge_cases_linear()

# %% [markdown]
#=
### 🧪 Unit Test: Linear Parameter Count

**What we're testing**: `parameter_count`, against the arrays that `setup` makes
**Why it matters**: the count says how much memory a model takes before you make it; and an optimiser trains exactly
the arrays of `ps`, so a parameter missing from them never learns
**Expected**: $10 \times 5 + 5 = 55$; $50$ without a bias; $200{,}960$ for $\text{Linear}(784 \Rightarrow 256)$
=#

# %% test
function test_unit_parameter_count_linear()
	println("🧪 Unit Test: Linear Parameter Count...")
	@assert parameter_count(Linear(10 => 5)) == 55
	@assert parameter_count(Linear(10 => 5; bias = false)) == 50
	@assert parameter_count(Linear(784 => 256)) == 200_960
	ps, _ = setup(Xoshiro(5), Linear(10 => 5))
	arrays = parameter_arrays(ps)
	@assert length(arrays) == 2 && arrays[1] === ps.weight && arrays[2] === ps.bias
	@assert sum(length, arrays) == parameter_count(Linear(10 => 5))
	println("✅ Parameter count works correctly!")
end

test_unit_parameter_count_linear()

# %% [markdown]
#=
### Dropout Layer: Preventing Co-Adaptation

Dropout (Srivastava and others, 2014) sets each unit to zero with probability $p$ while training, so that no unit can
count on another being there: units cannot co-adapt, and the network cannot memorise the noise of its training set.

### Inverted Dropout

Each element is kept with probability $1 - p$, and those kept are scaled by $\frac{1}{1 - p}$ while training:

$$\mathbf{m} \sim \text{Bernoulli}(1 - p), \quad \hat{\mathbf{m}} = \frac{\mathbf{m}}{1 - p}, \qquad
\mathbf{y}_{\text{train}} = \mathbf{x} \odot \hat{\mathbf{m}}, \quad
\mathbb{E}[\mathbf{y}_{\text{train}}] = \mathbf{x} \odot \frac{\mathbb{E}[\mathbf{m}]}{1 - p} = \mathbf{x}$$

$$\mathbf{y}_{\text{test}} = \mathbf{x}$$

Since $\mathbb{E}[\mathbf{y}_{\text{train}}] = \mathbf{y}_{\text{test}}$, nothing is done at inference: dropout is the
identity there, and costs nothing.

### Training and Inference, $p = 0.5$, Scale $2$

$$\mathbf{x} = \begin{bmatrix} 1 & 2 & 3 & 4 & 5 & 6 & 7 & 8 \end{bmatrix}, \qquad
\hat{\mathbf{m}} = \begin{bmatrix} 2 & 0 & 2 & 0 & 2 & 2 & 0 & 2 \end{bmatrix}$$

$$\mathbf{y}_{\text{train}} = \begin{bmatrix} 2 & 0 & 6 & 0 & 10 & 12 & 0 & 16 \end{bmatrix}, \qquad
\mathbf{y}_{\text{test}} = \mathbf{x}$$

| Mode | Output | Expectation | Memory |
|:---|:---|:---|:---|
| **Training**, `trainmode(st)` | $\mathbf{x} \odot \frac{\mathbf{m}}{1 - p}$ | $\mathbf{x}$ | input, mask and output: three tensors of one size |
| **Inference**, `testmode(st)` | $\mathbf{x}$ | $\mathbf{x}$ | none: no mask is made |

### Randomness, Explicitly

Dropout's mask is random: where do its random numbers come from? In TinyTorch, from a generator shared by the module.
In Lux's style, from one that the layer's state carries, `st.rng`: the forward pass draws from a copy of it and
returns that copy, advanced, in the new state. The same `x`, `ps` and `st` give the same mask, so a result can always
be repeated; to get a new mask at the next step, pass the state that the last call returned:

```julia
y, st = dropout(x, ps, st)     # the next call, with this st, draws a new mask
```

The struct, its state and its constructor's check are yours to write in part: the constructor's check, then three
methods.
=#

# %% export
"""
    Dropout(p = 0.5)

Dropout: while training, each element of the input set to zero with probability `p` and the others scaled by
`1 / (1 - p)`; at inference, the input unchanged. Its state holds its random generator and its training flag.

```julia
dropout = Dropout(0.5)
ps, st = setup(Xoshiro(1), dropout)
y, st = dropout(x, ps, st)              # training: some elements zero, the others doubled
y, _ = dropout(x, ps, testmode(st))     # inference: y is x
```
"""
struct Dropout <: Layer
	p::Float32
	function Dropout(p::Real = 0.5)
		# BEGIN SOLUTION
		0 <= p <= 1 || throw(ArgumentError(
			"Invalid dropout probability: $(p)\n" *
			"  ❌ p must be between 0 and 1\n" *
			"  💡 p is the probability of DROPPING a unit, not of keeping it: 0 keeps all, 1 drops all\n" *
			"  🔧 Common values: Dropout(0.1), light; Dropout(0.3), moderate; Dropout(0.5), strong"))
		# END SOLUTION
		return new(Float32(p))
	end
end

Base.show(io::IO, dropout::Dropout) = print(io, "Dropout(", dropout.p, ")")

"""
    initial_states(rng, dropout::Dropout)

The state of a dropout layer: a random generator of its own, seeded from `rng`, and `training = true`.
"""
initial_states(rng::AbstractRNG, ::Dropout) = (rng = Xoshiro(rand(rng, UInt64)), training = true)

"""
    should_apply_dropout(dropout, training)

Whether `dropout` changes its input: only while training, and only when `p > 0`.

TODO: Return `true` only when both hold.

EXAMPLE:
```julia
julia> should_apply_dropout(Dropout(0.5), true), should_apply_dropout(Dropout(0.5), false)
(true, false)
```
"""
function should_apply_dropout(dropout::Dropout, training::Bool)
	# BEGIN SOLUTION
	return training && dropout.p > 0
	# END SOLUTION
end

"""
    dropout_mask(rng, dropout, dims)

A mask of size `dims` drawn from `rng`: each element `1 / (1 - p)` with probability `1 - p`, and 0 otherwise.

```
p = 0.5, so keep = 0.5 and scale = 2:
uniform draws:  [0.3,  0.8,  0.1,  0.6]
draw < keep?    [yes,  no,   yes,  no ]
mask:           [2.0,  0.0,  2.0,  0.0]
```

TODO: Make the scaled mask.

APPROACH:
1. `keep = 1 - p` and `scale = 1 / keep`
2. Draw uniform numbers in [0, 1): `rand(rng, Float32, dims)`
3. Map each draw `u` to `scale` if `u < keep`, to `0` otherwise

EXAMPLE:
```julia
julia> size(dropout_mask(Xoshiro(1), Dropout(0.5), (4, 3)))
(4, 3)
```

HINT: Map each draw with a condition, `u < keep ? scale : 0.0f0`, rather than multiply the comparison by `scale`: at
`p = 1`, `scale` is `Inf`, and `0 * Inf` is `NaN`, where the condition gives 0.
"""
function dropout_mask(rng::AbstractRNG, dropout::Dropout, dims::Tuple)
	# BEGIN SOLUTION
	keep = 1.0f0 - dropout.p
	scale = 1.0f0 / keep
	return map(u -> u < keep ? scale : 0.0f0, rand(rng, Float32, dims))
	# END SOLUTION
end

"""
    (dropout::Dropout)(x, ps, st)

The forward pass: `x` itself when dropout does not apply; otherwise `x` times a mask drawn from a copy of `st.rng`, and
the state with that copy, advanced.

TODO: Write the forward pass.

APPROACH:
1. If `should_apply_dropout(dropout, st.training)` is false, return `x, st`
2. `rng = copy(st.rng)`, so that the state passed in is not changed
3. `mask = dropout_mask(rng, dropout, size(x))`
4. Return `multiply(x, mask)` and the state `merge(st, (; rng))`

EXAMPLE:
```julia
julia> dropout = Dropout(0.5); ps, st = setup(Xoshiro(1), dropout);
julia> first(dropout(Float32[1, 2, 3, 4], ps, testmode(st)))
4-element Vector{Float32}:
 1.0
 2.0
 3.0
 4.0
```
"""
function (dropout::Dropout)(x, ps, st)
	# BEGIN SOLUTION
	should_apply_dropout(dropout, st.training) || return x, st
	rng = copy(st.rng)
	mask = dropout_mask(rng, dropout, size(x))
	return multiply(x, mask), merge(st, (; rng))
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Dropout Decision Logic

**What we're testing**: when dropout applies, apart from its randomness
**Why it matters**: one wrong boolean silently turns off the regularisation, or corrupts every prediction
**Expected**: `true` only while training and with $p > 0$
=#

# %% test
function test_unit_should_apply_dropout()
	println("🧪 Unit Test: Dropout Decision Logic...")
	@assert should_apply_dropout(Dropout(0.5), true) === true "Dropout(0.5) applies while training"
	@assert should_apply_dropout(Dropout(0.5), false) === false "Dropout does not apply at inference"
	@assert should_apply_dropout(Dropout(0.0), true) === false "Dropout(0) never applies: there is nothing to drop"
	@assert should_apply_dropout(Dropout(1.0), true) === true "Dropout(1) applies while training"
	@assert should_apply_dropout(Dropout(1.0), false) === false "Even Dropout(1) does not apply at inference"
	println("✅ Dropout decision logic works correctly!")
end

test_unit_should_apply_dropout()

# %% [markdown]
#=
### 🧪 Unit Test: Dropout Mask Generation

The mask is the heart of dropout: each element kept with probability $1 - p$, and scaled by $\frac{1}{1 - p}$.

**What we're testing**: the mask's size, its values, the share it keeps, $p = 1$, and that one generator gives one mask
**Why it matters**: a wrong scale shifts every prediction made at inference
**Expected**: values in $\{0, \frac{1}{1-p}\}$; about half kept at $p = 0.5$, within three standard deviations; all
zero at $p = 1$
=#

# %% test
function test_unit_dropout_mask()
	println("🧪 Unit Test: Dropout Mask Generation...")
	mask = dropout_mask(Xoshiro(7), Dropout(0.5), (1000,))
	@assert size(mask) == (1000,) && eltype(mask) == Float32
	@assert Set(mask) ⊆ Set(Float32[0, 2]) "The values of the mask are 0 and 1 / (1 - 0.5) = 2"
	standard_error = sqrt(1000 * 0.5 * 0.5)
	@assert 500 - 3standard_error < count(!iszero, mask) < 500 + 3standard_error
	mask_30 = dropout_mask(Xoshiro(8), Dropout(0.3), (2000,))
	@assert all(v -> v ≈ 1 / 0.7, filter(!iszero, mask_30)) "Kept values are 1 / (1 - 0.3)"
	@assert 0.6 < count(!iszero, mask_30) / 2000 < 0.8
	@assert all(iszero, dropout_mask(Xoshiro(9), Dropout(1.0), (100,))) "Dropout(1) drops everything, with no NaN"
	@assert dropout_mask(Xoshiro(10), Dropout(0.5), (3, 4)) == dropout_mask(Xoshiro(10), Dropout(0.5), (3, 4))
	println("✅ Dropout mask generation works correctly!")
end

test_unit_dropout_mask()

# %% [markdown]
#=
### 🧪 Unit Test: Dropout Layer

**What we're testing**: the constructor's check, training and inference, $p = 0$ and $p = 1$, the scale of what is
kept, and the state: the same state gives the same mask, the state returned a new one
**Why it matters**: dropout is the one layer of this module that behaves differently while training
**Expected**: the input itself at inference; about half the elements, doubled, at $p = 0.5$
=#

# %% test
function test_unit_dropout_layer()
	println("🧪 Unit Test: Dropout Layer...")
	@assert Dropout(0.5).p == 0.5f0 && Dropout().p == 0.5f0
	refused(p) = try
		Dropout(p)
		false
	catch error
		error isa ArgumentError
	end
	@assert refused(-0.1) && refused(1.1) "A probability outside [0, 1] must be refused"
	dropout = Dropout(0.5)
	ps, st = setup(Xoshiro(7), dropout)
	@assert ps == NamedTuple() && parameter_count(dropout) == 0 "Dropout has no parameters"
	@assert st.training === true && st.rng isa Xoshiro
	x = Float32[1, 2, 3, 4]
	@assert first(dropout(x, ps, testmode(st))) === x "At inference, the input itself"
	_, st_zero = setup(Xoshiro(7), Dropout(0.0))
	@assert first(Dropout(0.0)(x, ps, st_zero)) == x
	_, st_full = setup(Xoshiro(7), Dropout(1.0))
	@assert all(iszero, first(Dropout(1.0)(x, ps, st_full)))
	ones_in = ones(Float32, 1000)
	y, st_next = dropout(ones_in, ps, st)
	standard_error = sqrt(1000 * 0.5 * 0.5)
	@assert 500 - 3standard_error < count(!iszero, y) < 500 + 3standard_error
	@assert all(==(2.0f0), filter(!iszero, y)) "Kept values are scaled by 1 / (1 - 0.5) = 2"
	@assert first(dropout(ones_in, ps, st)) == y "The same state gives the same mask"
	@assert first(dropout(ones_in, ps, st_next)) != y "The state returned gives a new mask"
	println("✅ Dropout layer works correctly!")
end

test_unit_dropout_layer()

# %% [markdown]
#=
## 🏗️ Sequential: Layer Container for Composition

`Sequential`, Lux's `Chain`, calls its layers one after the other. Its parameters are a `NamedTuple` of theirs,
`layer_1`, `layer_2` and so on, and so is its state:

```julia
model = Sequential(Linear(784 => 128, relu), Dropout(0.2), Linear(128 => 10))
ps, st = setup(rng, model)       # ps.layer_1.weight, ps.layer_3.bias, st.layer_2.training, ...
y, st = model(x, ps, st)         # testmode(st) turns off the dropout inside
```

A function can be a layer of it, as `softmax` at the end of a classifier: it has no parameters, and `apply` calls it on
the input alone. A `Sequential` is a layer too, so one can be put inside another.

A `Linear` put twice in a `Sequential` gets two sets of parameters, one for each place: a layer is a description, and
`setup` makes parameters for each place a description is used.

It is given; read it.
=#

# %% export
"""
    Sequential(layers...)

The layers, or functions, called one after the other; its parameters and its state are `NamedTuple`s of theirs, with
the keys `layer_1`, `layer_2`, ... Lux calls it `Chain`.
"""
struct Sequential{T <: Tuple} <: Layer
	layers::T
end

Sequential(layers...) = Sequential(layers)

function Base.show(io::IO, model::Sequential)
	print(io, "Sequential(")
	join(io, (layer isa Function ? string(nameof(layer)) : sprint(show, layer) for layer in model.layers), ", ")
	print(io, ")")
end

"""The keys of the parameters and the state of `model`: `layer_1`, `layer_2`, ..."""
layer_names(model::Sequential) = ntuple(i -> Symbol("layer_", i), length(model.layers))

function initial_parameters(rng::AbstractRNG, model::Sequential)
	return NamedTuple{layer_names(model)}(Tuple([initial_parameters(rng, layer) for layer in model.layers]))
end

function initial_states(rng::AbstractRNG, model::Sequential)
	return NamedTuple{layer_names(model)}(Tuple([initial_states(rng, layer) for layer in model.layers]))
end

parameter_count(model::Sequential) = sum(parameter_count, model.layers; init = 0)

function (model::Sequential)(x, ps, st)
	states = Vector{Any}(undef, length(model.layers))
	for (i, layer) in enumerate(model.layers)
		x, states[i] = apply(layer, x, ps[i], st[i])
	end
	return x, NamedTuple{keys(st)}(Tuple(states))
end

# %% [markdown]
#=
### 🧪 Unit Test: Sequential

**What we're testing**: the parameters and the state of a chain, its forward pass, a function among its layers, a chain
inside a chain, `trainmode` and `testmode` through all of them
**Why it matters**: every network from now on is a chain of layers
**Expected**: at inference, the same output as the layers called by hand
=#

# %% test
function test_unit_sequential()
	println("🧪 Unit Test: Sequential...")
	model = Sequential(Linear(4 => 3, relu), Dropout(0.5), Linear(3 => 2), softmax)
	ps, st = setup(Xoshiro(11), model)
	@assert keys(ps) == (:layer_1, :layer_2, :layer_3, :layer_4)
	@assert size(ps.layer_1.weight) == (3, 4) && ps.layer_2 == NamedTuple() && ps.layer_4 == NamedTuple()
	@assert parameter_count(model) == 4 * 3 + 3 + 3 * 2 + 2 == sum(length, parameter_arrays(ps))
	@assert st.layer_2.training === true
	x = randn(Xoshiro(12), Float32, 4, 5)
	y, st_after = model(x, ps, testmode(st))
	by_hand = softmax(ps.layer_3.weight * relu(ps.layer_1.weight * x .+ ps.layer_1.bias) .+ ps.layer_3.bias)
	@assert size(y) == (2, 5) && y ≈ by_hand "At inference, the chain is its layers called by hand"
	@assert st_after.layer_2.training === false
	@assert first(model(x, ps, st)) != y "While training, dropout changes the output"
	nested = Sequential(Linear(4 => 4), Sequential(Dropout(0.1), Linear(4 => 2)))
	ps_nested, st_nested = setup(Xoshiro(13), nested)
	@assert testmode(st_nested).layer_2.layer_1.training === false
	@assert trainmode(testmode(st_nested)) == st_nested
	twice = Linear(3 => 3)
	ps_twice, _ = setup(Xoshiro(14), Sequential(twice, twice))
	@assert ps_twice.layer_1.weight != ps_twice.layer_2.weight "Each place of a layer gets its own parameters"
	@assert sprint(show, model) == "Sequential(Linear(4 => 3, relu), Dropout(0.5), Linear(3 => 2), softmax)"
	println("✅ Sequential works correctly!")
end

test_unit_sequential()

# %% [markdown]
#=
## 🔧 Integration: Bringing It Together

A multilayer perceptron for MNIST, images of $28 \times 28 = 784$ pixels in 10 classes, a batch of 32:

$$\mathbf{X} \in \mathbb{R}^{784 \times 32} \xrightarrow{\text{Linear}(784 \Rightarrow 256)} \xrightarrow{\text{ReLU}}
\xrightarrow{\text{Dropout}(0.5)} \xrightarrow{\text{Linear}(256 \Rightarrow 128)} \xrightarrow{\text{ReLU}}
\xrightarrow{\text{Dropout}(0.3)} \xrightarrow{\text{Linear}(128 \Rightarrow 10)} \mathbf{Y} \in \mathbb{R}^{10 \times 32}$$

| Layer | Weight | Bias | Parameters | Memory in `Float32` |
|:---|:---|:---|:---|:---|
| `Linear(784 => 256, relu)` | $(256, 784)$ | $(256,)$ | $200{,}704 + 256 = 200{,}960$ | $803.84$ KB |
| `Dropout(0.5)` | | | $0$ | $0$ |
| `Linear(256 => 128, relu)` | $(128, 256)$ | $(128,)$ | $32{,}768 + 128 = 32{,}896$ | $131.58$ KB |
| `Dropout(0.3)` | | | $0$ | $0$ |
| `Linear(128 => 10)` | $(10, 128)$ | $(10,)$ | $1{,}280 + 10 = 1{,}290$ | $5.16$ KB |
| **Total** | | | **$235{,}146$** | **$940.58$ KB** |

The activation is an argument of `Linear`, as in Lux; it could as well be a layer of its own in the chain, `relu`.
=#

# %%
mlp = Sequential(Linear(784 => 256, relu), Dropout(0.5), Linear(256 => 128, relu), Dropout(0.3), Linear(128 => 10))
mlp_ps, mlp_st = setup(Xoshiro(2026), mlp)
images = randn(Xoshiro(1), Float32, 784, 32)
logits, mlp_st = mlp(images, mlp_ps, mlp_st)
println(mlp)
println("Output: ", size(logits), "; parameters: ", parameter_count(mlp), "; ",
	sum(memory_footprint, parameter_arrays(mlp_ps)) / 1000, " KB")

# %% [markdown]
#=
## 📊 Systems Analysis: Memory and Performance

| Memory | Lifetime | Size | Trade-off |
|:---|:---|:---|:---|
| **Parameters** | the whole training | $\sum (D_{\text{out}} D_{\text{in}} + D_{\text{out}}) \times 4$ B | grows with the width and the depth |
| **Activations** | a forward pass, kept for the backward one | $D_\ell \times B \times 4$ B a layer | grows with the batch |
| **Temporaries** | one operation | as the activations, as dropout's mask | the peak, inside a layer |

| Operation | Floating-point operations | Bottleneck |
|:---|:---|:---|
| **Linear** | $2\,B\,D_{\text{in}}\,D_{\text{out}} + B\,D_{\text{out}}$ | computation for large batches; memory for a batch of 1 |
| **A perceptron** | $\sum_\ell 2\,B\,D_{\ell-1}\,D_\ell$ | the reads and writes between layers |
| **Dropout** | $O(B\,D)$: a random number, a comparison, a product | memory: it streams |

First the memory of parameters, counted with `parameter_count`, from the description alone.
=#

# %%
"""`n` with commas between its thousands."""
with_commas(n::Integer) = replace(string(n), r"(?<=\d)(?=(\d{3})+$)" => ",")

function analyze_layer_memory()
	println("📊 Analyzing Layer Memory Usage... (1 KB = 1000 B)")
	println("Layer                        weights        bias       total")
	for (n_in, n_out) in ((784, 256), (256, 256), (256, 10), (2048, 2048))
		layer = Linear(n_in => n_out)
		kb(n) = lpad(string(round(n * BYTES_PER_FLOAT32 / 1000; digits = 2)), 9) * " KB"
		println(rpad(string(layer), 24), kb(n_in * n_out), kb(n_out), kb(parameter_count(layer)))
	end
	println("\n💡 Three layers, 784 → h → h/2 → 10 (1 MB = 1,000,000 B):")
	for h in (128, 256, 512, 1024, 2048)
		model = Sequential(Linear(784 => h, relu), Linear(h => h ÷ 2, relu), Linear(h ÷ 2 => 10))
		n = parameter_count(model)
		println("h = ", lpad(h, 4), ": ", lpad(with_commas(n), 9), " parameters, ",
			round(n * BYTES_PER_FLOAT32 / 1_000_000; digits = 1), " MB")
	end
	model = Sequential(Linear(784 => 2048, relu), Linear(2048 => 1024, relu), Linear(1024 => 10))
	ps, _ = setup(Xoshiro(1), model)
	@assert sum(memory_footprint, parameter_arrays(ps)) == parameter_count(model) * BYTES_PER_FLOAT32
	println("The arrays that setup makes take exactly what the count says.")
end

analyze_layer_memory()

# %% [markdown]
#=
Then time. The forward pass of $\text{Linear}(784 \Rightarrow 256)$ for batches of 1 to 512, with your `matmul` and
with Julia's `W * x`, which calls BLAS, the matrix library that every framework uses (OpenBLAS by default in Julia).
The throughput is samples a second: does a larger batch make each sample cheaper?
=#

# %%
function analyze_layer_performance(batch_sizes = (1, 32, 128, 512))
	println("📊 Analyzing Layer Computational Cost...")
	rng = Xoshiro(11)
	layer = Linear(784 => 256)
	ps, st = setup(rng, layer)
	println("Batch   multiply-adds   floating-point operations (2 per multiply-add, 1 per bias)")
	for batch in batch_sizes
		macs = batch * 784 * 256
		println(lpad(batch, 5), lpad(with_commas(macs), 16), lpad(with_commas(2macs + batch * 256), 16))
	end
	println("\nBatch   your matmul: ms   samples/s    Julia's W * x: ms   samples/s")
	for batch in batch_sizes
		x = randn(rng, Float32, 784, batch)
		layer(x, ps, st); ps.weight * x .+ ps.bias   # compiled before they are timed
		yours = minimum(@elapsed(layer(x, ps, st)) for _ in 1:3)
		blas = minimum(@elapsed(ps.weight * x .+ ps.bias) for _ in 1:20)
		row(t) = lpad(string(round(t * 1000; digits = 3)), 12) * lpad(with_commas(round(Int, batch / t)), 12)
		println(lpad(batch, 5), row(yours), "   ", row(blas))
	end
end

analyze_layer_performance()

# %% [markdown]
#=
**What the measurement shows.** Your `matmul` does the same work for each sample, whatever the batch: its throughput
barely moves. BLAS's grows with the batch, many times over. At a batch of 1 the product is a matrix times a vector:
each of the 200,704 weights is read from memory for one multiply-add, and the time is that of reading 803 KB. At a
batch of 512 each weight, once read, serves 512 samples, and BLAS keeps blocks of the matrices in the processor's
caches and registers while it uses them, with vector instructions, on several cores. That is why networks are trained
in batches, and why serving one request at a time wastes most of a processor's arithmetic. Module 01's systems
analysis, rows against columns, was the first step to it; the modules on acceleration, at the end of the course,
take the rest.

Last, initialisation. Eight layers of $\text{Linear}(256 \Rightarrow 256, \text{relu})$ on inputs of mean 0 and
variance 1: the mean of the squares of the signal after each layer, with LeCun's initialisation and with He's.
=#

# %%
function analyze_initialization(depth = 8, width = 256, batch = 256)
	println("📊 Analyzing Signal Across Layers...")
	x = randn(Xoshiro(5), Float32, width, batch)
	mean_square(h) = sum(abs2, h) / length(h)
	for (name, gain) in (("LeCun, sqrt(1/n)", 1.0f0), ("He, sqrt(2/n)   ", 2.0f0))
		model = Sequential(ntuple(_ -> Linear(width => width, relu), depth)...)
		ps, st = setup(Xoshiro(6), model)
		for array in parameter_arrays(ps)
			ndims(array) == 2 && (array .*= sqrt(gain))   # He's weights are LeCun's times sqrt(2)
		end
		h = x
		powers = [mean_square(h)]
		for i in 1:depth
			h, _ = apply(model.layers[i], h, ps[i], st[i])
			push!(powers, mean_square(h))
		end
		println(name, ": ", join((string(round(p; sigdigits = 2)) for p in powers), " → "))
	end
end

analyze_initialization()

# %% [markdown]
#=
**What the measurement shows.** LeCun's scale keeps the signal through a linear map, which is what it was derived for;
ReLU then sets half of it to zero, and halves its mean square. Eight such layers leave $0.5^8 \approx 0.004$ of it: the
signal fades, and so, in Module 06, will the gradients. He's scale, $\sqrt{2}$ times larger, gives back the factor that
ReLU takes, and the signal stays near its size through every layer. Initialisation is not cosmetic: that factor of 2 is the
whole reason He's initialisation exists.
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again, then a network built by hand and as a chain.
=#

# %% test
function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_linear_layer()
	test_unit_edge_cases_linear()
	test_unit_parameter_count_linear()
	test_unit_should_apply_dropout()
	test_unit_dropout_mask()
	test_unit_dropout_layer()
	test_unit_sequential()
	println("Running integration scenarios...")
	layers = (Linear(784 => 128), relu, Dropout(0.5), Linear(128 => 64), relu, Dropout(0.3), Linear(64 => 10))
	model = Sequential(layers...)
	ps, st = setup(Xoshiro(21), model)
	x = randn(Xoshiro(22), Float32, 784, 16)
	# By hand, each layer with its own parameters and state, as the chain calls them
	h = x
	for (i, layer) in enumerate(layers)
		h, _ = apply(layer, h, ps[i], st[i])
	end
	y, _ = model(x, ps, st)
	@assert size(y) == (10, 16) && y == h "The chain computes what its layers compute by hand"
	@assert parameter_count(model) == 784 * 128 + 128 + 128 * 64 + 64 + 64 * 10 + 10 == 109_386
	@assert length(parameter_arrays(ps)) == 6 "Three weights and three biases"
	y_test, _ = model(x, ps, testmode(st))
	reference = ps.layer_7.weight * max.(0, ps.layer_4.weight * max.(0, ps.layer_1.weight * x .+ ps.layer_1.bias) .+
		ps.layer_4.bias) .+ ps.layer_7.bias
	@assert y_test ≈ reference "At inference, the network is Julia's own arithmetic"
	@assert first(model(x, ps, testmode(st))) == y_test "Inference is repeatable"
	println("🎉 ALL TESTS PASSED! Module 03 is complete.")
end

test_module()

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: Parameter Scaling and Memory

Three networks for MNIST, 784 inputs and 10 classes: A, $784 \to 128 \to 10$; B, $784 \to 256 \to 10$;
C, $784 \to 512 \to 10$.

**Consider**:
- Which has about twice the parameters of A, without computing them exactly?
- What does that say about how the width of the hidden layer sets the size of the model?
- $\text{Linear}(784 \Rightarrow 256)$ takes about 800 KB: how does that grow with the width?

**In practice**: the parameters are the floor, not the total. For this module's $784 \to 256 \to 128 \to 10$, the outputs
of the three layers kept for the backward pass take 50.4 KB at a batch of 32, against 940.6 KB of parameters: it takes
a batch near 600 before they are equal. The ratio turns over in the architectures of later modules: a transformer
keeps attention scores that grow with the square of the length of its sequence.

### Question 2: Dropout at Training and at Inference

A dropout layer with $p = 0.5$ scales what it keeps by $\frac{1}{1 - p} = 2$ while training.

**Consider**:
- Why scale by 2 while training?
- At inference it returns its input unchanged: why not scale by 0.5 there instead?
- Which property does the scaling keep?

### Question 3: Initialisation

The weights start at the scale $\sqrt{1 / D_{\text{in}}}$.

**Compute**: the scale of $\text{Linear}(1000 \Rightarrow 10)$, and that of $\text{Linear}(10 \Rightarrow 1000)$.

**Consider**:
- Why smaller weights for a layer with more inputs?
- What happens if every weight starts at 0? At 1?
- Your measurement of eight layers: what would a hundred do?

### Question 4: The Order of Layers

A block is usually Linear, then the activation, then dropout. What changes in Linear, dropout, then the activation?

**Consider**:
- With ReLU the two orders give the same output for the same mask. Why? (ReLU is positively homogeneous:
  $\text{relu}(c\,x) = c\,\text{relu}(x)$ for $c \ge 0$, and the mask holds only $0$ and $\frac{1}{1-p}$.)
- With sigmoid they differ, and not a little. Where does the argument fail? ($\sigma(0) = 0.5$: an input that dropout
  set to zero comes out as 0.5.)
- Which order would you choose for a sigmoid block, and what does that say of where dropout belongs?

### Question 5: Memory for Deployment

You deploy the network $784 \to 256 \to 128 \to 10$ to a phone with 10 MB free.

**Compute**: the memory of its parameters; that of its activations for a batch of 1; the total.

**Consider**:
- Could you use a batch of 32? Of 64?
- What does a larger batch cost in latency on a phone?
- Why are engines for phones made for a batch of 1, when your measurement says that larger batches are cheaper per
  sample?

### Bonus Question: Parameters Apart from the Layer

TinyTorch's `Linear` holds its weights; Spinther's gets them as an argument, `layer(x, ps, st)`.

**Consider**:
1. Saving a trained model to disk: what is saved, in each design?
2. Training the same architecture from ten random starts at once: what is made ten times, in each?
3. Differentiating the loss with respect to the parameters (Module 06): where is the function of the parameters, in each?
4. Dropout's mask: in which design can you repeat a forward pass exactly, and what must you pass to do it?

**Insight**: a pure function, whose output depends only on its arguments, is what compilers and automatic
differentiation work best with; the price is that you carry `ps` and `st` yourself.
=#

# %% [markdown]
#=
## ⭐ Aha Moment: Layers Transform Shapes

**What you built:** layers that take data from one size to another.

**Why it matters:** a linear layer is the workhorse of networks. From 784 numbers, the pixels of a $28 \times 28$
image, to 10, one for each digit: that is what a digit recogniser computes, and you have built it.

In the next module, losses measure how wrong those 10 numbers are: with your layers, the start of learning.
=#

# %%
function demo_layers()
	println("🎯 AHA MOMENT: Layers Transform Shapes")
	layer = Linear(784 => 10)
	ps, st = setup(Xoshiro(3), layer)
	batch = randn(Xoshiro(4), Float32, 784, 32)
	output, _ = layer(batch, ps, st)
	println("Input size:  ", size(batch), "   ← 32 images, 784 pixels each, one a column")
	println("Output size: ", size(output), "    ← 32 images, 10 scores each")
	println("Parameters:  ", with_commas(parameter_count(layer)), " (weights and biases)")
	println("✨ Your layer turns images into scores for each class!")
end

demo_layers()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Layers

Congratulations! You have built the parts that networks are made of.

### Key Accomplishments
- A linear layer, its weights initialised at LeCun's scale, its parameters counted from its description alone
- Dropout, inverted, its randomness drawn from a generator its state carries, so that every pass can be repeated
- Layers in Lux's style: the layer a description, its parameters and its state apart, `y, st = layer(x, ps, st)`;
  `trainmode` and `testmode` through a whole network
- `Sequential`, which chains layers and functions, and nests
- All tests pass (`test_module()`)

### Systems Insights Discovered
- **Parameters are the floor of memory**: the weights stay for the whole training, and the activations kept for the
  backward pass grow with the batch
- **Batches pay off only with a product that reuses what it reads**: your loops cost the same per sample at any batch,
  BLAS far less at large batches
- **Initialisation is not cosmetic**: LeCun's scale and ReLU halve the signal at each layer; He's keeps it
- **Dropout costs memory as well as time**: its mask is as large as the activations it gates

### Ready for Next Steps
Your layers are also those of the package: Module 04's losses take their outputs.

**Next**: Module 04 measures how wrong a network is, with the mean squared error and the cross-entropy, the start of
learning.
=#
