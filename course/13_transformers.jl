# Module 13 of Spinther: Transformers.
# The source of notebooks/13_transformers.ipynb, src/transformers.jl and test/modules/13_transformers.jl, written from
# it by scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 13: Transformers

Welcome to Module 13! You are about to put attention, a feed-forward network, layer normalisation and residual
connections together into the transformer block, stack blocks into a language model, and make it write.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 13: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: Autograd, `gelu`, `Linear`, optimisers, tokenisers, `EmbeddingLayer`, and `MultiHeadAttention`
(Modules 01 to 12).
**You'll Build**: `layernorm` and `LayerNorm`, the feed-forward network `MLP`, the pre-norm `TransformerBlock`, a
language model `GPT`, its loss `next_token_loss`, and generation: `sample_next_token` and `generate`.
**You'll Enable**: Profiling (Module 14), quantisation (Module 15), the key-value cache (Module 18), and the
capstone (Module 20).

**Connection Map**:
```
Embeddings (11) + Attention (12) → Transformer block → GPT → generate → KV cache (Module 18)
                                   LayerNorm, MLP, residuals
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Write layer normalisation, which normalises each token's vector, and check the rule of its walk back
2. Write the feed-forward network, $D \to 4D \to D$ with GELU, which holds two thirds of a block's parameters
3. Put attention and the feed-forward network in a pre-norm block, around a residual stream that the walk back
   follows without loss
4. Stack blocks into a language model, train it on the next token, and generate text a token at a time, with a
   temperature
5. Count where the parameters of a language model are, and measure what generation without a cache costs
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/13_transformers.ipynb`.
**Building Side:** The same code is in the package, in `src/transformers.jl`.

```julia
using Spinther   # LayerNorm, MLP, TransformerBlock, GPT, generate, and Modules 01 to 12
```

**Why this matters:**
- **Learning:** a language model is four layers you have written, put together in a few lines
- **Building:** `GPT` is the model of Modules 14 to 20: profiled, quantised, given a cache, measured
- **Comparison:** TinyTorch keeps its `GPT` outside the module, in `tinytorch.models`; here it is part of it. Its
  layers follow Lux: `LayerNorm` with `scale` and `bias`, each layer a description whose parameters `setup` makes.
  Vectors are $(D, T, B)$ and logits $(V, T, B)$, the batch last
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: Modules 02 (Activations), 03 (Layers), 04 (Losses), 06 (Autograd), 07 (Optimisers),
10 (Tokenisation), 11 (Embeddings) and 12 (Attention).

**External Dependencies**: Julia's standard library `Random`.

**Spinther Dependencies**: `gelu` of Module 02, `Layer`, `setup` and `Linear` of Module 03, `cross_entropy_loss` of
Module 04, `record`, `rrule` and `value_and_gradient` of Module 06, `Adam` and `update!` of Module 07, `CharTokeniser`
of Module 10, `EmbeddingLayer` of Module 11, and `MultiHeadAttention` and `causal_mask` of Module 12. All from the
package.

**Dependency Flow**:
```
ids (T, B) → EmbeddingLayer → blocks: x + MHA(LN(x)), then x + MLP(LN(x)) → LN → Linear(D => V) → logits (V, T, B)
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **6.7 Transformers: Parallel Sequence Processing** (p. 314): the block, attention and a position-wise
  feed-forward network with residual connections and layer normalisation (6.7.2, p. 316, Figure 6.12); the
  feed-forward network and generation, prefill and decode (6.7.3, p. 317, Figure 6.13); and what they cost: $12Sd^2$
  multiply-adds for a block's projections and feed-forward network, and decoding bound by memory, which reads every
  weight for each token (6.7.4, p. 319, and Table 6.5, p. 322).

In *Speech and Language Processing* (Jurafsky and Martin), draft of 2026-08-19,
[web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/):

- **7.2 Transformer Blocks** (p. 184): the residual stream, the feed-forward layer, layer norm (7.2.2, p. 186) and
  the prenorm architecture with its extra layer norm at the top (p. 188).
- **7.5 The Language Modeling Head** (p. 193): logits over the vocabulary, and weight tying (p. 194).
- **7.6 Decoding** (p. 196): greedy decoding, random sampling (7.6.2, p. 197) and temperature sampling (7.6.3, p. 198).
=#

# %% [markdown]
#=
Your code uses earlier modules' functions; it imports them from the package, so that this module works whether or not
you finished those. The functions this module gives a new method are imported by `import`.
=#

# %%
using Spinther: Layer, setup, Linear, add, multiply, reshape_to, softmax, gelu, cross_entropy_loss, sum_along
using Spinther: Variable, value, record, value_and_gradient, Adam, update!
using Spinther: CharTokeniser, build_vocabulary!, encode, decode, vocabulary_size, EmbeddingLayer
using Spinther: MultiHeadAttention, causal_mask
import Spinther: rrule, initial_parameters, initial_states, parameter_count
using Random
using Random: default_rng

# %% export
export layernorm, LayerNorm, MLP, TransformerBlock, GPT, next_token_loss, sample_next_token, generate

# %% [markdown]
#=
## 💡 Introduction: What Is a Transformer?

A transformer is a stack of blocks around a **residual stream**: each token has a vector, which each block reads,
changes a little, and passes on. Attention moves information between tokens; the feed-forward network transforms
each token's vector alone. Recurrent networks took a sequence one token at a time; a transformer takes all its tokens
at once, in matrix products, which is what made training on billions of tokens possible.

| Stage | Layer | Size in | Operation | Size out |
|:---|:---|:---:|:---|:---:|
| **1. Embedding** | `EmbeddingLayer` | $(T, B)$ | a column for each token, plus its position | $(D, T, B)$ |
| **2. Attention** | `LayerNorm`, `MultiHeadAttention` | $(D, T, B)$ | $x + \text{MHA}(\text{LN}(x))$, causal | $(D, T, B)$ |
| **3. Feed-forward** | `LayerNorm`, `MLP` | $(D, T, B)$ | $x + \text{MLP}(\text{LN}(x))$ | $(D, T, B)$ |
| **4. Final norm** | `LayerNorm` | $(D, T, B)$ | each column normalised | $(D, T, B)$ |
| **5. Head** | `Linear(D => V)` | $(D, T, B)$ | a logit for each token of the vocabulary | $(V, T, B)$ |

Steps 2 and 3 are one block, repeated $L$ times.
=#

# %% [markdown]
#=
## 📐 Foundations: The Mathematics of a Block

### Layer Normalisation

Deep networks train badly when the size of their activations drifts from layer to layer. Batch normalisation
(Module 09) normalises each channel over the batch; a language model's batch may be one sequence, generating one
token at a time, and its sequences differ in length. Layer normalisation (Ba, Kiros and Hinton, 2016) normalises each
token's vector over its own $D$ features:
$$\mu = \frac{1}{D}\sum_{c=1}^{D} x_c, \qquad \sigma^2 = \frac{1}{D}\sum_{c=1}^{D} (x_c - \mu)^2, \qquad
y = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$
with $\gamma$ and $\beta$ learned, of length $D$, starting at ones and zeros. With vectors as columns, the statistics
are taken down each column, `dims = 1`.

| | Normalised over | Depends on the batch | At inference | Parameters |
|:---|:---|:---:|:---|:---:|
| **BatchNorm** (Module 09) | the batch and the image | yes | running statistics | $2C$ |
| **LayerNorm** | each token's features | no | the same as training | $2D$ |
| **RMSNorm** (Llama, Mistral, Gemma) | each token's features, no mean | no | the same as training | $D$ |

### Residual Connections

Without them, a stack of $L$ layers multiplies $L$ Jacobians in the walk back, and the gradient shrinks or grows
geometrically with $L$. A pre-norm block adds what it computes to its input:
$$x_{l+1} = x_l + F_l(\text{LN}(x_l)), \qquad x_L = x_0 + \sum_{l=0}^{L-1} F_l(\text{LN}(x_l))$$
so that
$$\frac{\partial \mathcal{L}}{\partial x_0} = \frac{\partial \mathcal{L}}{\partial x_L}
\left(I + \sum_l \frac{\partial F_l}{\partial x_0}\right)$$
and the identity carries the gradient from the loss to the embeddings whatever the blocks do. 📊 measures it.

### The Feed-Forward Network

$$\text{MLP}(x) = W_2\, \text{GELU}(W_1 x + b_1) + b_2, \qquad W_1: (4D, D), \quad W_2: (D, 4D)$$

| Layer | Weight | Parameters, $D = 512$ | Operations for each token |
|:---|:---|---:|---:|
| **Up** | $(4D, D)$, bias $4D$ | 1,050,624 | $2 \cdot 4D^2$ |
| **GELU** | | 0 | about $8 \cdot 4D$ |
| **Down** | $(D, 4D)$, bias $D$ | 1,049,088 | $2 \cdot 4D^2$ |
| **The network** | | $8D^2 + 5D$ = 2,099,712 | about $16D^2$ |

Attention's four projections have $4D^2 + 4D$: the feed-forward network is two thirds of a block.

### The Pre-Norm Block

$$h = x + \text{MHA}(\text{LN}_1(x)), \qquad y = h + \text{MLP}(\text{LN}_2(h))$$

| | Post-norm (Vaswani and others, 2017) | Pre-norm (GPT-2, Llama) |
|:---|:---|:---|
| **Formula** | $\text{LN}(x + F(x))$ | $x + F(\text{LN}(x))$ |
| **Residual path** | normalised at every block | untouched |
| **Training** | needs a warm-up of the learning rate | trains deep stacks without one |

Nothing normalises the stream itself in a pre-norm stack, so its size grows with depth: a final `LayerNorm` before the
head is the only one it receives.
=#

# %% [markdown]
#=
## 🏗️ Implementation: Building the Transformer

### Layer Normalisation

You write the forward pass; its rule is given. For $\hat{x} = (x - \mu)/\sigma$ and $g = \Delta \odot \gamma$, the
gradient of a column is
$$\frac{\partial \mathcal{L}}{\partial x} = \frac{1}{\sigma}\left(g - \overline{g} - \hat{x}\; \overline{g \odot \hat{x}}\right)$$
where a bar is the mean down the column; $\gamma$ gets $\sum \Delta \odot \hat{x}$ and $\beta$ gets $\sum \Delta$, summed
over the tokens. It is Module 09's rule of batch normalisation with its sums turned from the batch to the features.
=#

# %% export
"""
    layernorm(x, scale, bias; epsilon = 1f-5)

Each column of `x`, a token's vector, normalised to mean 0 and variance 1 over its `D` entries, then multiplied by
`scale` and shifted by `bias`, vectors of length `D`.
"""
function layernorm(x::AbstractArray, scale::AbstractVector, bias::AbstractVector; epsilon = 1.0f-5)
	# TODO: Normalise each column, then scale and shift.
	#
	# APPROACH:
	# 1. `D = size(x, 1)`; `μ = sum(x; dims = 1) ./ D`, a row of means
	# 2. `centred = x .- μ`; `σ² = sum(abs2, centred; dims = 1) ./ D`
	# 3. Return `scale .* centred ./ sqrt.(σ² .+ epsilon) .+ bias`
	#
	# EXAMPLE:
	# >>> layernorm(Float32[1 5; 2 6; 3 7; 4 8], ones(Float32, 4), zeros(Float32, 4))
	# 4×2 Matrix{Float32}:
	#  -1.34164   -1.34164
	#  -0.447213  -0.447213
	#   0.447213   0.447213
	#   1.34164    1.34164
	#
	# HINT: A vector of length `D` broadcasts down the columns of `(D, T, B)`: one scale for each feature
	# BEGIN SOLUTION
	D = size(x, 1)
	μ = sum(x; dims = 1) ./ D
	centred = x .- μ
	σ² = sum(abs2, centred; dims = 1) ./ D
	return scale .* centred ./ sqrt.(σ² .+ epsilon) .+ bias
	# END SOLUTION
end

function layernorm(x, scale, bias; epsilon = 1.0f-5)
	any(argument -> argument isa Variable, (x, scale, bias)) || throw(ArgumentError(
		"layernorm takes vectors as columns, x of (D, ...), and a scale and a bias, vectors of length D"))
	return record(layernorm, x, scale, bias; epsilon)
end

"""
    rrule(::typeof(layernorm), x, scale, bias; epsilon = 1f-5)

The rule of `layernorm`: the gradients of `x`, `scale` and `bias`.
"""
function rrule(::typeof(layernorm), x, scale, bias; epsilon = 1.0f-5)
	D = size(x, 1)
	μ = sum(x; dims = 1) ./ D
	inverse_std = 1 ./ sqrt.(sum(abs2, x .- μ; dims = 1) ./ D .+ epsilon)
	normalised = (x .- μ) .* inverse_std
	y = scale .* normalised .+ bias
	function layernorm_pullback(Δ)
		others = Tuple(2:ndims(x))
		Δbias = vec(sum(Δ; dims = others))
		Δscale = vec(sum(Δ .* normalised; dims = others))
		g = Δ .* scale
		Δx = inverse_std .* (g .- sum(g; dims = 1) ./ D .- normalised .* sum(g .* normalised; dims = 1) ./ D)
		return Δx, Δscale, Δbias
	end
	return y, layernorm_pullback
end

# %% [markdown]
#=
### 🧪 Unit Test: Layer Normalisation

**What we're testing**: each column of mean 0 and standard deviation 1, the scale and bias, and the rule against
finite differences in `Float64`
**Why it matters**: every block normalises twice; a wrong walk back trains every layer wrongly
**Expected**: 📐's statistics, and the rule's gradients within $10^{-6}$ of the differences
=#

# %% test
using Random: Xoshiro

function test_unit_layernorm()
	println("🧪 Unit Test: Layer Normalisation...")
	x = randn(Xoshiro(1), Float32, 8, 5, 3) .* 4 .+ 2
	y = layernorm(x, ones(Float32, 8), zeros(Float32, 8))
	@assert size(y) == size(x)
	@assert all(abs.(sum(y; dims = 1) ./ 8) .< 1e-5) "Each column of mean 0"
	@assert all(abs.(sqrt.(sum(abs2, y; dims = 1) ./ 8) .- 1) .< 1e-3) "And of standard deviation 1"
	scale, bias = collect(Float32, 1:8), fill(0.5f0, 8)
	@assert layernorm(x, scale, bias) ≈ scale .* y .+ bias "Scaled and shifted, feature by feature"
	@assert layernorm(Float32[1 5; 2 6; 3 7; 4 8], ones(Float32, 4), zeros(Float32, 4))[:, 1] ≈
		Float32[-1.3416, -0.4472, 0.4472, 1.3416] "The example"
	println("  ✓ Normalised down each column")
	x, scale, bias = randn(Xoshiro(2), 4, 3), randn(Xoshiro(3), 4), randn(Xoshiro(4), 4)
	weights = randn(Xoshiro(5), 4, 3)
	loss(x, scale, bias) = sum(weights .* layernorm(x, scale, bias; epsilon = 1e-5))
	_, pullback = rrule(layernorm, x, scale, bias; epsilon = 1e-5)
	Δx, Δscale, Δbias = pullback(weights)
	for (gradient, argument) in ((Δx, 1), (Δscale, 2), (Δbias, 3))
		arguments = [copy(x), copy(scale), copy(bias)]
		for i in eachindex(arguments[argument])
			up, down = deepcopy(arguments), deepcopy(arguments)
			up[argument][i] += 1e-6
			down[argument][i] -= 1e-6
			@assert abs((loss(up...) - loss(down...)) / 2e-6 - gradient[i]) < 1e-6 "Argument $argument, element $i"
		end
	end
	println("  ✓ The rule, against finite differences")
	println("✅ Layer normalisation works correctly!")
end

test_unit_layernorm()

# %% [markdown]
#=
### The `LayerNorm` Layer

The layer holds $D$ and $\epsilon$; its parameters are `scale`, ones, and `bias`, zeros, Lux's names for $\gamma$ and
$\beta$.
=#

# %% export
"""
    LayerNorm(dimension; epsilon = 1f-5)

Layer normalisation of vectors of `dimension`: parameters `scale` (ones) and `bias` (zeros).
"""
struct LayerNorm <: Layer
	dimension::Int
	epsilon::Float32
end

LayerNorm(dimension::Integer; epsilon = 1.0f-5) = LayerNorm(Int(dimension), Float32(epsilon))

Base.show(io::IO, layer::LayerNorm) = print(io, "LayerNorm(", layer.dimension, ")")

function initial_parameters(::AbstractRNG, layer::LayerNorm)
	# TODO: `(; scale, bias)`, ones and zeros of length `dimension`, in Float32.
	# BEGIN SOLUTION
	return (; scale = ones(Float32, layer.dimension), bias = zeros(Float32, layer.dimension))
	# END SOLUTION
end

parameter_count(layer::LayerNorm) = 2 * layer.dimension

function (layer::LayerNorm)(x, ps, st)
	size(x, 1) == layer.dimension || throw(DimensionMismatch(
		"$(layer) expects vectors of $(layer.dimension), got $(size(x, 1)) (input of size $(size(x)))"))
	return layernorm(x, ps.scale, ps.bias; layer.epsilon), st
end

# %% [markdown]
#=
### The Feed-Forward Network

`MLP(D; hidden = 4D)` holds two `Linear` layers, `up` with `gelu` and `down`; Module 03's `Linear` takes columns, so
the vectors $(D, T, B)$ are reshaped to $(D, T B)$ and back. TinyTorch's `GELU` and Module 02's `gelu` are the same
approximation, $x\, \sigma(1.702x)$; PyTorch's default is the exact $x\, \Phi(x)$.

| | ReLU | GELU |
|:---|:---|:---|
| **Formula** | $\max(0, x)$ | $x\, \Phi(x) \approx x\, \sigma(1.702x)$ |
| **At 0** | a corner | smooth |
| **Below 0** | zero, and a zero gradient | small, with a gradient |
| **Used in** | convolutional networks | GPT-2, GPT-3, BERT |
=#

# %% export
"""
    MLP(dimension; hidden = 4dimension)

The feed-forward network of a transformer block: `Linear(dimension => hidden, gelu)` then `Linear(hidden =>
dimension)`, applied to each token's vector alone.
"""
struct MLP <: Layer
	dimension::Int
	hidden::Int
	up::Linear
	down::Linear
end

function MLP(dimension::Integer; hidden::Integer = 4dimension)
	return MLP(dimension, hidden, Linear(dimension => hidden, gelu), Linear(hidden => dimension))
end

Base.show(io::IO, layer::MLP) = print(io, "MLP(", layer.dimension, "; hidden = ", layer.hidden, ")")

initial_parameters(rng::AbstractRNG, layer::MLP) =
	(; up = initial_parameters(rng, layer.up), down = initial_parameters(rng, layer.down))

parameter_count(layer::MLP) = parameter_count(layer.up) + parameter_count(layer.down)

"""
    (layer::MLP)(x, ps, st)

TODO: Up with GELU, then down, on the tokens as columns.

APPROACH:
1. `h, _ = layer.up(reshape_to(x, layer.dimension, :), ps.up, st)`
2. `y, _ = layer.down(h, ps.down, st)`
3. Return `reshape_to(y, size(x)...), st`
"""
function (layer::MLP)(x, ps, st)
	# BEGIN SOLUTION
	h, _ = layer.up(reshape_to(x, layer.dimension, :), ps.up, st)
	y, _ = layer.down(h, ps.down, st)
	return reshape_to(y, size(x)...), st
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: The Feed-Forward Network

**What we're testing**: sizes, parameters, and the values against $W_2\, \text{GELU}(W_1 x + b_1) + b_2$ written out,
with biases not zero
**Why it matters**: two thirds of a block's parameters are here
**Expected**: the size of the input, $8D^2 + 5D$ parameters, and the formula's values
=#

# %% test
function test_unit_mlp()
	println("🧪 Unit Test: The Feed-Forward Network...")
	mlp = MLP(64)
	ps, st = setup(Xoshiro(6), mlp)
	@assert mlp.hidden == 256 && size(ps.up.weight) == (256, 64) && size(ps.down.weight) == (64, 256)
	@assert parameter_count(mlp) == 8 * 64^2 + 5 * 64
	@assert MLP(64; hidden = 128).hidden == 128
	x = randn(Xoshiro(7), Float32, 64, 10, 2)
	ps.up.bias .= randn(Xoshiro(8), Float32, 256)
	ps.down.bias .= randn(Xoshiro(9), Float32, 64)
	y, _ = mlp(x, ps, st)
	@assert size(y) == (64, 10, 2)
	h = ps.up.weight * reshape(x, 64, :) .+ ps.up.bias
	h = h ./ (1 .+ exp.(-1.702f0 .* h))
	@assert isapprox(y, reshape(ps.down.weight * h .+ ps.down.bias, 64, 10, 2); atol = 1e-4) "W₂ GELU(W₁x + b₁) + b₂"
	println("✅ The feed-forward network works correctly!")
end

test_unit_mlp()

# %% [markdown]
#=
### The Transformer Block

`TransformerBlock(D; heads, hidden = 4D)` holds two `LayerNorm`s, a `MultiHeadAttention` and an `MLP`; its parameters
are `(; norm1, attention, norm2, mlp)`. Its call takes a mask, passed to the attention.

```
x ──┬── norm1 ── attention ──(+)──┬── norm2 ── mlp ──(+)── y
    └─────────────────────────┘   └───────────────────┘
          the residual stream            the residual stream
```

Module 01's `add` has a rule, so the residual additions are recorded: in the walk back, the gradient reaches $x$ both
through the sublayer and directly.
=#

# %% export
"""
    TransformerBlock(dimension; heads, hidden = 4dimension)

A pre-norm transformer block: `h = x + attention(norm1(x))`, then `h + mlp(norm2(h))`.
"""
struct TransformerBlock <: Layer
	norm1::LayerNorm
	attention::MultiHeadAttention
	norm2::LayerNorm
	mlp::MLP
end

function TransformerBlock(dimension::Integer; heads::Integer, hidden::Integer = 4dimension)
	return TransformerBlock(LayerNorm(dimension), MultiHeadAttention(dimension; heads), LayerNorm(dimension),
		MLP(dimension; hidden))
end

Base.show(io::IO, block::TransformerBlock) = print(io, "TransformerBlock(", block.norm1.dimension, "; heads = ",
	block.attention.heads, ", hidden = ", block.mlp.hidden, ")")

initial_parameters(rng::AbstractRNG, block::TransformerBlock) = (; norm1 = initial_parameters(rng, block.norm1),
	attention = initial_parameters(rng, block.attention), norm2 = initial_parameters(rng, block.norm2),
	mlp = initial_parameters(rng, block.mlp))

parameter_count(block::TransformerBlock) = parameter_count(block.norm1) + parameter_count(block.attention) +
	parameter_count(block.norm2) + parameter_count(block.mlp)

"""
    (block::TransformerBlock)(x, ps, st; mask = nothing)

TODO: The two sublayers, each normalised before and added after.

APPROACH:
1. `h, _ = block.norm1(x, ps.norm1, st)`; `a, _ = block.attention(h, ps.attention, st; mask)`; `x = add(x, a)`
2. `h, _ = block.norm2(x, ps.norm2, st)`; `m, _ = block.mlp(h, ps.mlp, st)`
3. Return `add(x, m), st`
"""
function (block::TransformerBlock)(x, ps, st; mask = nothing)
	# BEGIN SOLUTION
	h, _ = block.norm1(x, ps.norm1, st)
	a, _ = block.attention(h, ps.attention, st; mask)
	x = add(x, a)
	h, _ = block.norm2(x, ps.norm2, st)
	m, _ = block.mlp(h, ps.mlp, st)
	return add(x, m), st
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: The Transformer Block

**What we're testing**: sizes, the parameters, the values against the block written out from its sublayers, and the
causal mask: a last token changed, with values that vary over its features (a constant shift would be removed by
`LayerNorm` before attention saw it), changes no earlier output
**Why it matters**: this block, stacked, is the language model
**Expected**: $h + \text{MLP}(\text{LN}_2(h))$ with $h = x + \text{MHA}(\text{LN}_1(x))$, and earlier outputs unchanged
=#

# %% test
function test_unit_transformer_block()
	println("🧪 Unit Test: The Transformer Block...")
	block = TransformerBlock(64; heads = 4)
	ps, st = setup(Xoshiro(10), block)
	@assert keys(ps) == (:norm1, :attention, :norm2, :mlp)
	@assert parameter_count(block) == 2 * 128 + 4 * (64^2 + 64) + 8 * 64^2 + 5 * 64
	@assert TransformerBlock(128; heads = 8, hidden = 256).mlp.hidden == 256
	x = randn(Xoshiro(11), Float32, 64, 8, 2)
	for norm in (ps.norm1, ps.norm2)
		norm.scale .= 1 .+ 0.1f0 .* randn(Xoshiro(12), Float32, 64)
		norm.bias .= 0.1f0 .* randn(Xoshiro(13), Float32, 64)
	end
	mask = causal_mask(8)
	y, _ = block(x, ps, st; mask)
	@assert size(y) == (64, 8, 2)
	h = x .+ first(block.attention(layernorm(x, ps.norm1.scale, ps.norm1.bias), ps.attention, st; mask))
	expected = h .+ first(block.mlp(layernorm(h, ps.norm2.scale, ps.norm2.bias), ps.mlp, st))
	@assert isapprox(y, expected; atol = 1e-4) "h + MLP(LN₂(h)), h = x + MHA(LN₁(x))"
	println("  ✓ Pre-norm, two residual additions")
	changed = copy(x)
	changed[:, 8, :] = 5 .* randn(Xoshiro(14), Float32, 64, 2)
	@assert isapprox(first(block(changed, ps, st; mask))[:, 1:7, :], y[:, 1:7, :]; atol = 1e-5) "No leak from the future"
	@assert !isapprox(first(block(changed, ps, st))[:, 1:7, :], first(block(x, ps, st))[:, 1:7, :]) "Without the mask, a leak"
	println("  ✓ The causal mask holds through the block")
	println("✅ The transformer block works correctly!")
end

test_unit_transformer_block()

# %% [markdown]
#=
### The Language Model

`GPT(V => D; layers, heads, max_length)` is an `EmbeddingLayer` with learned positions, `layers` blocks, a final
`LayerNorm` and a head, `Linear(D => V)`. Its parameters are `(; embedding, blocks, norm, head)`, `blocks` a tuple of
the blocks' parameters. Its call takes token numbers, $(T, B)$ or $(T,)$, builds the causal mask of their length, and
gives logits $(V, T, B)$ or $(V, T)$: column $t$ is the model's prediction of token $t + 1$.

| Model | Parameters | Layers | Heads | $D$ | Feed-forward | Context |
|:---|---:|---:|---:|---:|---:|---:|
| This module's | about 50,000 | 2 | 4 | 32 | 128 | 64 |
| GPT-2 Small | 124 million | 12 | 12 | 768 | 3,072 | 1,024 |
| Llama 3 8B | 8.0 billion | 32 | 32 | 4,096 | 14,336 | 8,192 |
| GPT-3 | 175 billion | 96 | 96 | 12,288 | 49,152 | 2,048 |

The factor 4 of the feed-forward network is a convention: Llama 3's 14,336 is $3.5D$, as its SwiGLU network has three
matrices instead of two.
=#

# %% export
"""
    GPT(vocabulary => dimension; layers = 2, heads = 4, max_length = 128)

A language model: an `EmbeddingLayer` with learned positions, `layers` pre-norm `TransformerBlock`s with the causal
mask, a final `LayerNorm`, and a head, `Linear(dimension => vocabulary)`. `(model)(ids, ps, st)` gives logits
`(vocabulary, size(ids)...)`; column `t` predicts token `t + 1`.

```julia
model = GPT(65 => 32; layers = 2, heads = 4, max_length = 64)
ps, st = setup(Xoshiro(1), model)     # ps.embedding, ps.blocks, ps.norm, ps.head
logits, st = model(ids, ps, st)       # ids (T, B) → (65, T, B)
```
"""
struct GPT <: Layer
	embedding::EmbeddingLayer
	blocks::Vector{TransformerBlock}
	norm::LayerNorm
	head::Linear
end

function GPT(mapping::Pair{<:Integer, <:Integer}; layers::Integer = 2, heads::Integer = 4, max_length::Integer = 128)
	vocabulary, dimension = mapping
	return GPT(EmbeddingLayer(vocabulary => dimension; max_length), [TransformerBlock(dimension; heads) for _ in 1:layers],
		LayerNorm(dimension), Linear(dimension => vocabulary))
end

Base.show(io::IO, model::GPT) = print(io, "GPT(", model.embedding.token.vocabulary, " => ", model.norm.dimension,
	"; layers = ", length(model.blocks), ", heads = ", model.blocks[1].attention.heads, ", max_length = ",
	model.embedding.positions.max_length, ")")

"""
    initial_parameters(rng, model::GPT)

TODO: `(; embedding, blocks, norm, head)`, `blocks` a tuple with the parameters of each block.

HINT: `Tuple(initial_parameters(rng, block) for block in model.blocks)`
"""
function initial_parameters(rng::AbstractRNG, model::GPT)
	# BEGIN SOLUTION
	return (; embedding = initial_parameters(rng, model.embedding),
		blocks = Tuple(initial_parameters(rng, block) for block in model.blocks),
		norm = initial_parameters(rng, model.norm), head = initial_parameters(rng, model.head))
	# END SOLUTION
end

initial_states(rng::AbstractRNG, model::GPT) = (; embedding = initial_states(rng, model.embedding))

parameter_count(model::GPT) = parameter_count(model.embedding) + sum(parameter_count, model.blocks) +
	parameter_count(model.norm) + parameter_count(model.head)

"""
    (model::GPT)(ids, ps, st)

TODO: Embed, run the blocks with the causal mask, normalise, project to the vocabulary.

APPROACH:
1. `x, _ = model.embedding(ids, ps.embedding, st.embedding)`, of size `(D, T, B)` or `(D, T)`
2. `mask = causal_mask(size(ids, 1))`
3. For each `(block, p)` in `zip(model.blocks, ps.blocks)`: `x, _ = block(x, p, st; mask)`
4. `x, _ = model.norm(x, ps.norm, st)`
5. `logits, _ = model.head(reshape_to(x, D, :), ps.head, st)`; return `reshape_to(logits, V, size(ids)...), st`
"""
function (model::GPT)(ids, ps, st)
	D, V = model.norm.dimension, model.embedding.token.vocabulary
	# BEGIN SOLUTION
	x, _ = model.embedding(ids, ps.embedding, st.embedding)
	mask = causal_mask(size(ids, 1))
	for (block, p) in zip(model.blocks, ps.blocks)
		x, _ = block(x, p, st; mask)
	end
	x, _ = model.norm(x, ps.norm, st)
	logits, _ = model.head(reshape_to(x, D, :), ps.head, st)
	return reshape_to(logits, V, size(ids)...), st
	# END SOLUTION
end

# %% [markdown]
#=
### The Loss of a Language Model

The model learns to predict each token from those before it. Logit column $t$ is compared with token $t + 1$, for
$t$ from 1 to $T - 1$: Module 04's cross-entropy, on the columns of all sequences of the batch at once.

```
ids     a  b  c  d          logits  ·  ·  ·  ·
targets    b  c  d          used    ·  ·  ·     (the last column predicts a token not given)
```
=#

# %% export
"""
    next_token_loss(logits, ids)

The cross-entropy of a language model: the logits of positions `1:T-1`, `(V, T, B)` or `(V, T)`, against the tokens
at positions `2:T` of `ids`, `(T, B)` or `(T,)`, averaged over all of them.
"""
function next_token_loss(logits, ids)
	# TODO: Drop the last column of logits and the first token, then cross-entropy.
	#
	# APPROACH:
	# 1. `V, T = size(logits, 1), size(ids, 1)`
	# 2. `predictions = reshape_to(logits[:, 1:(T - 1), :], V, :)`: indexing a `Variable` is recorded
	# 3. `targets = vec(ids[2:T, :])`, in the same order: position, then sequence
	# 4. Return `cross_entropy_loss(predictions, targets)`
	#
	# HINT: `logits[:, 1:(T - 1), :]` works on a matrix too, which Julia gives a third dimension of 1
	# BEGIN SOLUTION
	V, T = size(logits, 1), size(ids, 1)
	predictions = reshape_to(logits[:, 1:(T - 1), :], V, :)
	targets = vec(ids[2:T, :])
	return cross_entropy_loss(predictions, targets)
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: The Language Model

**What we're testing**: the parameters and their count, the logits' size, the causal mask through the whole model,
the loss against Module 04's cross-entropy on the columns chosen by hand, and a gradient for every parameter
**Why it matters**: this is the model of the rest of the course
**Expected**: a loss near $\log V$ for an untrained model, and no later token changing an earlier logit
=#

# %% test
function test_unit_gpt()
	println("🧪 Unit Test: The Language Model...")
	model = GPT(50 => 32; layers = 2, heads = 4, max_length = 16)
	ps, st = setup(Xoshiro(15), model)
	@assert keys(ps) == (:embedding, :blocks, :norm, :head) && length(ps.blocks) == 2
	@assert parameter_count(model) == 50 * 32 + 16 * 32 + 2 * parameter_count(TransformerBlock(32; heads = 4)) +
		64 + 32 * 50 + 50
	ids = rand(Xoshiro(16), 1:50, 10, 3)
	logits, _ = model(ids, ps, st)
	@assert size(logits) == (50, 10, 3) && size(first(model(ids[:, 1], ps, st))) == (50, 10)
	@assert first(model(ids[:, 1], ps, st)) ≈ logits[:, :, 1] "One sequence, (T,)"
	println("  ✓ Logits (V, T, B)")
	changed = copy(ids)
	changed[10, :] .= 1
	@assert first(model(changed, ps, st))[:, 1:9, :] ≈ logits[:, 1:9, :] "The causal mask, through the model"
	println("  ✓ No later token changes an earlier logit")
	loss = next_token_loss(logits, ids)
	@assert loss ≈ cross_entropy_loss(reshape(logits[:, 1:9, :], 50, :), vec(ids[2:10, :]))
	@assert abs(loss - log(50)) < 1 "Untrained: near log V = $(round(log(50); digits = 2)), got $loss"
	_, (gradient,) = value_and_gradient(p -> next_token_loss(first(model(ids, p, st)), ids), ps)
	@assert all(any(!iszero, g) for g in (gradient.head.weight, gradient.norm.scale, gradient.blocks[1].mlp.up.weight,
		gradient.blocks[2].attention.query.weight, gradient.embedding.token.weight)) "Every part gets a gradient"
	println("  ✓ The loss, and a gradient for every part")
	println("✅ The language model works correctly!")
end

test_unit_gpt()

# %% [markdown]
#=
### Generation and Sampling

A language model writes by predicting the next token, choosing one, appending it, and predicting again:

| Step | Context | Chosen | Context after |
|:---:|:---|:---:|:---|
| 1 | "The" | "cat" | "The cat" |
| 2 | "The cat" | "sat" | "The cat sat" |
| 3 | "The cat sat" | "on" | "The cat sat on" |

The choice is a sample from the softmax of the last column of logits, divided by a **temperature** $\tau$:
$$P(v) = \frac{e^{z_v / \tau}}{\sum_{u} e^{z_u / \tau}}$$

| Temperature | Effect | Use |
|:---|:---|:---|
| $\tau = 0$ | the most likely token always, greedy | deterministic output |
| $0 < \tau < 1$ | the distribution sharpened | code, facts |
| $\tau = 1$ | the model's own distribution | |
| $\tau > 1$ | flattened, nearer uniform | variety, and more errors |

To sample from probabilities $p_1, \ldots, p_V$: draw $r$ uniform in $[0, 1)$ and take the first $v$ whose cumulative
sum $p_1 + \cdots + p_v$ exceeds $r$. The subtraction of the largest logit before dividing keeps $e^{z/\tau}$ from
overflowing at small $\tau$.
=#

# %% export
"""
    sample_next_token(rng, logits; temperature = 1.0) -> Int

A token number drawn from the softmax of `logits / temperature`, a vector of length `V`; the most likely token for
`temperature = 0`.
"""
function sample_next_token(rng::AbstractRNG, logits::AbstractVector; temperature::Real = 1.0)
	(isfinite(temperature) && temperature >= 0) || throw(ArgumentError(
		"temperature must be finite and not negative, got $(temperature)\n" *
		"  💡 0 is greedy decoding; 1 the model's distribution; more than 1 flattens it"))
	# TODO: Greedy at 0; otherwise sample from the tempered softmax.
	#
	# APPROACH:
	# 1. `temperature == 0`: return `argmax(logits)`
	# 2. `z = (Float64.(logits) .- maximum(logits)) ./ temperature`; `p = exp.(z) ./ sum(exp.(z))`
	# 3. `r = rand(rng)`; return the first `v` with `cumsum(p)[v] > r`, or `length(p)` if rounding leaves none
	#
	# EXAMPLE:
	# >>> sample_next_token(Xoshiro(1), Float32[1, 5, 2]; temperature = 0)
	# 2
	#
	# HINT: `something(findfirst(>(r), cumsum(p)), length(p))`
	# BEGIN SOLUTION
	temperature == 0 && return argmax(logits)
	z = (Float64.(logits) .- maximum(logits)) ./ temperature
	p = exp.(z) ./ sum(exp.(z))
	r = rand(rng)
	return something(findfirst(>(r), cumsum(p)), length(p))
	# END SOLUTION
end

"""
    generate(model, ps, st, prompt; max_new_tokens = 50, temperature = 1.0, rng = default_rng())

The token numbers of `prompt`, a vector, followed by `max_new_tokens` tokens, each sampled from the model's logits of
the last position, given all tokens so far. `model` is any layer whose call `model(ids, ps, st)` gives logits
`(V, length(ids))`.
"""
function generate(model, ps, st, prompt::AbstractVector{<:Integer}; max_new_tokens::Integer = 50,
		temperature::Real = 1.0, rng::AbstractRNG = default_rng())
	isempty(prompt) && throw(ArgumentError("generate needs a prompt of at least one token"))
	max_new_tokens >= 0 || throw(ArgumentError("max_new_tokens must not be negative"))
	# TODO: Run the model on the tokens so far, sample from the last column, append; repeat.
	#
	# APPROACH:
	# 1. `tokens = collect(Int, prompt)`
	# 2. `max_new_tokens` times: `logits, _ = model(tokens, ps, st)`;
	#    `push!(tokens, sample_next_token(rng, logits[:, end]; temperature))`
	# 3. Return `tokens`
	# BEGIN SOLUTION
	tokens = collect(Int, prompt)
	for _ in 1:max_new_tokens
		logits, _ = model(tokens, ps, st)
		push!(tokens, sample_next_token(rng, logits[:, end]; temperature))
	end
	return tokens
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Generation and Sampling

**What we're testing**: greedy decoding, the frequencies of 20,000 samples against the tempered softmax at three
temperatures, and the generation loop with a model that always predicts token 7
**Why it matters**: sampling is how a trained model is used
**Expected**: frequencies within 0.015 of the probabilities; a prompt kept and followed by 7s
=#

# %% test
"""A model for the tests: logits of 10 tokens, with token 7 far the most likely, for every position."""
struct SevensModel <: Layer end

function (model::SevensModel)(ids, ps, st)
	logits = zeros(Float32, 10, size(ids)...)
	logits[7, ntuple(_ -> :, ndims(ids))...] .= 10
	return logits, st
end

function test_unit_generation()
	println("🧪 Unit Test: Generation and Sampling...")
	logits = Float32[1, 2, 3, 4, 5]
	@assert sample_next_token(Xoshiro(1), logits; temperature = 0) == 5 "Greedy"
	for temperature in (0.5, 1.0, 2.0)
		rng = Xoshiro(17)
		counts = zeros(Int, 5)
		for _ in 1:20_000
			counts[sample_next_token(rng, logits; temperature)] += 1
		end
		p = exp.(logits ./ temperature) ./ sum(exp.(logits ./ temperature))
		@assert all(abs.(counts ./ 20_000 .- p) .< 0.015) "τ = $temperature: $(counts ./ 20_000) against $p"
	end
	@assert all(sample_next_token(Xoshiro(2), Float32[0, 100, 0]; temperature = 0.01) == 2 for _ in 1:10) "Small τ"
	@assert try sample_next_token(Xoshiro(1), logits; temperature = -1); false catch e; e isa ArgumentError end
	println("  ✓ Greedy, and samples at the tempered probabilities")
	tokens = generate(SevensModel(), NamedTuple(), NamedTuple(), [1, 2, 3]; max_new_tokens = 4, temperature = 0)
	@assert tokens == [1, 2, 3, 7, 7, 7, 7] "The prompt, then the model's choices"
	@assert generate(SevensModel(), NamedTuple(), NamedTuple(), [4]; max_new_tokens = 0) == [4]
	println("  ✓ The generation loop")
	println("✅ Generation and sampling work correctly!")
end

test_unit_generation()

# %% [markdown]
#=
## 🔧 Integration: A Language Model on Characters

Module 10's character tokeniser, this module's `GPT`, Module 07's `Adam`: the cell below makes a model of $D = 32$,
2 blocks and 4 heads, shows its logits and an untrained generation, which is noise.
=#

# %%
function demonstrate_transformer()
	text = "the cat sat on the mat. "
	tokeniser = build_vocabulary!(CharTokeniser(), [text])
	V = vocabulary_size(tokeniser)
	model = GPT(V => 32; layers = 2, heads = 4, max_length = 64)
	ps, st = setup(Xoshiro(20), model)
	ids = encode(tokeniser, "hello the cat")
	logits, _ = model(ids, ps, st)
	println(model, ": ", parameter_count(model), " parameters, a vocabulary of ", V)
	println("Logits of \"hello the cat\": ", size(logits), ", a prediction for each position")
	prompt = encode(tokeniser, "the ")
	println("Untrained, from \"the \": \"", decode(tokeniser, generate(model, ps, st, prompt; max_new_tokens = 20,
		rng = Xoshiro(21))), "\"")
end

demonstrate_transformer()

# %% [markdown]
#=
## 📊 Systems Analysis: Parameters, Depth and Generation

### Where the Parameters Are

$$\text{parameters} \approx \underbrace{V D}_{\text{embedding}} + T_{\max} D + L\,(12D^2 + 13D) + 2D +
\underbrace{D V + V}_{\text{head}}$$

The table counts, from the layers' descriptions, models of 4 blocks and 8 heads for a vocabulary of 50,000, as $D$
grows, and the share of the two tables of $V \times D$, the embedding and the head.
=#

# %%
function analyze_parameter_scaling()
	println("📊 Where the Parameters Are (V = 50,000, 4 blocks, 8 heads)")
	println(rpad("D", 6), lpad("Parameters", 14), lpad("Embedding + head", 18), lpad("Share", 8), lpad("Blocks", 13),
		lpad("× previous", 12))
	previous = nothing
	for D in (64, 128, 256, 512, 1024, 2048)
		model = GPT(50_000 => D; layers = 4, heads = 8, max_length = 1024)
		total = parameter_count(model)
		tables = parameter_count(model.embedding.token) + parameter_count(model.head)
		blocks = sum(parameter_count, model.blocks)
		growth = previous === nothing ? "" : string(round(total / previous; digits = 2), "×")
		println(rpad(D, 6), lpad(total, 14), lpad(tables, 18), lpad(string(round(100tables / total; digits = 1), "%"), 8),
			lpad(blocks, 13), lpad(growth, 12))
		previous = total
	end
	block = TransformerBlock(768; heads = 12)
	println("A block of D = 768: ", parameter_count(block), " parameters, ",
		round(100parameter_count(block.mlp) / parameter_count(block); digits = 1), "% in its feed-forward network")
	gpt2 = GPT(50_257 => 768; layers = 12, heads = 12, max_length = 1024)
	println("GPT-2 Small's sizes: ", round(parameter_count(gpt2) / 1e6; digits = 1), " million parameters; with the head ",
		"tied to the embedding, ", round((parameter_count(gpt2) - 768 * 50_257) / 1e6; digits = 1), " million")
end

analyze_parameter_scaling()

# %% [markdown]
#=
**What the measurement shows**: at $D = 64$ the embedding and the head held 96.0% of 6.7 million parameters, and doubling
$D$ only doubled the model (2.05×): the tables of $V \times D$ grow linearly with $D$. The blocks, about $12LD^2$,
grow fourfold with each doubling; at $D = 2{,}048$ they were half the model, 201 million of 408 million, and a
doubling multiplied the whole by 2.65. A block of GPT-2's width had 66.6% of its parameters in its feed-forward
network. With GPT-2 Small's sizes your model has 163.1 million parameters, not 124 million: GPT-2 uses its embedding
table as the head's weight, weight tying, which saves $768 \times 50{,}257 = 38.6$ million; tied, 124.5 million (your
head keeps a bias, which GPT-2's has not).
=#

# %% [markdown]
#=
### The Residual Stream Carries the Gradient

The table stacks $L$ blocks of $D = 32$, and measures the norm of the gradient that reaches the input, for a loss
that is a fixed random projection of the output: through your blocks, and through the same blocks without their
residual additions, $x \to \text{MLP}(\text{LN}(\text{MHA}(\text{LN}(x))))$. It gives the standard deviation of the
output too: the residual stream, never normalised, grows with depth.
=#

# %%
"""A block without its residual additions, for the comparison: the same sublayers, one after the other."""
function plain_block(block, x, ps, st; mask)
	h, _ = block.attention(first(block.norm1(x, ps.norm1, st)), ps.attention, st; mask)
	y, _ = block.mlp(first(block.norm2(h, ps.norm2, st)), ps.mlp, st)
	return y
end

function analyze_residual_depth()
	println("📊 The Residual Stream Carries the Gradient (D = 32, 4 heads, 8 tokens)")
	println(rpad("Blocks", 8), lpad("‖∂L/∂x‖ residual", 18), lpad("without", 10), lpad("σ of the output", 17),
		lpad("without", 10))
	mask = causal_mask(8)
	x = randn(Xoshiro(30), Float32, 32, 8)
	projection = randn(Xoshiro(31), Float32, 32, 8)
	standard_deviation(a) = sqrt(sum(abs2, a .- sum(a) / length(a)) / length(a))
	for L in (1, 2, 4, 8, 16)
		blocks = [TransformerBlock(32; heads = 4) for _ in 1:L]
		params = [first(setup(Xoshiro(32 + l), block)) for (l, block) in enumerate(blocks)]
		st = NamedTuple()
		through(x, step) = foldl((h, (block, p)) -> step(block, h, p), zip(blocks, params); init = x)
		residual(block, h, p) = first(block(h, p, st; mask))
		plain(block, h, p) = plain_block(block, h, p, st; mask)
		norms = map((residual, plain)) do step
			_, (gradient,) = value_and_gradient(x -> sum_along(multiply(through(x, step), projection)), x)
			sqrt(sum(abs2, gradient))
		end
		spreads = (standard_deviation(through(x, residual)), standard_deviation(through(x, plain)))
		println(rpad(L, 8), lpad(round(norms[1]; digits = 3), 18), lpad(round(norms[2]; digits = 3), 10),
			lpad(round(spreads[1]; digits = 2), 17), lpad(round(spreads[2]; digits = 2), 10))
	end
end

analyze_residual_depth()

# %% [markdown]
#=
**What the measurement shows**: through your blocks the gradient that reached the input grew from 24.7 for one block to
108.7 for 16: each block adds its paths to the identity's. Without the residual additions it fell from 15.1 to 0.96
at 8 blocks, 16 times less, and stayed there at 16; the plain stack's output kept a standard deviation near 0.7, as
each `LayerNorm` resets it, and its gradient passed through every block's Jacobian. With the residuals the stream
itself grew, its standard deviation from 1.38 to 3.44, which only the final `LayerNorm` brings back before the head.
=#

# %% [markdown]
#=
### Generation Without a Cache

`generate` runs the model on all tokens so far for each new one: the $t$-th step processes $t$ tokens, and $N$ new
tokens after a prompt of $P$ process $\sum_{t=P}^{P+N-1} t = PN + N(N-1)/2$. The table generates 96 tokens after a
prompt of 8 with a model of $D = 64$, 2 blocks and 4 heads, and times the steps.
=#

# %%
function analyze_generation_cost()
	println("📊 Generation Without a Cache (D = 64, 2 blocks, 4 heads, a prompt of 8)")
	model = GPT(64 => 64; layers = 2, heads = 4, max_length = 128)
	ps, st = setup(Xoshiro(40), model)
	tokens = rand(Xoshiro(41), 1:64, 8)
	model(tokens, ps, st)
	rng = Xoshiro(42)
	times = Float64[]
	for _ in 1:96
		start = time_ns()
		logits = first(model(tokens, ps, st))
		push!(times, (time_ns() - start) / 1e6)
		push!(tokens, sample_next_token(rng, logits[:, end]))
	end
	println(rpad("Step", 6), lpad("Tokens processed", 18), lpad("Time (ms)", 11))
	for step in (1, 8, 32, 64, 96)
		println(rpad(step, 6), lpad(7 + step, 18), lpad(round(times[step]; digits = 2), 11))
	end
	processed = sum(8:103)
	println("96 new tokens: ", processed, " tokens processed, ", round(processed / 96; digits = 1), " for each; ",
		round(sum(times); digits = 1), " ms in all, ", round(sum(times) / (96 * times[1]); digits = 1),
		" times 96 steps at the first step's time")
end

analyze_generation_cost()

# %% [markdown]
#=
**What the measurement shows**: each step took longer as the context grew: 0.94 ms for the first, with 8 tokens, and
19.28 ms for the 96th, with 103, about in proportion to the tokens processed. The 96 new tokens processed 5,328
tokens, 55.5 for each one written, and took 985.5 ms, 10.9 times 96 steps at the first step's cost. A step's work
grows with $t$ and their sum with $N^2$; Module 18's cache makes the projections and the feed-forward work of a step
the same at every $t$.
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again; then a language model trained on a sentence repeated, by Module 07's `Adam` for 40 steps on
batches of windows of the text: the loss must fall well below $\log V$, and generation must keep its prompt and give
tokens of the vocabulary.
=#

# %% test
"""Windows of `length` tokens of `stream`, starting at the positions `starts`: a matrix `(length, B)`."""
windows(stream, starts, length) = reduce(hcat, [stream[s:(s + length - 1)] for s in starts])

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_layernorm()
	test_unit_mlp()
	test_unit_transformer_block()
	test_unit_gpt()
	test_unit_generation()
	println("Running integration scenarios...")
	text = repeat("the cat sat on the mat. ", 20)
	tokeniser = build_vocabulary!(CharTokeniser(), [text])
	V = vocabulary_size(tokeniser)
	stream = encode(tokeniser, text)
	model = GPT(V => 32; layers = 2, heads = 4, max_length = 32)
	ps, st = setup(Xoshiro(50), model)
	optimiser = setup(Adam(0.01f0), ps)
	rng = Xoshiro(51)
	losses = Float32[]
	for _ in 1:40
		ids = windows(stream, rand(rng, 1:(length(stream) - 24), 8), 24)
		loss, (gradient,) = value_and_gradient(p -> next_token_loss(first(model(ids, p, st)), ids), ps)
		update!(optimiser, ps, gradient)
		push!(losses, loss)
	end
	@assert abs(losses[1] - log(V)) < 1 "Untrained, near log V"
	@assert sum(losses[(end - 4):end]) / 5 < 0.5 * log(V) "Trained: $(losses[1]) → $(losses[end])"
	println("  ✓ Trained: the loss fell from ", round(losses[1]; digits = 2), " to ", round(losses[end]; digits = 2))
	prompt = encode(tokeniser, "the ")
	tokens = generate(model, ps, st, prompt; max_new_tokens = 10, rng = Xoshiro(52))
	@assert length(tokens) == 14 && tokens[1:4] == prompt && all(in(1:V), tokens)
	println("  ✓ Generation keeps the prompt and gives tokens of the vocabulary")
	println("🎉 ALL TESTS PASSED! Module 13 is complete.")
end

test_module()

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: The Attention Matrices of a Batch

**Question**: for $T = 1{,}024$, a batch of 4 and 8 heads, in `Float32`, how many MB do the attention weights of one
layer take? And at $T = 2{,}048$, and for 32 layers?

**Consider**:
- $4 \times 8 \times 1{,}024^2 \times 4$ bytes $= 134.22$ MB; four times as much, 536.87 MB, at 2,048
- 32 layers: 17.18 GB, before any other activation
- Module 12's 📊: your attention allocated 5 to 7 times its weights in a forward pass

### Question 2: Residual Connections, Pre-Norm and Post-Norm

**Question**: why does the gradient reach the embeddings of a stack of 100 pre-norm blocks?

**Consider**:
- Without residuals, the gradient is a product of $L$ Jacobians: its size goes as $\lambda^L$
- With them, $I + \sum_l \partial F_l / \partial x_0$: the identity carries it whatever the blocks do; 📊 measured
  both
- Post-norm normalises the stream after each addition, which divides the gradient at each block; it needs a warm-up of
  the learning rate, and stacks deeper than about 20 blocks are hard to train with it
- 📊 also showed the price of pre-norm: a stream that grows with depth, which only the final `LayerNorm` normalises

### Question 3: A Budget of Parameters

**Question**: for $D = 512$, $V = 10{,}000$, $L = 6$, $H = 8$ and $T_{\max} = 1{,}024$, count the parameters of each
part, and the MB in `Float32`.

**Consider**:
- Embedding: $10{,}000 \times 512 = 5{,}120{,}000$, positions $1{,}024 \times 512 = 524{,}288$
- A block: attention $4(512^2 + 512) = 1{,}050{,}624$, two norms $2{,}048$, feed-forward $2{,}099{,}712$: 3,152,384,
  two thirds of it in the feed-forward network
- Final norm 1,024; head $512 \times 10{,}000 + 10{,}000 = 5{,}130{,}000$
- In all 29,689,616, 118.76 MB; check it with `parameter_count(GPT(10_000 => 512; layers = 6, heads = 8,
  max_length = 1024))`

### Question 4: Generation and the Key-Value Cache

**Question**: your `generate` runs the model on every token so far for each new one. What is computed again at each
step, and what would it take to compute it once?

**Consider**:
- $N$ tokens after a prompt of $P$ process $PN + N(N-1)/2$ tokens: 📊 counted them
- Under the causal mask, the keys and values of earlier tokens never change: each step computes them again
- Keeping them, the key-value cache of Module 18, a step projects one token and reads the cache: linear work instead
  of quadratic, for memory that grows by $2 L D$ numbers for each token
- At a batch of one, each step reads every weight to process one token: generation is bound by memory, as the
  textbook's 6.7.4 says

After these, consider: what surprised you most? Which trade-offs did you meet, memory or time, depth or width?
=#

# %% [markdown]
#=
## ⭐ Aha Moment: A Transformer Learns to Write

**What you built:** a language model: embeddings, attention, feed-forward networks, normalisation and residual
connections, a loss and a sampler.

**Why it matters:** this is the architecture of GPT, Claude, Llama and Gemini, at a small scale. Trained for 150 steps
on one sentence, it writes it back from its first word.
=#

# %%
function demo_transformers()
	println("🎯 AHA MOMENT: A Transformer Learns to Write")
	text = repeat("the cat sat on the mat. ", 20)
	tokeniser = build_vocabulary!(CharTokeniser(), [text])
	stream = encode(tokeniser, text)
	model = GPT(vocabulary_size(tokeniser) => 32; layers = 2, heads = 4, max_length = 32)
	ps, st = setup(Xoshiro(60), model)
	optimiser = setup(Adam(0.01f0), ps)
	rng = Xoshiro(61)
	prompt = encode(tokeniser, "the ")
	for step in 1:150
		ids = windows(stream, rand(rng, 1:(length(stream) - 24), 8), 24)
		loss, (gradient,) = value_and_gradient(p -> next_token_loss(first(model(ids, p, st)), ids), ps)
		update!(optimiser, ps, gradient)
		if step in (1, 50, 150)
			written = decode(tokeniser, generate(model, ps, st, prompt; max_new_tokens = 24, temperature = 0))
			println("Step ", lpad(step, 3), ", loss ", rpad(round(loss; digits = 3), 6), ": \"", written, "\"")
		end
	end
	println("✨ From noise to the sentence: attention learned which character comes next!")
end

demo_transformers()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Transformers

Congratulations! You have built a language model.

### Key Accomplishments
- `layernorm`, checked against finite differences, and `LayerNorm`
- `MLP`, $D \to 4D \to D$ with GELU, and `TransformerBlock`, pre-norm with two residual additions
- `GPT`, a language model of the course's layers, and `next_token_loss`
- `sample_next_token`, greedy or with a temperature, and `generate`
- All tests pass (`test_module()`), up to a model that learns a sentence

### Systems Insights Discovered
- **Where the parameters are**: for a vocabulary of 50,000 the embedding and the head were 96% of a model of
$D = 64$ and 50% at $D = 2{,}048$; a block's feed-forward network holds two thirds of it; GPT-2's sizes give 163.1
million parameters untied and 124.5 million tied
- **Residuals carry the gradient**: through 16 blocks the gradient that reached the input grew to 108.7, while
without the residual additions it fell 16-fold by 8 blocks
- **Generation without a cache repeats itself**: 96 new tokens processed 5,328 tokens, and the last step took 20 times the
first

### Ready for Next Steps
You have a language model, and its costs.

**Next**: Module 14 measures where a model's time and memory go, with a profiler, before Modules 15 to 18 reduce them.
=#
