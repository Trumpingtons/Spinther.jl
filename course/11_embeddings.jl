# Module 11 of Spinther: Embeddings.
# The source of notebooks/11_embeddings.ipynb, src/embeddings.jl and test/modules/11_embeddings.jl, written from it by
# scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 11: Embeddings

Welcome to Module 11! You are about to give each token number a vector a network can compute with, and each position
of a sequence a vector of its own, so that the order of the tokens is not lost.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 11: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: Tensors, layers, autograd, optimisers, the training loop, convolutions, and tokenisers that turn
text into token numbers (Modules 01 to 10).
**You'll Build**: `embedding_lookup` and its rule, the `Embedding` layer, learned and sinusoidal positional
encodings, `EmbeddingLayer`, which adds them, and `pad_sequences`, which makes a batch of sequences one matrix.
**You'll Enable**: Attention (Module 12), which mixes the vectors of a sequence, and the transformer of Module 13.

**Connection Map**:
```
Tokenisation (Module 10) → Embeddings → Attention (Module 12) → Transformers (Module 13)
   token numbers              vectors      vectors that see each other
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Look up a token's vector as a column of a table, and write the walk back, which adds into the columns looked up
2. Write learned positional encodings, a trained vector for each position, and sinusoidal ones, computed
3. Put tokens and positions together in `EmbeddingLayer`, and batches of sequences of different lengths in a matrix
4. Measure the memory of an embedding table, the speed of a lookup, and the cost of its dense gradient
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/11_embeddings.ipynb`.
**Building Side:** The same code is in the package, in `src/embeddings.jl`.

```julia
using Spinther   # Embedding, PositionalEncoding, EmbeddingLayer, pad_sequences, and Modules 01 to 10
```

**Why this matters:**
- **Learning:** the lookup and its walk back are a few lines each, and the costs that make embedding tables a
  systems problem are in plain sight
- **Building:** `EmbeddingLayer` is the first layer of Module 13's transformer
- **Comparison:** TinyTorch follows PyTorch: a table of $(V, D)$, a row for each token, and batches $(B, T, D)$. Here
  it follows Lux's `Embedding(V => D)`: a table of $(D, V)$, a column for each token, so that a token's vector is
  contiguous in Julia's memory, and batches $(D, T, B)$, the batch last as everywhere in Spinther. A sequence of
  token numbers is a vector of length $T$, a batch a matrix $(T, B)$
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: Modules 03 (Layers), 06 (Autograd) and 10 (Tokenisation).

**External Dependencies**: Julia's standard library `Random`.

**Spinther Dependencies**: `Layer`, `setup`, `initial_parameters`, `initial_states` and `parameter_count` of
Module 03, `add` and `multiply` of Module 01, `Variable`, `record`, `rrule` and `value_and_gradient` of Module 06,
and `BPETokeniser` of Module 10 for the integration test. All from the package.

**Dependency Flow**:
```
text → encode (Module 10) → ids (T, B) → embedding_lookup → (D, T, B) → + positions → Attention (Module 12)
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **6.7.2 Algorithmic structure** (p. 315): why a transformer must be told the order of its tokens, sinusoidal
  encodings, and rotary ones, which put position into the queries and keys (p. 316).
- **6.8 Sparse Architectures: Recommendation Systems** (p. 323): embedding tables at their largest, 512 GB for a
  billion users; the gather, an irregular read with no arithmetic to reuse it (6.8.2), and its loops (Listing 6.9,
  p. 324).

In *Speech and Language Processing* (Jurafsky and Martin), draft of 2026-08-19,
[web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/):

- **7.4 The input: embeddings for token and position** (p. 191): the embedding matrix, a lookup as a product with a
  one-hot vector, learned absolute positions, and the sinusoidal and rotary alternatives. The book's matrix is
  $[|V| \times d]$, a row for each token; this module's is its transpose, a column for each.
=#

# %% [markdown]
#=
Your code uses earlier modules' functions; it imports them from the package, so that this module works whether or not
you finished those. The functions this module gives a new method are imported by `import`.
=#

# %%
using Spinther: Layer, setup, add, subtract, multiply, sum_along, Variable, value, record, value_and_gradient
using Spinther: BPETokeniser, train!, encode, vocabulary_size
import Spinther
import Spinther: rrule, initial_parameters, initial_states, parameter_count
using Random

# %% export
export check_token_ids, embedding_lookup, Embedding, PositionalEncoding, sinusoidal_table, EmbeddingLayer
export pad_sequences

# %% [markdown]
#=
## 💡 Introduction: Why Embeddings?

A tokeniser gives numbers, `[1, 42, 7]`; the size of a number means nothing, and 42 is not "between" 7 and 100. A
network needs a vector for each token, which training can move, so that tokens used alike end up near each other.

| | Token number | One-hot vector | Embedding |
|:---|:---|:---|:---|
| **What it is** | an integer, $1 \ldots V$ | $V$ zeros and a one | $D$ learned numbers |
| **Memory for each token** | 8 bytes (`Int`) | $4V$ bytes: 200 KB for $V = 50{,}000$ | $4D$ bytes: 2 KB for $D = 512$ |
| **Similarity** | none | every pair orthogonal | the angle between two vectors, learned |
| **Computation** | | a product with the table, $V \times D$ multiply-adds | a column copied: no arithmetic |

An embedding layer does two things:

1. **The token's vector**: the column of the table for the token's number, $W[:, t]$
2. **The position's vector**: added to it, so that "dog bites man" and "man bites dog", the same tokens in another
   order, are two different inputs. Attention (Module 12) sees a set of vectors, not a sequence, unless position is
   in them
=#

# %% [markdown]
#=
## 📐 Foundations: Lookup, Walk Back and Position

### The Lookup Is a Gather

The table is a matrix $W$ of size $(D, V)$. For the token numbers of a batch, a matrix $X$ of size $(T, B)$:
$$E[:, t, b] = W[:, X[t, b]]$$
a column copied for each token. It is the product of $W$ with a one-hot vector, as the textbook writes it, without
the $V \times D$ multiplications by zero.

### The Walk Back Is a Scatter-Add

A column of $W$ used by several tokens receives the gradient of each:
$$\frac{\partial L}{\partial W[:, v]} = \sum_{(t, b) \,:\, X[t, b] = v} \frac{\partial L}{\partial E[:, t, b]}$$

```
Forward (gather)                          Backward (scatter-add)
W, columns 1 2 3 4                        ΔW, columns 1 2 3 4
ids [1, 3, 1]                             Δ = [g₁ g₂ g₃]
E = [W[:,1] W[:,3] W[:,1]]                ΔW[:,1] = g₁ + g₃, ΔW[:,3] = g₂, the others 0
```

The sum matters: a column assigned rather than added to would keep only the last of its gradients, and the most
frequent tokens, used most often, would learn the least. In TinyTorch this is the difference between NumPy's
`grad[ids] += g`, which loses repeats, and `np.add.at`; in Julia it is a loop with `+=`, which cannot lose them.
Module 06's rule of `getindex` already adds; this module writes the lookup's own rule, which knows the table's shape.

### Positions

| | Formula | Parameters | Longer sequences | Models |
|:---|:---|:---|:---|:---|
| **Learned** | $P$, a $(D, T_{\max})$ matrix trained like $W$ | $D \cdot T_{\max}$ | none past $T_{\max}$ | BERT, GPT-2 |
| **Sinusoidal** | $P[2i-1, t] = \sin(p\, \omega_i)$, $P[2i, t] = \cos(p\, \omega_i)$ | 0 | computed for any length | the original transformer |
| **Rotary (RoPE)** | queries and keys rotated by angles that grow with position | 0 | better than both | Llama, Mistral, Gemma |

For the sinusoidal table $p = t - 1$ is the position counted from 0, so that the first column is the paper's
position 0, and $\omega_i = 10000^{-2(i - 1)/D}$: the first pair of rows turns once in $2\pi$ positions, the last
nearly not at all. By the formula for the sine of a sum, the encoding of $p + k$ is a rotation of that of $p$ by an
angle that depends on $k$ alone: a fixed linear map, which attention's projections can learn, relates every pair of
positions $k$ apart.
=#

# %% [markdown]
#=
## 🏗️ Implementation: Building Embeddings

### The Lookup and Its Rule

Token numbers are checked first, by a function that is given: integers, from 1 to the vocabulary's size. Then the
lookup, and the rule of its walk back, which you write, with the method that records a lookup from a table that is a
`Variable`.
=#

# %% export
"""
    check_token_ids(ids, vocabulary_size)

Throws unless `ids` is an array of integers, each from 1 to `vocabulary_size`.
"""
function check_token_ids(ids, vocabulary_size::Integer)
	ids isa AbstractArray{<:Integer} || throw(ArgumentError(
		"token numbers must be an array of integers, got $(typeof(ids))\n" *
		"  💡 encode (Module 10) gives a Vector{Int}; pad_sequences a Matrix{Int} of (T, B)"))
	for id in ids
		1 <= id <= vocabulary_size || throw(ArgumentError(
			"token number $(id) is not in a vocabulary of $(vocabulary_size) tokens, numbered from 1\n" *
			"  💡 The table has a column for each token of the tokeniser: its vocabulary_size is the table's V"))
	end
	return nothing
end

"""
    embedding_lookup(weight, ids)

The columns of the table `weight`, of size `(D, V)`, for the token numbers `ids`: an array of size
`(D, size(ids)...)`, `(D, T)` for a sequence and `(D, T, B)` for a batch.
"""
function embedding_lookup(weight::AbstractMatrix, ids::AbstractArray{<:Integer})
	# TODO: Gather a column of `weight` for each token number.
	#
	# EXAMPLE:
	# >>> embedding_lookup(Float32[1 2 3; 4 5 6], [3, 1, 3])
	# 2×3 Matrix{Float32}:
	#  3.0  1.0  3.0
	#  6.0  4.0  6.0
	#
	# HINT: Julia's indexing gathers: `weight[:, ids]` has size `(D, size(ids)...)`, whatever the shape of `ids`
	# BEGIN SOLUTION
	return weight[:, ids]
	# END SOLUTION
end

"""
    rrule(::typeof(embedding_lookup), weight, ids)

The rule of the lookup: the gradient of the table, zeros but in the columns looked up, where the gradient of each
use of a token is added; `nothing` for the token numbers.
"""
function rrule(::typeof(embedding_lookup), weight, ids)
	y = embedding_lookup(weight, ids)
	function embedding_pullback(Δ)
		# TODO: Scatter-add the gradient back into the columns.
		#
		# APPROACH:
		# 1. `Δweight = zeros(Float32, size(weight))`
		# 2. `Δcolumns = reshape(Δ, size(weight, 1), :)`: one column of gradient for each token number, in the order
		#    of `ids`
		# 3. For each `(k, id)` in `enumerate(ids)`, add column `k` of `Δcolumns` into column `id` of `Δweight`
		# 4. Return `Δweight, nothing`
		#
		# EXAMPLE:
		# >>> _, pullback = rrule(embedding_lookup, zeros(Float32, 2, 4), [1, 3, 1])
		# >>> first(pullback(ones(Float32, 2, 3)))
		# 2×4 Matrix{Float32}:
		#  2.0  0.0  1.0  0.0
		#  2.0  0.0  1.0  0.0
		#
		# HINT: `@views Δweight[:, id] .+= Δcolumns[:, k]` adds without copying; never `=`, which would keep only the
		# last use of a token
		# BEGIN SOLUTION
		Δweight = zeros(Float32, size(weight))
		Δcolumns = reshape(Δ, size(weight, 1), :)
		for (k, id) in enumerate(ids)
			@views Δweight[:, id] .+= Δcolumns[:, k]
		end
		return Δweight, nothing
		# END SOLUTION
	end
	return y, embedding_pullback
end

embedding_lookup(weight::Variable, ids::AbstractArray{<:Integer}) = record(embedding_lookup, weight, ids)

# %% [markdown]
#=
### 🧪 Unit Test: The Lookup

**What we're testing**: the columns gathered, for a sequence and a batch, and the same token giving the same vector
**Why it matters**: every language model begins with this lookup
**Expected**: `(D, T)` for a vector of numbers, `(D, T, B)` for a matrix, and the table's own columns
=#

# %% test
using Random: Xoshiro

function test_unit_embedding_lookup()
	println("🧪 Unit Test: The Lookup...")
	weight = Float32[1 2 3; 4 5 6]
	@assert embedding_lookup(weight, [3, 1, 3]) == Float32[3 1 3; 6 4 6] "Columns 3, 1, 3"
	table = randn(Xoshiro(1), Float32, 8, 50)
	batch = [1 4; 2 5; 3 1]
	vectors = embedding_lookup(table, batch)
	@assert size(vectors) == (8, 3, 2) "(D, T, B)"
	@assert vectors[:, 1, 2] == table[:, 4] && vectors[:, 3, 2] == vectors[:, 1, 1] == table[:, 1] "The same token"
	@assert size(embedding_lookup(table, [7])) == (8, 1) "One token"
	println("  ✓ Columns gathered, for a sequence and a batch")
	@assert check_token_ids([1, 50], 50) === nothing
	@assert try check_token_ids([0, 2], 50); false catch e; e isa ArgumentError end "Numbers count from 1"
	@assert try check_token_ids([51], 50); false catch e; e isa ArgumentError end "51 is past the table"
	@assert try check_token_ids([1.0], 50); false catch e; e isa ArgumentError end "Integers only"
	println("  ✓ Token numbers checked")
	println("✅ The lookup works correctly!")
end

test_unit_embedding_lookup()

# %% [markdown]
#=
### 🧪 Unit Test: The Walk Back

The forward pass is hard to get wrong; the walk back is where an error hides. A gradient assigned rather than added
gives the same forward pass and a loss that still falls, more slowly, for the tokens used most.

**What we're testing**: a token used twice, a token used once, tokens not used, through the rule and through autograd
**Why it matters**: the most frequent tokens must receive all their gradients
**Expected**: column 1, used twice, twice the gradient of column 3; columns 2 and 4 exactly zero
=#

# %% test
function test_unit_embedding_backward()
	println("🧪 Unit Test: The Walk Back...")
	_, pullback = rrule(embedding_lookup, zeros(Float32, 2, 4), [1, 3, 1])
	Δweight, Δids = pullback(Float32[1 10 100; 2 20 200])
	@assert Δweight == Float32[101 0 10 0; 202 0 20 0] "Column 1 adds its two uses, 1 + 100 and 2 + 200"
	@assert Δids === nothing "Token numbers have no gradient"
	println("  ✓ The rule adds the gradients of a token used twice")
	table = randn(Xoshiro(2), Float32, 3, 5)
	loss, (gradient,) = value_and_gradient(w -> sum_along(embedding_lookup(w, [2 5; 2 1])), table)
	@assert loss ≈ sum(table[:, [2, 2, 5, 1]])
	@assert gradient[:, 2] == fill(2.0f0, 3) && gradient[:, 1] == gradient[:, 5] == fill(1.0f0, 3) "Through autograd"
	@assert iszero(gradient[:, 3]) && iszero(gradient[:, 4]) "Columns not looked up get nothing"
	println("  ✓ Through autograd, for a batch")
	println("✅ The walk back works correctly!")
end

test_unit_embedding_backward()

# %% [markdown]
#=
### The Embedding Layer

The layer holds the vocabulary's size and the vectors' dimension; its parameter is the table. Its initialisation
is TinyTorch's, Xavier's uniform one: each weight drawn between $\pm\sqrt{6 / (V + D)}$. Lux's draws between 0 and 1;
PyTorch's from a standard normal; the choice matters when positions are added to the vectors, as 📊 measures.
=#

# %% export
"""
    Embedding(vocabulary => dimension)

An embedding layer: for token numbers `ids`, the columns `weight[:, ids]` of a table of size
`(dimension, vocabulary)`, a vector of `dimension` numbers for each token. Lux calls it `Embedding` too.

```julia
layer = Embedding(1000 => 64)
ps, st = setup(Xoshiro(1), layer)     # ps.weight, 64 × 1000
vectors, st = layer([5, 42, 7], ps, st)  # 64 × 3
```
"""
struct Embedding <: Layer
	vocabulary::Int
	dimension::Int
end

function Embedding(mapping::Pair{<:Integer, <:Integer})
	(first(mapping) >= 1 && last(mapping) >= 1) || throw(ArgumentError(
		"Embedding: the vocabulary and the dimension must be at least 1, got $(mapping)"))
	return Embedding(Int(first(mapping)), Int(last(mapping)))
end

Base.show(io::IO, layer::Embedding) = print(io, "Embedding(", layer.vocabulary, " => ", layer.dimension, ")")

"""
    initial_parameters(rng, layer::Embedding)

The table of `layer`, of size `(dimension, vocabulary)`, each weight uniform between `±sqrt(6 / (V + D))`.

TODO: Draw the table.

APPROACH:
1. `limit = sqrt(6.0f0 / (V + D))`
2. `rand(rng, Float32, D, V)` is uniform between 0 and 1: times `2limit`, less `limit`
3. Return `(; weight)`
"""
function initial_parameters(rng::AbstractRNG, layer::Embedding)
	# BEGIN SOLUTION
	limit = sqrt(6.0f0 / (layer.vocabulary + layer.dimension))
	weight = rand(rng, Float32, layer.dimension, layer.vocabulary) .* (2limit) .- limit
	return (; weight)
	# END SOLUTION
end

"""
    parameter_count(layer::Embedding)

`V × D`: a vector of `D` numbers for each of the `V` tokens.
"""
function parameter_count(layer::Embedding)
	# BEGIN SOLUTION
	return layer.vocabulary * layer.dimension
	# END SOLUTION
end

"""
    (layer::Embedding)(ids, ps, st)

The vectors of the token numbers `ids`, `(D, size(ids)...)`, and the state, unchanged.

TODO: Look up the columns of `ps.weight`.
"""
function (layer::Embedding)(ids, ps, st)
	check_token_ids(ids, layer.vocabulary)
	# BEGIN SOLUTION
	return embedding_lookup(ps.weight, ids), st
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: The Embedding Layer

**What we're testing**: the table's size, its bounds, the count of its parameters, and the forward pass
**Why it matters**: the table is often the largest parameter of a language model
**Expected**: a $(64, 100)$ table within $\pm\sqrt{6/164}$, 6,400 parameters, and the table's columns as output
=#

# %% test
function test_unit_embedding_layer()
	println("🧪 Unit Test: The Embedding Layer...")
	layer = Embedding(100 => 64)
	ps, st = setup(Xoshiro(3), layer)
	limit = sqrt(6.0f0 / 164)
	@assert size(ps.weight) == (64, 100) "A column for each token"
	@assert all(abs.(ps.weight) .<= limit) && maximum(abs, ps.weight) > 0.9limit "Uniform within the limit"
	@assert parameter_count(layer) == 6400 == length(ps.weight)
	println("  ✓ The table: its size, its bounds, its count")
	vectors, st2 = layer([1 2; 3 4], ps, st)
	@assert size(vectors) == (64, 2, 2) && vectors[:, 2, 1] == ps.weight[:, 3] && st2 === st
	@assert try layer([101], ps, st); false catch e; e isa ArgumentError end "101 is past the table"
	@assert try Embedding(0 => 4); false catch e; e isa ArgumentError end
	println("  ✓ The forward pass")
	println("✅ The embedding layer works correctly!")
end

test_unit_embedding_layer()

# %% [markdown]
#=
### Learned Positional Encoding

A learned encoding is a second table, $P$, of size $(D, T_{\max})$, a column for each position up to the longest
sequence the model will read. The vectors of a sequence of $T$ tokens get the first $T$ columns added:
$$H[:, t, b] = E[:, t, b] + P[:, t]$$
broadcast over the batch. Its walk back has two routes that differ: the token table's gradient goes to the columns of
the tokens used, scattered; the positions' gradient goes to the first $T$ columns, each the sum over the batch.
Module 06's `add` already sums a broadcast gradient back (its `unbroadcast`), and its `getindex` takes the first $T$
columns, so the positions learn without a rule of their own.

A sequence given in pieces, as a model that writes one token at a time gives it (Module 18), starts at a later
position: the keyword `start`, 1 by default, is the position of its first token.
=#

# %% export
"""
    PositionalEncoding(max_length, dimension)

A learned positional encoding: a table of size `(dimension, max_length)`, a vector for each position, the first `T`
of which are added to the vectors of a sequence of `T` tokens.

```julia
layer = PositionalEncoding(512, 64)
ps, st = setup(Xoshiro(1), layer)       # ps.positions, 64 × 512
h, st = layer(vectors, ps, st)          # vectors of (64, T) or (64, T, B)
h, st = layer(vectors, ps, st; start = 8)   # positions 8, 9, … for a sequence that starts there
```
"""
struct PositionalEncoding <: Layer
	max_length::Int
	dimension::Int
	function PositionalEncoding(max_length::Integer, dimension::Integer)
		(max_length >= 1 && dimension >= 1) || throw(ArgumentError(
			"PositionalEncoding: the maximum length and the dimension must be at least 1"))
		return new(max_length, dimension)
	end
end

Base.show(io::IO, layer::PositionalEncoding) =
	print(io, "PositionalEncoding(", layer.max_length, ", ", layer.dimension, ")")

"""
    initial_parameters(rng, layer::PositionalEncoding)

The positions' table, of size `(dimension, max_length)`, each value uniform between `±sqrt(2 / D)`.

TODO: Draw the table, as `Embedding`'s with another limit; return `(; positions)`.
"""
function initial_parameters(rng::AbstractRNG, layer::PositionalEncoding)
	# BEGIN SOLUTION
	limit = sqrt(2.0f0 / layer.dimension)
	return (; positions = rand(rng, Float32, layer.dimension, layer.max_length) .* (2limit) .- limit)
	# END SOLUTION
end

parameter_count(layer::PositionalEncoding) = layer.max_length * layer.dimension

"""Throws unless the positions `start` to `start + T - 1` are in `1:max_length`."""
function check_position_range(T, start, max_length, name)
	(start isa Integer && start >= 1) || throw(ArgumentError("the start must be a position from 1, got $(start)"))
	last = start + T - 1
	last <= max_length || throw(ArgumentError(
		"positions $(start) to $(last) run past the $(max_length) of $(name)\n" *
		"  💡 A learned table has no vector past its maximum length\n" *
		"  🔧 Cut the sequence (tokenise_dataset's max_length), or a table of max_length $(last), trained again"))
	return nothing
end

"""Throws unless `x` is `(D, T)` or `(D, T, B)` with positions `start` to `start + T - 1` in `1:max_length`."""
function check_positions(x, dimension, max_length, start, name)
	ndims(x) in (2, 3) || throw(ArgumentError(
		"$(name) expects vectors of (D, T) or (D, T, B), got an array of size $(size(x))"))
	size(x, 1) == dimension || throw(DimensionMismatch(
		"$(name) adds vectors of $(dimension) numbers, got $(size(x, 1))\n" *
		"  💡 The tokens' and the positions' vectors must have the same dimension"))
	return check_position_range(size(x, 2), start, max_length, name)
end

"""
    (layer::PositionalEncoding)(x, ps, st; start = 1)

The vectors `x`, `(D, T)` or `(D, T, B)`, with the positions `start` to `start + T - 1` added, and the state.

TODO: Add the columns of the positions.

APPROACH:
1. `T = size(x, 2)`
2. `columns = ps.positions[:, start:(start + T - 1)]`: `(D, T)`
3. `add(x, columns)`, which broadcasts them over the batch

HINT: `add` and indexing, not `.+` and `view`: Module 06 records those, so the positions get their gradient.
"""
function (layer::PositionalEncoding)(x, ps, st; start = 1)
	check_positions(x, layer.dimension, layer.max_length, start, string(layer))
	# BEGIN SOLUTION
	columns = ps.positions[:, start:(start + size(x, 2) - 1)]
	return add(x, columns), st
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Learned Positions

**What we're testing**: the table, the values added, a later start, a sequence too long, and the gradient's route
**Why it matters**: positions are what make a set of vectors a sequence
**Expected**: `x + P[:, 1:T]` for every sample, `P[:, 8:10]` from position 8, and the batch's gradients summed
=#

# %% test
function test_unit_positional_encoding()
	println("🧪 Unit Test: Learned Positions...")
	layer = PositionalEncoding(512, 64)
	ps, st = setup(Xoshiro(4), layer)
	@assert size(ps.positions) == (64, 512) && all(abs.(ps.positions) .<= sqrt(2.0f0 / 64))
	@assert parameter_count(layer) == 64 * 512
	println("  ✓ The table")
	x = randn(Xoshiro(5), Float32, 64, 10, 2)
	h, _ = layer(x, ps, st)
	@assert h ≈ x .+ ps.positions[:, 1:10] "Each sample gets the first 10 positions"
	@assert first(layer(zeros(Float32, 64, 5), ps, st)) == ps.positions[:, 1:5] "Zeros in, the positions out"
	later, _ = layer(x[:, 1:3, :], ps, st; start = 8)
	@assert later ≈ x[:, 1:3, :] .+ ps.positions[:, 8:10] "Positions 8, 9 and 10"
	println("  ✓ Positions added, from the first and from a later start")
	@assert try layer(zeros(Float32, 64, 513), ps, st); false catch e; e isa ArgumentError end "Too long"
	@assert try layer(zeros(Float32, 64, 3), ps, st; start = 511); false catch e; e isa ArgumentError end
	@assert try layer(zeros(Float32, 32, 3), ps, st); false catch e; e isa DimensionMismatch end
	println("  ✓ Too long, and the wrong dimension")
	_, (gradient,) = value_and_gradient(p -> sum_along(first(layer(x, (; positions = p), st))), ps.positions)
	@assert gradient[:, 1:10] == fill(2.0f0, 64, 10) && iszero(gradient[:, 11:end]) "The batch's two samples summed"
	println("  ✓ The gradient reaches the positions used, summed over the batch")
	println("✅ Learned positions work correctly!")
end

test_unit_positional_encoding()

# %% [markdown]
#=
### Sinusoidal Positional Encoding

The table of Vaswani and others (2017) is computed, not learned. Row $2i - 1$ of column $t$ is
$\sin(p\, \omega_i)$ and row $2i$ is $\cos(p\, \omega_i)$, with $p = t - 1$ and $\omega_i = 10000^{-2(i-1)/D}$:

| Column $t$ ($p$) | Row 1 ($\sin, \omega_1$) | Row 2 ($\cos, \omega_1$) | Row 3 ($\sin, \omega_2$) | Row 4 ($\cos, \omega_2$) | … | Row 8 ($\cos, \omega_4$) |
|:---|---:|---:|---:|---:|:---|---:|
| 1 (0) | 0.000 | 1.000 | 0.000 | 1.000 | | 1.000 |
| 2 (1) | 0.841 | 0.540 | 0.100 | 0.995 | | 1.000 |
| 3 (2) | 0.909 | −0.416 | 0.199 | 0.980 | | 1.000 |
| 4 (3) | 0.141 | −0.990 | 0.296 | 0.955 | | 1.000 |

for $D = 8$, where $\omega = 1, 0.1, 0.01, 0.001$. An odd $D$ has a last row of sines without its cosine.
=#

# %% export
"""
    sinusoidal_table(max_length, dimension) -> Matrix{Float32}

The sinusoidal positional encoding, `(dimension, max_length)`: row `2i - 1` of column `t` is `sin(p ω)` and row `2i`
is `cos(p ω)`, with `p = t - 1` and `ω = 10000^(-2(i - 1) / dimension)`.
"""
function sinusoidal_table(max_length::Integer, dimension::Integer)
	# TODO: Fill the table, column by column.
	#
	# APPROACH:
	# 1. `table = zeros(Float32, dimension, max_length)`
	# 2. For each column `t` and row `r`: `p = t - 1`; the pair of the row, `i = (r - 1) ÷ 2`, counted from 0;
	#    `angle = p / 10000^(2i / dimension)`, in `Float64`
	# 3. An odd row is the sine of the angle, an even row its cosine
	#
	# EXAMPLE:
	# >>> sinusoidal_table(3, 4)[:, 2]
	# Float32[0.84147096, 0.5403023, 0.009999833, 0.99995]
	# BEGIN SOLUTION
	table = zeros(Float32, dimension, max_length)
	for t in 1:max_length, r in 1:dimension
		angle = (t - 1) / 10000.0^(2((r - 1) ÷ 2) / dimension)
		table[r, t] = isodd(r) ? sin(angle) : cos(angle)
	end
	return table
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: The Sinusoidal Table

**What we're testing**: the first column, 📐's table, the formula element by element, and an odd dimension
**Why it matters**: these are the positions of a model that must read sequences longer than any it trained on
**Expected**: zeros and ones for position 0, the formula's values, and slower rows below faster ones
=#

# %% test
function test_unit_sinusoidal_table()
	println("🧪 Unit Test: The Sinusoidal Table...")
	table = sinusoidal_table(10, 8)
	@assert size(table) == (8, 10) && eltype(table) == Float32
	@assert table[1:2:end, 1] == zeros(Float32, 4) && table[2:2:end, 1] == ones(Float32, 4) "Position 0"
	@assert isapprox(table[1:4, 2], [sin(1), cos(1), sin(0.1), cos(0.1)]; atol = 1e-6) "📐's second column"
	println("  ✓ Position 0 and 📐's table")
	reference(r, t, d) = (angle = (t - 1) / 10000.0^((r - 1 - (r - 1) % 2) / d); isodd(r) ? sin(angle) : cos(angle))
	for (n, d) in ((10, 8), (50, 16), (5, 7))
		@assert isapprox(sinusoidal_table(n, d), [reference(r, t, d) for r in 1:d, t in 1:n]; atol = 1e-5) "($n, $d)"
	end
	println("  ✓ The formula, element by element, an odd dimension too")
	slow = sinusoidal_table(100, 16)
	@assert sum(abs, diff(slow[1, 1:10])) > sum(abs, diff(slow[end, 1:10])) "The first rows turn fastest"
	@assert all(slow[:, t] != slow[:, t + 1] for t in 1:99) "Every position its own column"
	println("✅ The sinusoidal table works correctly!")
end

test_unit_sinusoidal_table()

# %% [markdown]
#=
## 🔧 Integration: Bringing It Together

### The Embedding Layer of a Transformer

| Step | Operation | Size |
|:---|:---|:---|
| **1. Token numbers** | $X$, numbers from 1 to $V$ | $(T, B)$ |
| **2. Lookup** | $E = W[:, X]$ | $(D, T, B)$ |
| **3. Scale, if asked** | $E \cdot \sqrt{D}$ | $(D, T, B)$ |
| **4. Positions** | $P[:, s:(s + T - 1)]$, learned or sinusoidal | $(D, T)$ |
| **5. Sum** | $H = E + P$, broadcast over the batch | $(D, T, B)$ |

The sinusoidal table is not a parameter: it is computed and never trained. In Lux's convention it is part of the
layer's state, which `setup` makes and the optimiser never sees, beside the `training` flag of dropout and the running
statistics of batch normalisation.

### Why Scale by $\sqrt{D}$?

The transformer of Vaswani and others draws its table from a normal distribution of variance $1/D$, so a token's
vector has a norm near 1, while a sinusoidal column has a norm of $\sqrt{D/2}$, 16 for $D = 512$: added as they are,
the position would drown the token. Multiplying the tokens' vectors by $\sqrt{D}$ brings them to the same norm. The
factor is tuned to that initialisation: with this module's, Xavier's over $V + D$, the tokens' vectors are smaller
again, and 📊 measures by how much.

| Argument | Default | Meaning |
|:---|:---|:---|
| `vocabulary => dimension` | | $V$ and $D$ |
| `max_length` | 512 | $T_{\max}$, the positions there are |
| `positions` | `:learned` | `:learned`, `:sinusoidal` or `:none` |
| `scale` | `false` | multiply the tokens' vectors by $\sqrt{D}$ |
=#

# %% export
"""
    EmbeddingLayer(vocabulary => dimension; max_length = 512, positions = :learned, scale = false)

The input of a transformer: the vector of each token, times `sqrt(dimension)` if `scale`, plus the vector of its
position: learned (`:learned`, a `PositionalEncoding` among the parameters), computed (`:sinusoidal`, a table in the
state, never trained), or none (`:none`).

```julia
layer = EmbeddingLayer(1000 => 64; max_length = 128)
ps, st = setup(Xoshiro(1), layer)       # ps.token.weight, ps.positions.positions
h, st = layer(ids, ps, st)              # ids (T, B) → h (64, T, B)
```
"""
struct EmbeddingLayer <: Layer
	token::Embedding
	positions::PositionalEncoding
	kind::Symbol
	scale::Bool
end

function EmbeddingLayer(mapping::Pair{<:Integer, <:Integer}; max_length::Integer = 512, positions::Symbol = :learned,
		scale::Bool = false)
	positions in (:learned, :sinusoidal, :none) || throw(ArgumentError(
		"unknown positions :$(positions)\n" *
		"  💡 :learned, a trained table; :sinusoidal, computed; :none, for a model that ignores order"))
	return EmbeddingLayer(Embedding(mapping), PositionalEncoding(max_length, last(mapping)), positions, scale)
end

Base.show(io::IO, layer::EmbeddingLayer) = print(io, "EmbeddingLayer(", layer.token.vocabulary, " => ",
	layer.token.dimension, "; max_length = ", layer.positions.max_length, ", positions = :", layer.kind,
	layer.scale ? ", scale = true)" : ")")

"""
    initial_parameters(rng, layer::EmbeddingLayer)

`(; token)`, the token table's parameters, and `positions`, those of the learned positions, when they are learned.

TODO: The token table's parameters, and the positions' with `:learned`.

HINT: `initial_parameters(rng, layer.token)`, and the same of `layer.positions`
"""
function initial_parameters(rng::AbstractRNG, layer::EmbeddingLayer)
	# BEGIN SOLUTION
	token = initial_parameters(rng, layer.token)
	layer.kind == :learned || return (; token)
	return (; token, positions = initial_parameters(rng, layer.positions))
	# END SOLUTION
end

"""
    initial_states(rng, layer::EmbeddingLayer)

`(; table)`, the sinusoidal table, with `:sinusoidal`; nothing otherwise.
"""
function initial_states(::AbstractRNG, layer::EmbeddingLayer)
	layer.kind == :sinusoidal || return NamedTuple()
	return (; table = sinusoidal_table(layer.positions.max_length, layer.token.dimension))
end

function parameter_count(layer::EmbeddingLayer)
	return parameter_count(layer.token) + (layer.kind == :learned ? parameter_count(layer.positions) : 0)
end

"""
    (layer::EmbeddingLayer)(ids, ps, st; start = 1)

The vectors of the token numbers `ids`, `(D, size(ids)...)`, scaled if `layer.scale`, with the positions from `start`
added; and the state.

TODO: Look up, scale, add the positions.

APPROACH:
1. `x, _ = layer.token(ids, ps.token, st)`
2. With `layer.scale`, `x = multiply(x, sqrt(Float32(D)))`
3. `:learned`: `x, _ = layer.positions(x, ps.positions, st; start)`
4. `:sinusoidal`: `x = add(x, st.table[:, start:(start + T - 1)])`, `T = size(x, 2)`
5. Return `x, st`
"""
function (layer::EmbeddingLayer)(ids, ps, st; start = 1)
	ndims(ids) in (1, 2) || throw(ArgumentError("token numbers of (T,) or (T, B), got an array of size $(size(ids))"))
	layer.kind == :none || check_position_range(size(ids, 1), start, layer.positions.max_length, string(layer))
	# BEGIN SOLUTION
	x, _ = layer.token(ids, ps.token, st)
	if layer.scale
		x = multiply(x, sqrt(Float32(layer.token.dimension)))
	end
	if layer.kind == :learned
		x, _ = layer.positions(x, ps.positions, st; start)
	elseif layer.kind == :sinusoidal
		x = add(x, st.table[:, start:(start + size(x, 2) - 1)])
	end
	return x, st
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: The Embedding Layer of a Transformer

**What we're testing**: the three kinds of positions, where each keeps its table, the scale, and the errors
**Why it matters**: this is the first layer of Module 13's transformer
**Expected**: the learned positions among the parameters, the sinusoidal table in the state, and $\sqrt{64} = 8$
=#

# %% test
function test_unit_embedding_layer_of_transformer()
	println("🧪 Unit Test: The Embedding Layer of a Transformer...")
	ids = [1 4; 2 5; 3 6]
	learned = EmbeddingLayer(100 => 64; max_length = 128)
	ps, st = setup(Xoshiro(6), learned)
	@assert keys(ps) == (:token, :positions) && st == NamedTuple() "Learned: two tables of parameters, no state"
	@assert parameter_count(learned) == 6400 + 128 * 64
	h, _ = learned(ids, ps, st)
	@assert size(h) == (64, 3, 2) && h[:, 2, 1] ≈ ps.token.weight[:, 2] .+ ps.positions.positions[:, 2]
	println("  ✓ Learned positions, among the parameters")
	sinusoidal = EmbeddingLayer(100 => 64; max_length = 128, positions = :sinusoidal)
	ps, st = setup(Xoshiro(6), sinusoidal)
	@assert keys(ps) == (:token,) && size(st.table) == (64, 128) "Sinusoidal: the table in the state"
	@assert parameter_count(sinusoidal) == 6400
	h, _ = sinusoidal([7, 8], ps, st; start = 3)
	@assert h ≈ ps.token.weight[:, [7, 8]] .+ sinusoidal_table(4, 64)[:, 3:4] "Positions 3 and 4 of the table"
	println("  ✓ Sinusoidal positions, in the state")
	plain = EmbeddingLayer(100 => 64; positions = :none)
	scaled = EmbeddingLayer(100 => 64; positions = :none, scale = true)
	ps, st = setup(Xoshiro(7), plain)
	@assert first(scaled(ids, ps, st)) ≈ 8 .* first(plain(ids, ps, st)) "Scaled by √64 = 8"
	println("  ✓ No positions, and the scale")
	@assert try EmbeddingLayer(100 => 64; positions = :rotary); false catch e; e isa ArgumentError end
	@assert try learned(ones(Int, 129), setup(Xoshiro(1), learned)...); false catch e; e isa ArgumentError end
	println("✅ The embedding layer of a transformer works correctly!")
end

test_unit_embedding_layer_of_transformer()

# %% [markdown]
#=
### A Batch of Sequences

Module 10 left sequences of different lengths; a batch is a matrix $(T, B)$. `pad_sequences` fills each sequence up
to the longest (or to a length given, cutting longer ones) with a padding number, and returns a mask, `true` where a
token is real. The padded places still have vectors, and still send gradients to the padding number's column; the
mask is how later layers ignore them: attention (Module 12) gives them no weight, and a loss leaves them out.
=#

# %% export
"""
    pad_sequences(sequences, pad_id; length = nothing) -> (ids, mask)

The token numbers of `sequences` as one matrix `ids` of size `(T, B)`, each sequence a column, filled with `pad_id`
after its end, and `mask`, a `BitMatrix` of that size, `true` where a token is real. `T` is `length`, cutting longer
sequences, or the longest sequence's length.
"""
function pad_sequences(sequences, pad_id::Integer; length = nothing)
	# TODO: Fill a matrix with `pad_id`, then copy each sequence into its column.
	#
	# APPROACH:
	# 1. `T`: `length`, or the longest sequence (`maximum(Base.length, sequences; init = 0)`); `B` the number of
	#    sequences
	# 2. `ids = fill(pad_id, T, B)`, `mask = falses(T, B)`
	# 3. For column `b`, `n = min(Base.length(sequence), T)`: `ids[1:n, b] = sequence[1:n]` and `mask[1:n, b] .= true`
	#
	# EXAMPLE:
	# >>> pad_sequences([[5, 6, 7], [8]], 1)
	# ([5 8; 6 1; 7 1], Bool[1 1; 1 0; 1 0])
	#
	# HINT: The keyword is named `length`, so Julia's `length` is `Base.length` inside this function
	# BEGIN SOLUTION
	T = length === nothing ? maximum(Base.length, sequences; init = 0) : length
	ids = fill(Int(pad_id), T, Base.length(sequences))
	mask = falses(T, Base.length(sequences))
	for (b, sequence) in enumerate(sequences)
		n = min(Base.length(sequence), T)
		ids[1:n, b] = sequence[1:n]
		mask[1:n, b] .= true
	end
	return ids, mask
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: A Batch of Sequences

**What we're testing**: padding to the longest, to a length given, cutting, and the mask
**Why it matters**: a batch must be a matrix, and later layers must know which of its places are real
**Expected**: the example's matrix and mask; a length of 2 cuts the first sequence
=#

# %% test
function test_unit_pad_sequences()
	println("🧪 Unit Test: A Batch of Sequences...")
	ids, mask = pad_sequences([[5, 6, 7], [8]], 1)
	@assert ids == [5 8; 6 1; 7 1] && mask == Bool[1 1; 1 0; 1 0] "Padded to the longest"
	ids, mask = pad_sequences([[5, 6, 7], [8]], 9; length = 2)
	@assert ids == [5 8; 6 9] && mask == Bool[1 1; 1 0] "Cut to 2, padded with 9"
	ids, mask = pad_sequences([[5], Int[]], 1)
	@assert ids == [5 1] && mask == Bool[1 0] "An empty sequence is all padding"
	println("  ✓ Padded, cut, and masked")
	println("✅ A batch of sequences works correctly!")
end

test_unit_pad_sequences()

# %% [markdown]
#=
## 📊 Systems Analysis: The Costs of an Embedding Table

### How Large the Tables Are

| Model | $V$ | $D$ | Parameters | `Float16` | `Float32` and Adam (16 bytes each) |
|:---|---:|---:|---:|---:|---:|
| BERT-Base | 30,522 | 768 | 23.4 million | 46.9 MB | 375 MB |
| GPT-2 Small | 50,257 | 768 | 38.6 million | 77.2 MB | 618 MB |
| Llama 3 8B | 128,256 | 4,096 | 525.3 million | 1.05 GB | 8.4 GB |
| Gemma 2 2B | 256,000 | 2,304 | 589.8 million | 1.18 GB | 9.4 GB |

$$\text{memory} = V \cdot D \cdot \text{bytes per number}$$

In Gemma 2 2B, of about 2.6 billion parameters, the table is 22.6%. Training keeps, for each parameter, the weight,
its gradient and Adam's two moments (Module 07): 16 bytes in `Float32`, four times the table.
=#

# %%
"""Milliseconds of the fastest of `runs` calls of `f`, after one to compile it."""
function milliseconds(f; runs = 5)
	f()
	return minimum(1000 * @elapsed(f()) for _ in 1:runs)
end

# %% [markdown]
#=
### The Lookup Is Bound by Memory

A lookup moves $4D$ bytes for each token and computes nothing. The table below looks up a batch of $128 \times 32$
tokens, drawn at random, in tables of 1,000 to 100,000 tokens of $D = 512$, and compares with the textbook's view of
the lookup as a product with one-hot vectors, `matmul` of the table and a $(V, T B)$ matrix of zeros and ones.
=#

# %%
function analyze_lookup_speed()
	println("📊 The Lookup Is Bound by Memory (D = 512, 128 × 32 tokens)")
	println(rpad("V", 9), lpad("Table (MB)", 12), lpad("Lookup (ms)", 13), lpad("GB/s moved", 12),
		lpad("One-hot product (ms)", 22), lpad("Slower", 9))
	rng = Xoshiro(11)
	for vocabulary in (1_000, 10_000, 100_000)
		table = randn(rng, Float32, 512, vocabulary)
		ids = rand(rng, 1:vocabulary, 128, 32)
		lookup = milliseconds(() -> embedding_lookup(table, ids))
		moved = 2 * 512 * 4 * length(ids) / (lookup / 1000) / 1e9
		row = rpad(vocabulary, 9) * lpad(round(4 * 512 * vocabulary / 1e6; digits = 1), 12) *
			lpad(round(lookup; digits = 3), 13) * lpad(round(moved; digits = 1), 12)
		if vocabulary <= 10_000
			one_hot = zeros(Float32, vocabulary, length(ids))
			for (k, id) in enumerate(ids)
				one_hot[id, k] = 1
			end
			product = milliseconds(() -> table * one_hot; runs = 2)
			@assert table * one_hot ≈ reshape(embedding_lookup(table, ids), 512, :) "The same vectors"
			row *= lpad(round(product; digits = 1), 22) * lpad(string(round(Int, product / lookup), "×"), 9)
		end
		println(row)
	end
end

analyze_lookup_speed()

# %% [markdown]
#=
**What the measurement shows**: a lookup of 4,096 tokens took 1.2 to 1.8 ms whatever the table, 2 MB or 205 MB:
it reads and writes 16.8 MB, 9 to 14 GB a second, and computes nothing. The table's size hardly mattered, as each
token's column, 2 KB, is a read of its own wherever it is. The one-hot product computed the same vectors 11 times
slower for 1,000 tokens and 262 times slower for 10,000: its work grows with $V$, multiplying by zeros, while the
lookup's does not; for 100,000 tokens its one-hot matrix alone would take 1.6 GB.
=#

# %% [markdown]
#=
### The Walk Back Writes the Whole Table

Your rule makes a gradient the size of the table, zeros but in the columns used. A batch uses few columns: the table
below takes a batch of 32 sequences of 128 tokens of this course's text, tokenised by Module 10's BPE, and counts the
columns it uses; then times the rule against a sparse walk back, which keeps only the columns used and their numbers,
for a table of GPT-2's size, $50{,}257 \times 768$.
=#

# %%
"""The gradient of a lookup as the columns used, `(D, U)`, and their numbers: what a sparse optimiser updates."""
function sparse_embedding_gradient(Δ, ids, dimension)
	used = unique(ids)
	place = Dict(id => k for (k, id) in enumerate(used))
	columns = zeros(Float32, dimension, length(used))
	Δcolumns = reshape(Δ, dimension, :)
	for (k, id) in enumerate(ids)
		@views columns[:, place[id]] .+= Δcolumns[:, k]
	end
	return columns, used
end

function analyze_scatter_cost()
	println("📊 The Walk Back Writes the Whole Table (V = 50,257, D = 768)")
	folder = joinpath(pkgdir(Spinther), "course")
	texts = [cell.captures[1] for file in sort(readdir(folder)) if occursin(r"^0[1-9]_.*\.jl$", file)
		for cell in eachmatch(r"# %% \[markdown\]\n#=\n(.*?)\n=#"s, read(joinpath(folder, file), String))]
	tokeniser = train!(BPETokeniser(; vocabulary_size = 2000), texts)
	stream = reduce(vcat, [encode(tokeniser, text) for text in texts])
	ids = reshape(stream[1:(128 * 32)], 128, 32)
	println("A batch of ", length(ids), " tokens of the course's text uses ", length(unique(ids)), " different tokens")
	vocabulary, dimension = 50_257, 768
	table = randn(Xoshiro(12), Float32, dimension, vocabulary)
	Δ = randn(Xoshiro(13), Float32, dimension, size(ids)...)
	_, pullback = rrule(embedding_lookup, table, ids)
	dense = milliseconds(() -> pullback(Δ); runs = 3)
	sparse = milliseconds(() -> sparse_embedding_gradient(Δ, ids, dimension); runs = 3)
	lookup = milliseconds(() -> embedding_lookup(table, ids); runs = 3)
	columns, used = sparse_embedding_gradient(Δ, ids, dimension)
	@assert first(pullback(Δ))[:, used] == columns "The same gradient in the columns used"
	println(rpad("Lookup", 28), lpad(round(lookup; digits = 2), 9), " ms")
	println(rpad("Walk back, dense (yours)", 28), lpad(round(dense; digits = 2), 9), " ms, ",
		round(4 * dimension * vocabulary / 1e6; digits = 1), " MB written")
	println(rpad("Walk back, sparse", 28), lpad(round(sparse; digits = 2), 9), " ms, ",
		round(4 * dimension * length(used) / 1e6; digits = 2), " MB written")
	println("Columns used: ", round(100length(used) / vocabulary; digits = 2), "% of the table")
end

analyze_scatter_cost()

# %% [markdown]
#=
**What the measurement shows**: the 4,096 tokens of the batch, from a tokeniser of 2,000 tokens, used 944 different
ones, 1.88% of a table of GPT-2's size. Your walk back wrote the whole table, 154.4 MB, in 30.65 ms, more than 9
times the lookup it reverses; the sparse one wrote the 944 columns used, 2.9 MB, in 0.96 ms, 32 times faster, with the
same values in those columns. A real tokeniser of 50,257 tokens uses more of them in a batch, but still a few
percent; the rest of the dense gradient is zeros, written and then read again by the optimiser.
=#

# %% [markdown]
#=
### Tokens Against Positions: the Norms Added

The vectors added at the input must be of comparable size, or one drowns the other. The norms below are for
$V = 50{,}000$ and $D = 512$: a token's vector with this module's initialisation, with the transformer paper's,
$\mathcal{N}(0, 1/D)$, each scaled by $\sqrt{D}$ or not, against a column of the sinusoidal table and one of the
learned positions.
=#

# %%
function analyze_position_scales()
	println("📊 Tokens Against Positions (V = 50,000, D = 512)")
	vocabulary, dimension = 50_000, 512
	norm_of(columns) = sum(sqrt(sum(abs2, column)) for column in eachcol(columns)) / size(columns, 2)
	xavier = initial_parameters(Xoshiro(14), Embedding(vocabulary => dimension)).weight
	paper = randn(Xoshiro(15), Float32, dimension, vocabulary) ./ sqrt(Float32(dimension))
	sines = norm_of(sinusoidal_table(512, dimension))
	learned = norm_of(initial_parameters(Xoshiro(16), PositionalEncoding(512, dimension)).positions)
	println(rpad("Vector", 44), lpad("Mean norm", 11), lpad("÷ sinusoidal", 14))
	for (name, value) in ("Token, Xavier (this module)" => norm_of(xavier),
		"Token, Xavier, × √D" => sqrt(dimension) * norm_of(xavier),
		"Token, N(0, 1/D) (the paper)" => norm_of(paper),
		"Token, N(0, 1/D), × √D" => sqrt(dimension) * norm_of(paper),
		"Position, sinusoidal" => sines, "Position, learned (uniform ±√(2/D))" => learned)
		println(rpad(name, 44), lpad(round(value; digits = 3), 11), lpad(round(value / sines; digits = 3), 14))
	end
end

analyze_position_scales()

# %% [markdown]
#=
**What the measurement shows**: with the paper's initialisation a token's vector has a norm of 1.0, and
multiplied by $\sqrt{512}$, 22.6, $\sqrt 2$ times a sinusoidal column's 16.0: the two signals are of one size, as
the scaling intends. With this module's, Xavier's over $V + D$, the token's norm is 0.142; scaled, 3.22, a fifth of the
position's, which still dominates the sum. The learned positions, uniform within $\pm\sqrt{2/D}$, have a norm of 0.815,
nearer the tokens' without scaling. The factor $\sqrt{D}$ is right only for the initialisation it was made for.
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again; then text from Module 10's tokeniser, padded into a batch, through an `EmbeddingLayer`, with
the gradient of a loss that the mask keeps off the padding.
=#

# %% test
function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_embedding_lookup()
	test_unit_embedding_backward()
	test_unit_embedding_layer()
	test_unit_positional_encoding()
	test_unit_sinusoidal_table()
	test_unit_embedding_layer_of_transformer()
	test_unit_pad_sequences()
	println("Running integration scenarios...")
	corpus = ["the cat sat on the mat", "the dog chased the ball", "a big cat sat here"]
	tokeniser = train!(BPETokeniser(; vocabulary_size = 60), corpus)
	pad_id = table_size = vocabulary_size(tokeniser) + 1   # a column of its own for padding
	ids, mask = pad_sequences([encode(tokeniser, text) for text in corpus], pad_id)
	layer = EmbeddingLayer(table_size => 16; max_length = 32, scale = true)
	ps, st = setup(Xoshiro(20), layer)
	h, _ = layer(ids, ps, st)
	@assert size(h) == (16, size(ids)...) "(D, T, B) for the padded batch"
	println("  ✓ Text, tokenised and padded, embedded as (D, T, B)")
	keep = reshape(Float32.(mask), 1, size(mask)...)
	unmasked = first(value_and_gradient(p -> sum_along(first(layer(ids, p, st))), ps)[2])
	masked = first(value_and_gradient(p -> sum_along(multiply(first(layer(ids, p, st)), keep)), ps)[2])
	@assert any(!iszero, unmasked.token.weight[:, pad_id]) "Unmasked, padding trains its column"
	@assert iszero(masked.token.weight[:, pad_id]) "Masked, it does not"
	@assert iszero(masked.positions.positions[:, (size(ids, 1) + 1):end]) "Positions past the batch get nothing"
	println("  ✓ The mask keeps the padding's column out of training")
	for kind in (:learned, :sinusoidal, :none)
		other = EmbeddingLayer(table_size => 16; max_length = 32, positions = kind)
		@assert size(first(other(ids, setup(Xoshiro(21), other)...))) == (16, size(ids)...)
	end
	println("  ✓ The three kinds of positions")
	println("🎉 ALL TESTS PASSED! Module 11 is complete.")
end

test_module()

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: The Memory of a Table

**Question**: a table of $V = 50{,}000$ and $D = 512$: how many parameters, how many MB in `Float32`, and how many to
train it with Adam?

**Consider**:
- $50{,}000 \times 512 = 25.6$ million; 102.4 MB; four times that, 409.6 MB, with its gradient and Adam's two moments
- An untied output layer, $D \times V$ again, pays the same twice: why do many models tie the two, using one table for
  the input and the output?
- Gemma 2 2B: a vocabulary of 256,000 makes the table 22.6% of the model. Halving $V$, or halving $D$: which costs the
  model less?

### Question 2: Memory, Not Arithmetic

**Question**: a batch of $32 \times 128$ tokens at $D = 512$ moves how many bytes, and performs how many operations?

**Consider**:
- $4{,}096 \times 512 \times 4 = 8.39$ MB read, and as many written; no multiplication at all
- 📊's rates in GB/s against your machine's memory bandwidth: the lookup is bound by memory, as the textbook's 6.8.3
  says of recommendation models
- 📊's one-hot product computed the same vectors: what did it spend its time on?

### Question 3: The Gradient of a Table

**Question**: a batch uses a few thousand of 50,257 columns; your walk back writes all of them. What does that cost at
each step, and what do production systems do instead?

**Consider**:
- 📊's dense and sparse walks back, and the megabytes each writes
- Adam's moments must be updated for every column, used or not, unless the optimiser is sparse too: what happens to a
  rare token's moments while it is not used?
- The textbook's recommendation models, whose tables span devices: a gradient the size of the table is not possible

### Question 4: Learned, Sinusoidal, Rotary

**Question**: a model trained on sequences of 2,048 tokens is given 2,049. What does each kind of position do?

**Consider**:
- Learned: no column 2,049, an error (your `check_positions`)
- Sinusoidal: a column for any position, but attention never saw the angles past 2,048 in training
- Rotary (RoPE, the textbook's 6.7.2): a query and a key rotated by their positions, so that their product depends on
  their distance alone; methods such as position interpolation stretch it to longer contexts with little training

After these, consider: what surprised you most? Which trade-offs did you meet, memory or time, parameters or
computation?
=#

# %% [markdown]
#=
## ⭐ Aha Moment: The Geometry Is Learned

**What you built:** an embedding layer, which turns token numbers into vectors that training can move.

**Why it matters:** nothing in tokens 5 and 10 says they belong together; a gradient can put them together, which is
how a language model comes to place words used alike near each other. Twenty steps of gradient descent on the
distance between two columns, through your rule:
=#

# %%
function demo_embeddings()
	println("🎯 AHA MOMENT: The Geometry Is Learned")
	layer = Embedding(100 => 32)
	ps, st = setup(Xoshiro(30), layer)
	cosine(u, v) = sum(u .* v) / sqrt(sum(abs2, u) * sum(abs2, v))
	weight = copy(ps.weight)
	println("Before: cos(token 5, token 10) = ", round(cosine(weight[:, 5], weight[:, 10]); digits = 3), " (random)")
	touched = Int[]
	for _ in 1:20
		_, (gradient,) = value_and_gradient(weight) do w
			vectors = embedding_lookup(w, [5, 10])
			difference = subtract(vectors[:, 1], vectors[:, 2])
			return sum_along(multiply(difference, difference))
		end
		touched = findall(column -> any(!iszero, column), collect(eachcol(gradient)))
		weight .-= 0.1f0 .* gradient
	end
	println("After 20 steps: cos(token 5, token 10) = ", round(cosine(weight[:, 5], weight[:, 10]); digits = 3))
	println("Columns that received a gradient: ", touched, ", of ", layer.vocabulary)
	println("✨ The geometry is learned, and only the columns looked up change!")
end

demo_embeddings()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Embeddings

Congratulations! You have built the input of every language model.

### Key Accomplishments
- `embedding_lookup`, a gather of columns, and its rule, a scatter-add into them
- `Embedding`, a table of $(D, V)$ in Lux's layout, with Xavier's initialisation
- `PositionalEncoding`, learned, and `sinusoidal_table`, computed, and `EmbeddingLayer`, which keeps the first among
  its parameters and the second in its state
- `pad_sequences`, a batch of sequences as one matrix with its mask
- All tests pass (`test_module()`), up to a mask that keeps padding out of training

### Systems Insights Discovered
- **A lookup moves memory and computes nothing**: 4,096 tokens in 1.2 to 1.8 ms whatever the table's size, while the
  one-hot product of the same vectors was 11 to 262 times slower, its work growing with $V$
- **The dense gradient costs more than the lookup**: a batch used 1.88% of a table of GPT-2's size, and your walk back
  wrote all 154.4 MB of it, 9 times the lookup's time; a sparse one was 32 times faster
- **Scaling by $\sqrt{D}$ assumes an initialisation**: with the paper's, the tokens and the sinusoidal positions are
  of one size; with Xavier's, the positions are 5 times the scaled tokens
- **Where a table lives says whether it trains**: learned positions are parameters, the sinusoidal table is state
- **Padding trains unless masked**: its column received gradients until the mask kept them off

### Ready for Next Steps
Tokens are now vectors, with their positions in them.

**Next**: Module 12 lets the vectors of a sequence look at each other, by attention, the operation transformers are
built on.
=#
