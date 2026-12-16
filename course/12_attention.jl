# Module 12 of Spinther: Attention.
# The source of notebooks/12_attention.ipynb, src/attention.jl and test/modules/12_attention.jl, written from it by
# scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 12: Attention

Welcome to Module 12! You are about to build the operation that transformers are built on: each token of a sequence
looks at the others, weighs them, and takes from them what it needs.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 12: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: Tensors, layers, autograd, optimisers, training, convolutions, tokenisers, and embeddings that turn
token numbers into vectors with their positions (Modules 01 to 11).
**You'll Build**: `scaled_dot_product_attention`, from three steps you write (scores, scale, mask), the causal and
padding masks, and `MultiHeadAttention`, which runs several attentions side by side.
**You'll Enable**: The transformer block of Module 13, the key-value cache of Module 18, and the language model of
Module 20.

**Connection Map**:
```
Embeddings (Module 11) → Attention → Transformers (Module 13) → KV cache (Module 18)
  (D, T, B) vectors       each token looks at the others
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Write scaled dot-product attention from its formula, and see the $T \times T$ matrix it makes
2. Derive the scale $1/\sqrt{d}$ from the variance of a dot product, and see what it prevents
3. Hide the future from each token with a causal mask, and padding with a padding mask, both before the softmax
4. Split vectors into heads and merge them back, so that all the heads of a batch are computed in one pass
5. Measure attention's quadratic growth in time and memory, and the memory that training adds
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/12_attention.ipynb`.
**Building Side:** The same code is in the package, in `src/attention.jl`.

```julia
using Spinther   # scaled_dot_product_attention, causal_mask, MultiHeadAttention, and Modules 01 to 11
```

**Why this matters:**
- **Learning:** each step of attention is a function of a few lines, so the $T^2$ of each is in plain sight
- **Building:** `MultiHeadAttention` is half of Module 13's transformer block
- **Comparison:** TinyTorch follows PyTorch: vectors $(B, S, D)$, each a row, and scores $(B, S_q, S_k)$, the keys
  along the last dimension. Spinther follows NNlib's `dot_product_attention`, which Flux and Lux use: vectors
  $(D, T, B)$, each a column, and scores $(T_k, T_q, \ldots)$, the keys down the first dimension, so that the weights
  of a query are a column, contiguous in Julia's memory, and the softmax runs along `dims = 1`. A mask is `true`
  where a key may be seen, as in TinyTorch and NNlib; PyTorch's boolean `attn_mask` is `true` where it may not
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: Modules 01 (Tensor), 02 (Activations), 03 (Layers) and 06 (Autograd); Modules 10 and 11 for the
integration test.

**External Dependencies**: Julia's standard library `Random`.

**Spinther Dependencies**: `matmul`, `multiply`, `permute`, `reshape_to`, `transpose_dims` and `masked_fill` of
Module 01, `softmax` of Module 02, `Layer`, `setup` and `Linear` of Module 03, `value_and_gradient` of Module 06, and
`BPETokeniser`, `EmbeddingLayer` and `pad_sequences` of Modules 10 and 11 for the integration test. All from the
package.

**Dependency Flow**:

| Step | Operation | Formula | Size |
|:---|:---|:---|:---|
| **1. Projections** | queries, keys, values | $Q = W_Q X$, $K = W_K X$, $V = W_V X$ | $(D, T, B)$ |
| **2. Heads** | split $D$ into $H$ heads of $d = D/H$ | | $(d, T, H, B)$ |
| **3. Scores** | each key against each query | $S = K^\top Q / \sqrt{d}$ | $(T, T, H, B)$ |
| **4. Mask** | $-\infty$ where a key may not be seen | `masked_fill` | $(T, T, H, B)$ |
| **5. Weights** | softmax over the keys | $A = \text{softmax}(S)$, each column sums to 1 | $(T, T, H, B)$ |
| **6. Mixture** | the values weighted | $Y = V A$ | $(d, T, H, B)$ |
| **7. Merge and project** | heads back into $D$, then mixed | $W_O\, Y$ | $(D, T, B)$ |
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **6.6 Attention: Dynamic Processing** (p. 308): queries, keys and values (6.6.2, with Figure 6.10, p. 311), the
  computation as matrices and as loops, both $\mathcal{O}(S^2 \times d_\text{head})$ (6.6.3, Listing 6.7, p. 313),
  and its costs in memory (6.6.4).
- **6.7 Transformers: Parallel Sequence Processing** (p. 314): why the scores are divided by $\sqrt{d_\text{head}}$,
  multi-head attention (6.7.2, p. 315), self-attention and its heads as code (Listing 6.8, p. 318), and the memory of
  long contexts (6.7.4, Figure 6.14, p. 321).
- **8.6.4 FlashAttention: IO-aware attention optimisation** (p. 447): attention computed in tiles, never writing the
  $T \times T$ matrix to memory.

In *Speech and Language Processing* (Jurafsky and Martin), draft of 2026-08-19,
[web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/):

- **7.1 Attention** (p. 179): attention as a weighted sum of earlier tokens, a head's queries, keys and values and the
  scale (eq. 7.9 to 7.14, p. 182), and multi-head attention (eq. 7.15 to 7.20, p. 183).
- **7.3 Parallelising computation using a single matrix X** (p. 188): $QK^\top$ for all tokens at once, the mask that
  hides the future (p. 189), and the heads computed together (eq. 7.36 to 7.38, p. 191). The book's vectors are rows;
  this module's are columns, so its $QK^\top$ is $K^\top Q$ here.
=#

# %% [markdown]
#=
Your code uses earlier modules' functions; it imports them from the package, so that this module works whether or not
you finished those. The functions this module gives a new method are imported by `import`.
=#

# %%
using Spinther: Layer, setup, Linear, matmul, multiply, permute, reshape_to, transpose_dims, masked_fill, softmax
using Spinther: sum_along, value_and_gradient
using Spinther: BPETokeniser, train!, encode, vocabulary_size, EmbeddingLayer, pad_sequences
import Spinther: initial_parameters, initial_states, parameter_count
using Random

# %% export
export check_attention_shapes, attention_scores, scale_scores, causal_mask, padding_mask, apply_mask
export scaled_dot_product_attention, split_heads, merge_heads, MultiHeadAttention

# %% [markdown]
#=
## 💡 Introduction: What Is Attention?

Attention lets each token of a sequence gather information from every other directly. A recurrent network passes it
along one step at a time; a convolution sees a window; attention connects every pair, in one step, at a cost that
grows with the square of the sequence's length.

| Architecture | How information moves | Steps between two tokens | Parallel work | Memory |
|:---|:---|:---|:---|:---|
| **Recurrent (RNN, LSTM)** | a hidden state passed on | $\mathcal{O}(T)$ | $\mathcal{O}(1)$, one step after another | $\mathcal{O}(T D)$ |
| **Convolution (1-D)** | a window that slides | $\mathcal{O}(T / k)$ layers | $\mathcal{O}(T)$ | $\mathcal{O}(T D)$ |
| **Attention** | a weight for every pair | $\mathcal{O}(1)$ | $\mathcal{O}(T^2)$ | $\mathcal{O}(T^2)$ for each head |

In *Attention Is All You Need* (Vaswani and others, 2017):
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V$$
with vectors as rows. With vectors as columns, as here, the same operation is
$$\text{Attention}(Q, K, V) = V\, \text{softmax}\left(\frac{K^\top Q}{\sqrt{d}}\right)$$
where the softmax runs down each column: column $i$ is query $i$'s weights over the keys.
=#

# %% [markdown]
#=
## 📐 Foundations: The Mathematics of Attention

Attention is a soft lookup in a table of keys and values. A query $q_i$ is compared with every key $k_j$; the scores
become weights by a softmax; the output is the values weighted.

### The Five Steps

1. **Scores**: $s_{ji} = k_j \cdot q_i = \sum_{c=1}^{d} K[c, j]\, Q[c, i]$, or as matrices $S = K^\top Q$, of size
   $(T_k, T_q)$
2. **Scale**: $S / \sqrt{d}$. If the entries of $q$ and $k$ have mean 0 and variance 1, their dot product is a sum of
   $d$ products of variance 1: its variance is $d$, its typical size $\sqrt{d}$. Dividing by $\sqrt{d}$, not $d$,
   brings the variance back to 1, whatever $d$ is
3. **Mask**: where key $j$ may not be seen by query $i$, the score becomes $-\infty$
4. **Softmax**: $A[j, i] = e^{s_{ji}} / \sum_{m} e^{s_{mi}}$, down each column; $e^{-\infty} = 0$, so a masked key
   gets weight 0, and each column sums to 1
5. **Mixture**: $y_i = \sum_j A[j, i]\, v_j$, or $Y = V A$, of size $(d, T_q)$

### Sizes and Work

| Stage | Symbol | Size | Floating-point operations for each head |
|:---|:---|:---|:---|
| Queries, keys, values | $Q, K, V$ | $(d, T, B)$ | |
| Scores | $S = K^\top Q$ | $(T, T, B)$ | $2 B T^2 d$ |
| Weights | $A = \text{softmax}(S)$ | $(T, T, B)$ | $3 B T^2$ (exponential, sum, division) |
| Output | $Y = V A$ | $(d, T, B)$ | $2 B T^2 d$ |

$$\text{operations} = 4 B T^2 d + 3 B T^2, \quad \text{quadratic in } T$$

### The Weights Under a Causal Mask

A language model predicts each token from those before it, so query $i$ may see keys $j \le i$. With keys down the
rows, the weights are an upper triangle: column $i$ has weights in its first $i$ rows.

| Key $j$ ↓, query $i$ → | "The" ($i = 1$) | "cat" ($i = 2$) | "sat" ($i = 3$) | "down" ($i = 4$) |
|:---|:---:|:---:|:---:|:---:|
| **"The"** ($j = 1$) | 1.00 | 0.35 | 0.10 | 0.15 |
| **"cat"** ($j = 2$) | 0 | 0.65 | 0.45 | 0.25 |
| **"sat"** ($j = 3$) | 0 | 0 | 0.45 | 0.20 |
| **"down"** ($j = 4$) | 0 | 0 | 0 | 0.40 |
| **Sum of the column** | 1.00 | 1.00 | 1.00 | 1.00 |

This is the transpose of the lower triangle in TinyTorch and the textbooks, whose scores have a row for each query.
=#

# %% [markdown]
#=
## 🏗️ Implementation: Scaled Dot-Product Attention

You build attention from three small steps, scores, scale and mask, then put them together. Each works on any number
of batch dimensions after the first two: `(d, T)` for a sequence, `(d, T, B)` for a batch, `(d, T, H, B)` for the
heads of a batch. TinyTorch's leading `...` are trailing here.

```
The same computation with loops, for one sequence:

for i in 1:T                 # each query
    for j in 1:T             # each key
        s = 0
        for c in 1:d         # the dot product
            s += K[c, j] * Q[c, i]
        end
        S[j, i] = s / sqrt(d)
    end
end
```

Two loops of $T$: $T^2$ dot products, the $\mathcal{O}(T^2)$ that 📊 measures.

### Shapes Checked

A function that is given checks that queries, keys and values fit together.
=#

# %% export
"""
    check_attention_shapes(Q, K, V)

Throws unless `Q`, `K` and `V`, of sizes `(d, T_q, batch...)`, `(d, T_k, batch...)` and `(d_v, T_k, batch...)`, fit
together: queries and keys of one dimension `d`, as many keys as values, and the same batch dimensions.
"""
function check_attention_shapes(Q, K, V)
	ndims(Q) >= 2 || throw(DimensionMismatch(
		"queries must be at least (d, T), got size $(size(Q))\n" *
		"  💡 Each vector is a column: (d, T) for a sequence, (d, T, B) for a batch"))
	ndims(Q) == ndims(K) == ndims(V) || throw(DimensionMismatch(
		"queries, keys and values of $(ndims(Q)), $(ndims(K)) and $(ndims(V)) dimensions"))
	size(Q, 1) == size(K, 1) || throw(DimensionMismatch(
		"queries of dimension $(size(Q, 1)) and keys of dimension $(size(K, 1))\n" *
		"  💡 A score is the dot product of a query and a key: they need one dimension"))
	size(K, 2) == size(V, 2) || throw(DimensionMismatch(
		"$(size(K, 2)) keys and $(size(V, 2)) values: each key needs its value"))
	size(Q)[3:end] == size(K)[3:end] == size(V)[3:end] || throw(DimensionMismatch(
		"batch dimensions $(size(Q)[3:end]), $(size(K)[3:end]) and $(size(V)[3:end]) differ"))
	return nothing
end

# %% [markdown]
#=
### Scores

Each key against each query: $S = K^\top Q$. Module 01's `matmul` multiplies the matrices of a batch of three
dimensions, so the batch dimensions are made one first, and given back after.

```
K (d, T_k, n) → transposed (T_k, d, n),  times  Q (d, T_q, n)  →  S (T_k, T_q, n)
S[j, i, b] = how well key j answers query i
```
=#

# %% export
"""
    attention_scores(Q, K)

The dot product of each key with each query: `S[j, i, ...] = K[:, j, ...] ⋅ Q[:, i, ...]`, of size
`(T_k, T_q, batch...)`.
"""
function attention_scores(Q, K)
	# TODO: Multiply the transposed keys by the queries, a batch of matrices.
	#
	# APPROACH:
	# 1. `batch = size(Q)[3:end]`, the batch dimensions, maybe none
	# 2. `q = reshape_to(Q, size(Q, 1), size(Q, 2), :)`, and `k` the same of `K`: three dimensions each
	# 3. `scores = matmul(transpose_dims(k, 1, 2), q)`, of size `(T_k, T_q, n)`
	# 4. Return `reshape_to(scores, size(K, 2), size(Q, 2), batch...)`
	#
	# EXAMPLE:
	# >>> attention_scores(ones(Float32, 4, 3), ones(Float32, 4, 2))
	# 2×3 Matrix{Float32}:
	#  4.0  4.0  4.0
	#  4.0  4.0  4.0
	#
	# HINT: `reshape_to` and `transpose_dims` have rules, so the scores of a `Variable` are recorded
	# BEGIN SOLUTION
	batch = size(Q)[3:end]
	q = reshape_to(Q, size(Q, 1), size(Q, 2), :)
	k = reshape_to(K, size(K, 1), size(K, 2), :)
	scores = matmul(transpose_dims(k, 1, 2), q)
	return reshape_to(scores, size(K, 2), size(Q, 2), batch...)
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Attention Scores

**What we're testing**: the size of the scores, and each score against a dot product written out
**Why it matters**: a key and a query swapped give the transpose, which a square matrix does not reveal by its size
**Expected**: $(T_k, T_q)$ and $(T_k, T_q, B)$; ones of dimension 4 give 4
=#

# %% test
using Random: Xoshiro

function test_unit_attention_scores()
	println("🧪 Unit Test: Attention Scores...")
	@assert attention_scores(ones(Float32, 4, 3), ones(Float32, 4, 2)) == fill(4.0f0, 2, 3) "(T_k, T_q), ones give d"
	Q = randn(Xoshiro(1), Float32, 5, 3, 2)
	K = randn(Xoshiro(2), Float32, 5, 4, 2)
	scores = attention_scores(Q, K)
	@assert size(scores) == (4, 3, 2) "(T_k, T_q, B)"
	@assert all(scores[j, i, b] ≈ sum(K[:, j, b] .* Q[:, i, b]) for j in 1:4, i in 1:3, b in 1:2) "Key j ⋅ query i"
	@assert size(attention_scores(randn(Float32, 5, 3, 2, 2), randn(Float32, 5, 3, 2, 2))) == (3, 3, 2, 2) "Heads"
	println("✅ Attention scores work correctly!")
end

test_unit_attention_scores()

# %% [markdown]
#=
### Scaling the Scores

A dot product sums $d$ products. For entries of mean 0 and variance 1 its variance is $d$, so its size grows as
$\sqrt{d}$: from $d = 1$ to $d = 512$, about 23 times. Scores that large push the softmax to put nearly all the weight
on one key, where its gradient vanishes. Dividing by $\sqrt{d}$ matches how the scores grow, and keeps their variance
near 1 whatever $d$ is; 📊 measures it.
=#

# %% export
"""
    scale_scores(scores, d)

The scores divided by `sqrt(d)`, `d` the dimension of the queries and keys: of the model for one head, of a head
(`D ÷ H`) for several.
"""
function scale_scores(scores, d::Integer)
	# TODO: Multiply the scores by 1 / √d, a Float32.
	#
	# EXAMPLE:
	# >>> scale_scores(Float32[4 8], 16)
	# 1×2 Matrix{Float32}:
	#  1.0  2.0
	#
	# HINT: `multiply` has a rule; `1 / sqrt(Float32(d))` keeps the scores in Float32
	# BEGIN SOLUTION
	return multiply(scores, 1 / sqrt(Float32(d)))
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Scaling the Scores

**What we're testing**: the division by $\sqrt{d}$
**Why it matters**: without it the softmax saturates as $d$ grows
**Expected**: for $d = 16$, a division by 4; not by 8, $d/2$, nor by 16
=#

# %% test
function test_unit_scale_scores()
	println("🧪 Unit Test: Scaling the Scores...")
	@assert scale_scores(Float32[4 8], 16) == Float32[1 2] "Divided by √16 = 4"
	@assert eltype(scale_scores(Float32[4 8], 16)) == Float32
	println("✅ Scaling the scores works correctly!")
end

test_unit_scale_scores()

# %% [markdown]
#=
### Masks

A mask says, for each key and each query, whether the query may see the key: `true` where it may. Two kinds:

- **Causal**: query $i$ sees keys $j \le i$, an upper triangle $(T, T)$ with keys down the rows, the same for every
  sequence of the batch
- **Padding**: no query sees a padded key. From `pad_sequences`' mask $(T, B)$, `true` where a token is real, the
  padding mask is that mask with a dimension of 1 for the queries, $(T, 1, B)$, which broadcasts over them

Masks combine by `.&`: `causal_mask(T) .& padding_mask(mask)`, of size $(T, T, B)$, is both.

```
causal_mask(4), keys ↓, queries →     padding_mask for a sequence [a b c PAD]
 1 1 1 1                              1  (key 1 real: every query sees it)
 0 1 1 1                              1
 0 0 1 1                              1
 0 0 0 1                              0  (key 4 padding: no query sees it)
```

`apply_mask` writes $-\infty$ where the mask is `false`, by `masked_fill` of Module 01, whose rule gives those
positions no gradient. The paper writes the same as adding a matrix $M$ of zeros and $-\infty$ to the scores. A mask
here must be of `Bool`s, never of $-\infty$s, and each query must see at least one key: a column of $-\infty$ has no
softmax (Module 02's gives zeros, which hides a bug). Checking a mask costs a pass over it at every call; production
kernels check it once, where it is made.
=#

# %% export
"""
    causal_mask(T) -> BitMatrix

The mask of a model that predicts each token from those before it: `mask[j, i] = j <= i`, key `j` seen by query `i`.
An upper triangle, as NNlib's `make_causal_mask`.
"""
function causal_mask(T::Integer)
	# TODO: A (T, T) BitMatrix, true where the key j is not after the query i.
	#
	# EXAMPLE:
	# >>> causal_mask(3)
	# 3×3 BitMatrix:
	#  1  1  1
	#  0  1  1
	#  0  0  1
	#
	# HINT: A comprehension over `j in 1:T, i in 1:T` makes a matrix with `j` down the rows; `BitMatrix(...)` packs it
	# BEGIN SOLUTION
	return BitMatrix([j <= i for j in 1:T, i in 1:T])
	# END SOLUTION
end

"""
    padding_mask(mask) -> BitArray{3}

From `pad_sequences`' mask, `(T, B)`, `true` where a token is real, the mask of the keys, `(T, 1, B)`: no query sees a
padded key.
"""
padding_mask(mask::AbstractMatrix{Bool}) = BitArray(reshape(mask, size(mask, 1), 1, size(mask, 2)))

"""
    apply_mask(scores, mask)

The scores with `-Inf32` wherever `mask`, an array of `Bool`s that broadcasts to the scores' size, is `false`.
Throws unless the mask is of `Bool`s and each query sees at least one key.
"""
function apply_mask(scores, mask)
	mask isa AbstractArray{Bool} || throw(ArgumentError(
		"an attention mask must be an array of Bools, true where a key may be seen, got $(typeof(mask))\n" *
		"  💡 The mask says which keys to keep; apply_mask writes the -Inf itself\n" *
		"  🔧 For a mask of 0s and 1s, pass mask .== 1"))
	any(iszero, sum(mask; dims = 1)) && throw(ArgumentError(
		"a query of the mask sees no key: its weights would have no softmax\n" *
		"  💡 The keys run down the first dimension: each column needs at least one true\n" *
		"  🔧 A causal mask always lets a query see itself; check a padding mask of an empty sequence"))
	# TODO: Write -Inf32 where the mask is false.
	#
	# EXAMPLE:
	# >>> apply_mask(ones(Float32, 2, 2), causal_mask(2))
	# 2×2 Matrix{Float32}:
	#    1.0  1.0
	#  -Inf   1.0
	#
	# HINT: `masked_fill` writes where its mask is true: give it `.!mask`
	# BEGIN SOLUTION
	return masked_fill(scores, .!mask, -Inf32)
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Masks

**What we're testing**: the causal triangle, the padding mask's size, the $-\infty$ where a key is hidden, and the
errors
**Why it matters**: without the causal mask a language model reads the token it must predict
**Expected**: key 2 hidden from query 1, key 1 seen by both; a mask of numbers and a query that sees nothing refused
=#

# %% test
function test_unit_masks()
	println("🧪 Unit Test: Masks...")
	@assert causal_mask(3) == Bool[1 1 1; 0 1 1; 0 0 1] "Keys down the rows: an upper triangle"
	@assert causal_mask(3) isa BitMatrix
	padding = padding_mask(Bool[1 1; 1 0; 1 0])
	@assert size(padding) == (3, 1, 2) && padding[:, 1, 2] == [true, false, false] "(T, 1, B)"
	@assert size(causal_mask(3) .& padding) == (3, 3, 2) "The two together"
	println("  ✓ Causal and padding masks")
	masked = apply_mask(ones(Float32, 3, 3), causal_mask(3))
	@assert masked[2, 1] == -Inf32 && masked[3, 2] == -Inf32 "Future keys hidden"
	@assert masked[1, 1] == masked[1, 3] == masked[3, 3] == 1 "Past and present kept"
	@assert size(apply_mask(ones(Float32, 3, 3, 2), padding)) == (3, 3, 2) "Broadcast over the queries"
	println("  ✓ -Inf where a key is hidden")
	@assert try apply_mask(ones(Float32, 2, 2), Float32[1 1; 0 1]); false catch e; e isa ArgumentError end "Bools only"
	@assert try apply_mask(ones(Float32, 2, 2), Bool[1 0; 0 0]); false catch e; e isa ArgumentError end "Query 2 sees nothing"
	println("✅ Masks work correctly!")
end

test_unit_masks()

# %% [markdown]
#=
### Bringing It Together: Scaled Dot-Product Attention

The steps you wrote, in order: scores, scale, mask if there is one, softmax down each column, values weighted.

```
Q, K → scores → scale → mask → softmax (dims = 1) → V × weights → output
```

The values are a batch of matrices $(d_v, T_k, n)$, the weights $(T_k, T_q, n)$: their product, $(d_v, T_q, n)$, is
the output, reshaped back to the batch dimensions.
=#

# %% export
"""
    scaled_dot_product_attention(Q, K, V; mask = nothing) -> (output, weights)

Attention: `output = V * softmax(Kᵀ Q / √d)`, down each column, of size `(d_v, T_q, batch...)`, and the weights, of
size `(T_k, T_q, batch...)`, each column summing to 1. `mask`, of `Bool`s broadcasting to the weights' size, is `true`
where a key may be seen. The same code serves one sequence, a batch, and the heads of a batch.
"""
function scaled_dot_product_attention(Q, K, V; mask = nothing)
	check_attention_shapes(Q, K, V)
	# TODO: Put the steps together.
	#
	# APPROACH:
	# 1. `scores = scale_scores(attention_scores(Q, K), size(Q, 1))`
	# 2. If there is a mask, `scores = apply_mask(scores, mask)`
	# 3. `weights = softmax(scores; dims = 1)`: down each column, over the keys
	# 4. `output = matmul(v, w)`, with `v` and `w` the values and weights reshaped to three dimensions
	#    (`reshape_to(V, size(V, 1), size(V, 2), :)`, and the same for the weights)
	# 5. Return `reshape_to(output, size(V, 1), size(Q, 2), size(Q)[3:end]...)` and `weights`
	#
	# EXAMPLE:
	# >>> output, weights = scaled_dot_product_attention(randn(Float32, 8, 4, 2), randn(Float32, 8, 4, 2),
	# ...     randn(Float32, 8, 4, 2));
	# >>> size(output), size(weights)
	# ((8, 4, 2), (4, 4, 2))
	#
	# HINT: Every function here has a rule, so the attention of `Variable`s is recorded for the walk back
	# BEGIN SOLUTION
	scores = scale_scores(attention_scores(Q, K), size(Q, 1))
	if mask !== nothing
		scores = apply_mask(scores, mask)
	end
	weights = softmax(scores; dims = 1)
	v = reshape_to(V, size(V, 1), size(V, 2), :)
	w = reshape_to(weights, size(weights, 1), size(weights, 2), :)
	output = matmul(v, w)
	return reshape_to(output, size(V, 1), size(Q, 2), size(Q)[3:end]...), weights
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Scaled Dot-Product Attention

**What we're testing**: sizes, columns of weights summing to 1, the values against attention written out with loops,
with and without a causal mask, and the walk back: under the causal mask, the first token's output has no gradient
for any later key or value
**Why it matters**: this is the operation of every transformer; a mask that leaks the future in the walk back lets the
model learn from the answer
**Expected**: the loops' values, zeros above the diagonal, and zero gradients for the future
=#

# %% test
"""Attention written out with loops, for the tests: `(d_v, T_q, B)` and `(T_k, T_q, B)`."""
function attention_with_loops(Q, K, V, keep = nothing)
	d, T_q, B = size(Q)
	T_k = size(K, 2)
	weights = zeros(Float32, T_k, T_q, B)
	output = zeros(Float32, size(V, 1), T_q, B)
	for b in 1:B, i in 1:T_q
		s = [keep === nothing || keep[j, i] ? sum(K[:, j, b] .* Q[:, i, b]) / sqrt(d) : -Inf for j in 1:T_k]
		w = exp.(s .- maximum(s))
		weights[:, i, b] = w ./ sum(w)
		output[:, i, b] = sum(weights[j, i, b] .* V[:, j, b] for j in 1:T_k)
	end
	return output, weights
end

function test_unit_scaled_dot_product_attention()
	println("🧪 Unit Test: Scaled Dot-Product Attention...")
	Q, K, V = (randn(Xoshiro(seed), Float32, 8, 4, 2) for seed in 3:5)
	output, weights = scaled_dot_product_attention(Q, K, V)
	@assert size(output) == (8, 4, 2) && size(weights) == (4, 4, 2)
	@assert all(isapprox.(sum(weights; dims = 1), 1; atol = 1e-6)) "Each query's weights sum to 1"
	expected_output, expected_weights = attention_with_loops(Q, K, V)
	@assert isapprox(weights, expected_weights; atol = 1e-5) "softmax(KᵀQ/√d) down each column: is the scale there?"
	@assert isapprox(output, expected_output; atol = 1e-5) "V × weights, the values weighted"
	println("  ✓ Sizes, sums, and the values of the loops")
	output, weights = scaled_dot_product_attention(Q, K, V; mask = causal_mask(4))
	@assert all(weights[j, i, b] == 0 for j in 1:4, i in 1:4, b in 1:2 if j > i) "No weight on the future"
	expected_output, expected_weights = attention_with_loops(Q, K, V, causal_mask(4))
	@assert isapprox(weights, expected_weights; atol = 1e-5) && isapprox(output, expected_output; atol = 1e-5)
	@assert output[:, 1, :] ≈ V[:, 1, :] "The first token sees only itself"
	println("  ✓ The causal mask")
	_, (ΔQ, ΔK, ΔV) = value_and_gradient((q, k, v) -> sum_along(
		first(scaled_dot_product_attention(q, k, v; mask = causal_mask(4)))[:, 1, :]), Q, K, V)
	@assert iszero(ΔK[:, 2:end, :]) && iszero(ΔV[:, 2:end, :]) "Nothing flows back from the future"
	@assert ΔV[:, 1, :] == ones(Float32, 8, 2) "The first token's value gets it all"
	println("  ✓ The walk back respects the mask")
	@assert size(first(scaled_dot_product_attention(Q[:, :, 1], K[:, :, 1], V[:, :, 1]))) == (8, 4) "One sequence"
	@assert try scaled_dot_product_attention(Q, randn(Float32, 6, 4, 2), V); false catch e; e isa DimensionMismatch end
	println("✅ Scaled dot-product attention works correctly!")
end

test_unit_scaled_dot_product_attention()

# %% [markdown]
#=
## 🏗️ Multi-Head Attention: Several Attentions Side by Side

One attention gives each token one weighted average, so it must choose between kinds of relation: the word before,
the subject of the verb, the noun a pronoun refers to. Multi-head attention projects the vectors into $H$ smaller
spaces of $d = D/H$ dimensions and attends in each, so that each head can follow a relation of its own:
$$\text{MultiHead}(X) = W_O \begin{bmatrix} \text{head}_1 \\ \vdots \\ \text{head}_H \end{bmatrix}, \qquad
\text{head}_h = \text{Attention}(Q_h, K_h, V_h)$$
where $Q_h$ is rows $(h - 1)d + 1$ to $hd$ of $Q = W_Q X$, and the same for $K$ and $V$: one projection of $D$ to $D$
for all heads, cut into $H$ pieces. With vectors as columns, the heads are stacked, where the textbooks, with rows,
concatenate them side by side.

### Splitting and Merging the Heads

| Stage | Operation | Size |
|:---|:---|:---|
| **1. Projection** | `Linear(D => D)` on $(D, T B)$ | $(D, T, B)$ |
| **2. Cut $D$ into $(d, H)$** | `reshape_to(x, d, H, T, B)`: head $h$ is rows $(h - 1)d + 1$ to $hd$ | $(d, H, T, B)$ |
| **3. Heads after the tokens** | `permute(x, (1, 3, 2, 4))` | $(d, T, H, B)$ |
| **4. Attention** | `scaled_dot_product_attention`, the heads and the batch as batch dimensions | $(d, T, H, B)$ |
| **5. Heads back before the tokens** | `permute(x, (1, 3, 2, 4))` | $(d, H, T, B)$ |
| **6. Merge** | `reshape_to(x, D, T, B)` | $(D, T, B)$ |
| **7. Output projection** | `Linear(D => D)`, mixing the heads | $(D, T, B)$ |

The reshape costs nothing: it reads the same memory with other sizes, and Julia's columns keep each head's $d$
numbers of a token together. The permutation copies: NNlib leaves the heads before the tokens, $(d, H, T, B)$, and
permutes inside its batched products instead.

### The Same Work as One Head

$H$ heads of $d = D/H$ take $H \cdot 4 T^2 d = 4 T^2 D$ operations, as one head of $D$, and the same four $D \times D$
projections. What changes is memory: $H$ matrices of $T \times T$ instead of one.
=#

# %% export
"""
    split_heads(x, heads)

The vectors `x`, `(D, T, B)` or `(D, T)`, cut into `heads` heads of `D ÷ heads` dimensions: `(D ÷ heads, T, heads, B)`.
Head `h` holds rows `(h - 1) * d + 1` to `h * d` of each vector.
"""
function split_heads(x, heads::Integer)
	D, T, B = size(x, 1), size(x, 2), size(x, 3)
	# TODO: Cut D into (d, heads), then put the heads after the tokens.
	#
	# EXAMPLE:
	# >>> size(split_heads(ones(Float32, 64, 10, 2), 8))
	# (8, 10, 8, 2)
	#
	# HINT: `reshape_to(x, D ÷ heads, heads, T, B)`, then `permute` with `(1, 3, 2, 4)`
	# BEGIN SOLUTION
	return permute(reshape_to(x, D ÷ heads, heads, T, B), (1, 3, 2, 4))
	# END SOLUTION
end

"""
    merge_heads(x)

The heads `x`, `(d, T, H, B)`, merged back into vectors of `d * H` dimensions: `(d * H, T, B)`. The inverse of
`split_heads`.
"""
function merge_heads(x)
	d, T, H, B = size(x)
	# TODO: Put the heads back before the tokens, then merge (d, H) into D.
	#
	# HINT: The permutation (1, 3, 2, 4) is its own inverse
	# BEGIN SOLUTION
	return reshape_to(permute(x, (1, 3, 2, 4)), d * H, T, B)
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Splitting and Merging the Heads

**What we're testing**: the size of the heads, the rows each holds, and a split followed by a merge
**Why it matters**: heads holding the wrong rows give attention that runs, and learns less
**Expected**: head $h$ is rows $(h - 1)d + 1$ to $hd$; a merge gives the vectors back exactly
=#

# %% test
function test_unit_split_merge_heads()
	println("🧪 Unit Test: Splitting and Merging the Heads...")
	x = randn(Xoshiro(6), Float32, 64, 10, 2)
	heads = split_heads(x, 8)
	@assert size(heads) == (8, 10, 8, 2) "(d, T, H, B)"
	@assert all(heads[:, t, h, b] == x[((h - 1) * 8 + 1):(h * 8), t, b] for t in 1:10, h in 1:8, b in 1:2) "Head h's rows"
	println("  ✓ Each head holds its rows")
	@assert merge_heads(heads) == x "A merge undoes a split"
	@assert size(merge_heads(randn(Float32, 8, 10, 8, 2))) == (64, 10, 2)
	@assert size(split_heads(x[:, :, 1], 4)) == (16, 10, 4, 1) "One sequence, a batch of 1"
	println("✅ Splitting and merging the heads work correctly!")
end

test_unit_split_merge_heads()

# %% [markdown]
#=
### The Layer

`MultiHeadAttention(D; heads)` holds four `Linear(D => D)` layers, the projections of queries, keys, values and
output; its parameters are theirs, `(; query, key, value, output)`, $4(D^2 + D)$ numbers. It is self-attention: the
queries, keys and values are all projections of the same vectors. Its call takes the vectors $(D, T, B)$ or $(D, T)$
and a mask; a mask of three dimensions, $(T_k, T_q, B)$ or $(T_k, 1, B)$, is given a dimension of 1 for the heads,
$(T_k, T_q, 1, B)$, so that it broadcasts over them.
=#

# %% export
"""
    MultiHeadAttention(dimension; heads = 1)

Multi-head self-attention: queries, keys and values projected from the same vectors by `Linear(dimension =>
dimension)` each, cut into `heads` heads of `dimension ÷ heads`, attended, merged, and projected by a fourth.

```julia
layer = MultiHeadAttention(64; heads = 8)
ps, st = setup(Xoshiro(1), layer)          # ps.query, ps.key, ps.value, ps.output
y, st = layer(x, ps, st; mask = causal_mask(size(x, 2)))   # x and y (64, T, B)
```
"""
struct MultiHeadAttention <: Layer
	dimension::Int
	heads::Int
	query::Linear
	key::Linear
	value::Linear
	output::Linear
end

function MultiHeadAttention(dimension::Integer; heads::Integer = 1)
	(dimension > 0 && heads > 0) || throw(ArgumentError("the dimension and the heads must be positive"))
	dimension % heads == 0 || throw(ArgumentError(
		"a dimension of $(dimension) does not divide into $(heads) heads (remainder $(dimension % heads))\n" *
		"  💡 Each head gets dimension ÷ heads of each vector\n" *
		"  🔧 Try dimension = $(heads * (dimension ÷ heads + 1)), or heads = 1"))
	return MultiHeadAttention(dimension, heads, (Linear(dimension => dimension) for _ in 1:4)...)
end

Base.show(io::IO, layer::MultiHeadAttention) =
	print(io, "MultiHeadAttention(", layer.dimension, "; heads = ", layer.heads, ")")

"""
    initial_parameters(rng, layer::MultiHeadAttention)

`(; query, key, value, output)`, the parameters of the four projections.

TODO: The parameters of each projection, in that order.

HINT: `initial_parameters(rng, layer.query)`, and the same for the other three
"""
function initial_parameters(rng::AbstractRNG, layer::MultiHeadAttention)
	# BEGIN SOLUTION
	return (; query = initial_parameters(rng, layer.query), key = initial_parameters(rng, layer.key),
		value = initial_parameters(rng, layer.value), output = initial_parameters(rng, layer.output))
	# END SOLUTION
end

parameter_count(layer::MultiHeadAttention) = 4 * parameter_count(layer.query)

"""
    (layer::MultiHeadAttention)(x, ps, st; mask = nothing)

Self-attention of the vectors `x`, `(D, T, B)` or `(D, T)`: an output of the same size, and the state.

TODO: Project, split, attend, merge, project.

APPROACH:
1. `flat = reshape_to(x, D, :)`, the tokens of the batch as columns, for `Linear`
2. `q, _ = layer.query(flat, ps.query, st)`, and `k`, `v` the same; each `split_heads(reshape_to(q, D, T, B), H)`
3. A mask of three dimensions: `reshape(mask, size(mask, 1), size(mask, 2), 1, size(mask, 3))`
4. `y, _ = scaled_dot_product_attention(q, k, v; mask)`
5. `y = merge_heads(y)`; `out, _ = layer.output(reshape_to(y, D, :), ps.output, st)`
6. Return `reshape_to(out, size(x)...), st`
"""
function (layer::MultiHeadAttention)(x, ps, st; mask = nothing)
	ndims(x) in (2, 3) || throw(DimensionMismatch("vectors of (D, T) or (D, T, B), got size $(size(x))"))
	size(x, 1) == layer.dimension || throw(DimensionMismatch(
		"$(layer) expects vectors of $(layer.dimension), got $(size(x, 1)) (input of size $(size(x)))\n" *
		"  💡 Each token is a column: its dimension runs down the first dimension"))
	D, T, B, H = layer.dimension, size(x, 2), size(x, 3), layer.heads
	# BEGIN SOLUTION
	flat = reshape_to(x, D, :)
	q, _ = layer.query(flat, ps.query, st)
	k, _ = layer.key(flat, ps.key, st)
	v, _ = layer.value(flat, ps.value, st)
	q, k, v = (split_heads(reshape_to(a, D, T, B), H) for a in (q, k, v))
	if mask !== nothing && ndims(mask) == 3
		mask = reshape(mask, size(mask, 1), size(mask, 2), 1, size(mask, 3))
	end
	y, _ = scaled_dot_product_attention(q, k, v; mask)
	out, _ = layer.output(reshape_to(merge_heads(y), D, :), ps.output, st)
	return reshape_to(out, size(x)...), st
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Multi-Head Attention

**What we're testing**: the parameters, the sizes, and the output against multi-head attention written out head by
head with the layer's own weights, biases not zero, with and without a mask
**Why it matters**: the heads must hold the right rows and be merged in the right order before $W_O$
**Expected**: $4(D^2 + D)$ parameters, the size of the input, and the values of the loops
=#

# %% test
"""Multi-head attention written out head by head, for the tests, with the weights of `ps`."""
function multihead_with_loops(x, ps, heads, keep = nothing)
	D, T = size(x)
	d = D ÷ heads
	project(p) = p.weight * x .+ p.bias
	q, k, v = project(ps.query), project(ps.key), project(ps.value)
	stacked = zeros(Float32, D, T)
	for h in 1:heads
		rows = ((h - 1) * d + 1):(h * d)
		output, _ = attention_with_loops(reshape(q[rows, :], d, T, 1), reshape(k[rows, :], d, T, 1),
			reshape(v[rows, :], d, T, 1), keep)
		stacked[rows, :] = output[:, :, 1]
	end
	return ps.output.weight * stacked .+ ps.output.bias
end

function test_unit_multihead_attention()
	println("🧪 Unit Test: Multi-Head Attention...")
	layer = MultiHeadAttention(64; heads = 8)
	ps, st = setup(Xoshiro(7), layer)
	@assert keys(ps) == (:query, :key, :value, :output) && size(ps.query.weight) == (64, 64)
	@assert parameter_count(layer) == 4 * (64 * 64 + 64) == 16_640
	x = randn(Xoshiro(8), Float32, 64, 6, 2)
	y, _ = layer(x, ps, st)
	@assert size(y) == (64, 6, 2) "The size of the input"
	println("  ✓ Parameters and sizes")
	for (name, p) in pairs(ps)
		p.bias .= randn(Xoshiro(length(string(name))), Float32, 64)
	end
	y, _ = layer(x, ps, st)
	@assert all(isapprox(y[:, :, b], multihead_with_loops(x[:, :, b], ps, 8); atol = 1e-4) for b in 1:2) "Head by head"
	y, _ = layer(x, ps, st; mask = causal_mask(6))
	@assert all(isapprox(y[:, :, b], multihead_with_loops(x[:, :, b], ps, 8, causal_mask(6)); atol = 1e-4) for b in 1:2)
	println("  ✓ The values of the loops, with and without the causal mask")
	@assert first(layer(x[:, :, 1], ps, st)) ≈ first(layer(x, ps, st))[:, :, 1] "One sequence, (D, T)"
	@assert size(first(MultiHeadAttention(32; heads = 4)(randn(Float32, 32, 5, 1),
		setup(Xoshiro(9), MultiHeadAttention(32; heads = 4))...))) == (32, 5, 1)
	@assert try MultiHeadAttention(64; heads = 7); false catch e; e isa ArgumentError end "64 ÷ 7"
	@assert try layer(randn(Float32, 32, 6, 2), ps, st); false catch e; e isa DimensionMismatch end
	println("✅ Multi-head attention works correctly!")
end

test_unit_multihead_attention()

# %% [markdown]
#=
## 🔧 Integration: Attention Patterns

Trained transformers learn patterns that can be read: a head that looks at the word before, a head that finds the
subject of a verb across a clause, a head that links "he" to "John" across a sentence. An untrained layer has none of
these, but its weights show the masks at work. The cell below takes a small layer and prints the weights of its first
head for one sequence of 5 tokens: without a mask, every column spread over all keys; with the causal mask, the upper
triangle of 📐.
=#

# %%
function show_weights(weights)
	println("      ", join((lpad("q$i", 6) for i in 1:size(weights, 2))))
	for j in 1:size(weights, 1)
		println(lpad("k$j", 6), join((lpad(round(w; digits = 3), 6) for w in weights[j, :])))
	end
end

function attention_patterns()
	layer = MultiHeadAttention(16; heads = 4)
	ps, _ = setup(Xoshiro(10), layer)
	x = randn(Xoshiro(11), Float32, 16, 5)
	project(p) = split_heads(ps[p].weight * x .+ ps[p].bias, 4)
	q, k, v = project(:query), project(:key), project(:value)
	_, weights = scaled_dot_product_attention(q[:, :, 1, 1], k[:, :, 1, 1], v[:, :, 1, 1])
	println("Head 1, no mask (each column a query's weights, summing to 1):")
	show_weights(weights)
	_, weights = scaled_dot_product_attention(q[:, :, 1, 1], k[:, :, 1, 1], v[:, :, 1, 1]; mask = causal_mask(5))
	println("Head 1, causal mask (zeros below the diagonal: no query sees a later key):")
	show_weights(weights)
end

attention_patterns()

# %% [markdown]
#=
## 📊 Systems Analysis: The Quadratic Wall

### The Attention Matrix of One Layer

Memory below is decimal: $1\text{ kB} = 10^3$ bytes, $1\text{ MB} = 10^6$.

| Length $T$ | Matrix | Numbers | `Float32`, one head | Against $T = 128$ |
|:---|:---|---:|---:|---:|
| 128 | $128 \times 128$ | 16,384 | 65.5 kB | 1 |
| 512 | $512 \times 512$ | 262,144 | 1.05 MB | 16 |
| 2,048 (GPT-3) | $2048 \times 2048$ | 4.2 million | 16.78 MB | 256 |

For GPT-3, $L = 96$ layers of $H = 96$ heads:
$$96 \times 96 \times 16.78\text{ MB} \approx 154.62\text{ GB}$$
for the weights of the attention of one sequence, if they are all kept, as training keeps them.

### Operations by Length

The table below counts the operations of one head of $d = 64$, from 📐's formula, $4T^2 d + 3T^2$.
=#

# %%
function analyze_attention_complexity()
	println("📊 Operations of One Head (d = 64)")
	println(rpad("T", 7), lpad("T²", 10), lpad("Weights (kB)", 14), lpad("Operations", 14))
	d = 64
	for T in (16, 32, 64, 128, 256)
		println(rpad(T, 7), lpad(T^2, 10), lpad(round(4T^2 / 1000; digits = 2), 14), lpad(4T^2 * d + 3T^2, 14))
	end
	println("At T = 1,024 the weights of one head take ", round(4 * 1024^2 / 1e6; digits = 2), " MB")
end

analyze_attention_complexity()

# %%
"""Milliseconds of the fastest of `runs` calls of `f`, after one to compile it."""
function milliseconds(f; runs = 5)
	f()
	return minimum(1000 * @elapsed(f()) for _ in 1:runs)
end

# %% [markdown]
#=
### What the Scale Prevents

For queries and keys of random entries, the table below gives the standard deviation of the scores, unscaled and
scaled, and the largest weight of each query's softmax over 64 keys, averaged over the queries: near $1/64 = 0.016$,
the weights are spread; near 1, all on one key, where the softmax's gradient vanishes.
=#

# %%
function analyze_scaling()
	println("📊 What the Scale Prevents (64 queries and keys)")
	println(rpad("d", 6), lpad("σ unscaled", 12), lpad("σ scaled", 10), lpad("Largest weight, unscaled", 26),
		lpad("scaled", 9))
	standard_deviation(a) = sqrt(sum(abs2, a .- sum(a) / length(a)) / length(a))
	largest(scores) = sum(maximum(softmax(scores; dims = 1); dims = 1)) / size(scores, 2)
	for d in (4, 16, 64, 256, 1024)
		Q, K = randn(Xoshiro(d), Float32, d, 64), randn(Xoshiro(d + 1), Float32, d, 64)
		raw = attention_scores(Q, K)
		scaled = scale_scores(raw, d)
		println(rpad(d, 6), lpad(round(standard_deviation(raw); digits = 2), 12),
			lpad(round(standard_deviation(scaled); digits = 2), 10), lpad(round(largest(raw); digits = 3), 26),
			lpad(round(largest(scaled); digits = 3), 9))
	end
end

analyze_scaling()

# %% [markdown]
#=
**What the measurement shows**: the scores' standard deviation grew as $\sqrt{d}$, from 1.96 at $d = 4$ to 31.77 at
$d = 1{,}024$, while the scaled scores' stayed between 0.98 and 1.03. Unscaled, the largest weight of a query rose
from 0.266 to 0.963: at $d = 1{,}024$ nearly every query put all its weight on one key, chosen by chance, not by
meaning. Scaled, it stayed between 0.102 and 0.111 at every $d$.
=#

# %% [markdown]
#=
### Where the Time Goes

A layer of $D = 64$ and 8 heads has two kinds of work: the four projections, $8 T D^2$ operations, linear in $T$, and
the attention, $4 T^2 D$, quadratic. They are equal at $T = 2D = 128$. The table times the layer's forward pass for
lengths from 32 to 512, and the attention alone, `scaled_dot_product_attention` on the heads.
=#

# %%
function analyze_attention_timing()
	println("📊 Where the Time Goes (D = 64, 8 heads, one sequence)")
	println(rpad("T", 6), lpad("Layer (ms)", 12), lpad("× previous", 12), lpad("Attention (ms)", 16),
		lpad("Share", 8))
	layer = MultiHeadAttention(64; heads = 8)
	ps, st = setup(Xoshiro(12), layer)
	previous = nothing
	for T in (32, 64, 128, 256, 512)
		x = randn(Xoshiro(13), Float32, 64, T, 1)
		total = milliseconds(() -> layer(x, ps, st); runs = 3)
		heads = split_heads(x, 8)
		core = milliseconds(() -> scaled_dot_product_attention(heads, heads, heads); runs = 3)
		growth = previous === nothing ? "" : string(round(total / previous; digits = 2), "×")
		println(rpad(T, 6), lpad(round(total; digits = 2), 12), lpad(growth, 12), lpad(round(core; digits = 2), 16),
			lpad(string(round(Int, 100core / total), "%"), 8))
		previous = total
	end
end

analyze_attention_timing()

# %% [markdown]
#=
**What the measurement shows**: from 32 to 512 tokens the layer's time grew from 1.03 to 107.59 ms; the doublings of
$T$ multiplied it by 2.32, 3.23, 3.62 and 3.86, nearing the 4 of $T^2$ as attention took over. Its share rose from 42%
at 32 tokens to 95% at 512 (66% at 256, in a run slowed by the machine's load). At 32 tokens it took more than the
20% its operations predict: the permutations, the masks and the softmax's arrays cost time that a count of
multiplications leaves out.
=#

# %% [markdown]
#=
### The Memory That Attention Allocates

The $T \times T$ weights are not the only matrices of their size. Your attention makes the scores, the scaled scores,
the masked ones, and the softmax makes its exponentials and its quotient: each a new array of $T \times T$ for each
head. Training keeps what the walk back needs and makes a gradient of each. The table measures, by `@allocated`, the
memory that a forward pass of the layer allocates, and a forward and backward pass, against the size of the weights of
its 8 heads.
=#

# %%
function analyze_attention_memory()
	println("📊 The Memory That Attention Allocates (D = 64, 8 heads, one sequence)")
	println(rpad("T", 6), lpad("Weights (MB)", 14), lpad("Forward (MB)", 14), lpad("÷ weights", 11),
		lpad("Training (MB)", 15), lpad("÷ weights", 11))
	layer = MultiHeadAttention(64; heads = 8)
	ps, st = setup(Xoshiro(14), layer)
	for T in (64, 128, 256, 512)
		x = randn(Xoshiro(15), Float32, 64, T, 1)
		forward = () -> layer(x, ps, st)
		training = () -> value_and_gradient(p -> sum_along(first(layer(x, p, st))), ps)
		forward(); training()
		weights = 8 * T^2 * 4 / 1e6
		inference = (@allocated forward()) / 1e6
		trained = (@allocated training()) / 1e6
		println(rpad(T, 6), lpad(round(weights; digits = 2), 14), lpad(round(inference; digits = 1), 14),
			lpad(round(inference / weights; digits = 1), 11), lpad(round(trained; digits = 1), 15),
			lpad(round(trained / weights; digits = 1), 11))
	end
end

analyze_attention_memory()

# %% [markdown]
#=
**What the measurement shows**: a forward pass allocated 5.2 to 6.9 times the memory of the weights of its 8 heads,
43.9 MB for 8.39 MB at 512 tokens, as each step made an array of $T \times T$ for each head; a forward and backward pass
allocated 12.6 to 18.0 times, 105.5 MB. Both grew about fourfold for each doubling of $T$, as the weights did; the
ratios fall with $T$ because the projections, linear in $T$, add less and less.

### The Wall at Scale

$$\text{memory of the weights, all layers} = B \cdot L \cdot H \cdot T^2 \cdot 4\text{ bytes}$$

| Model | Layers $L$ | Heads $H$ | Length $T$ | One head | One layer | All layers |
|:---|:---:|:---:|:---:|---:|---:|---:|
| A small model | 6 | 8 | 512 | 1.05 MB | 8.39 MB | 50.33 MB |
| BERT-Base | 12 | 12 | 512 | 1.05 MB | 12.58 MB | 150.99 MB |
| GPT-3 (175B) | 96 | 96 | 2,048 | 16.78 MB | 1.61 GB | 154.62 GB |
| A long context | 32 | 32 | 32,768 | 4.29 GB | 137.44 GB | 4.40 TB |

Three limits follow. **Capacity**: past a few thousand tokens the weights outgrow the parameters. **Arithmetic
intensity**: the softmax reads and writes $T^2$ numbers for a few operations each, so it waits on memory. **Traffic**:
the matrix goes to the accelerator's main memory and back between steps; FlashAttention (the textbook's 8.6.4)
computes attention in tiles kept in fast memory, with a softmax that runs as the keys arrive, and never writes the
matrix. Module 17 builds the tiling and fusion it rests on; Module 18 keeps the keys and values of earlier tokens, so
that generating a token does not compute them again.
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again; then text from Module 10's tokeniser, padded and embedded by Module 11, through a
`MultiHeadAttention` with the causal and padding masks together: no token is changed by a later one, no token sees
padding, and the gradient reaches the embeddings.
=#

# %% test
function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_attention_scores()
	test_unit_scale_scores()
	test_unit_masks()
	test_unit_scaled_dot_product_attention()
	test_unit_split_merge_heads()
	test_unit_multihead_attention()
	println("Running integration scenarios...")
	corpus = ["the cat sat on the mat", "the dog chased the ball", "a big cat sat here"]
	tokeniser = train!(BPETokeniser(; vocabulary_size = 60), corpus)
	pad_id = vocabulary_size(tokeniser) + 1
	ids, present = pad_sequences([encode(tokeniser, text) for text in corpus], pad_id)
	T, B = size(ids)
	embedding = EmbeddingLayer(pad_id => 32; max_length = 64)
	attention = MultiHeadAttention(32; heads = 4)
	(pe, se), (pa, sa) = setup(Xoshiro(20), embedding), setup(Xoshiro(21), attention)
	attend(ids, mask) = first(attention(first(embedding(ids, pe, se)), pa, sa; mask))
	causal = causal_mask(T)
	y = attend(ids, causal)
	@assert size(y) == (32, T, B) "(D, T, B)"
	println("  ✓ Text, tokenised, padded and embedded, attended as (D, T, B)")
	changed = copy(ids)
	changed[T, :] .= 1
	@assert attend(changed, causal)[:, 1:(T - 1), :] ≈ y[:, 1:(T - 1), :] "A later token changes no earlier output"
	println("  ✓ The causal mask: the last token changed, the others' outputs the same")
	padding = padding_mask(present)
	b = findfirst(!all, eachcol(present))
	n = count(present[:, b])
	other = copy(ids)
	other[(n + 1):T, b] .= 2
	@assert attend(other, padding)[:, 1:n, b] ≈ attend(ids, padding)[:, 1:n, b] "Real tokens do not see the padding"
	@assert !(attend(other, nothing)[:, 1:n, b] ≈ attend(ids, nothing)[:, 1:n, b]) "Without the mask, they do"
	println("  ✓ The padding mask: the padding changed, the real tokens' outputs the same")
	mask = causal .& padding
	_, (gradient,) = value_and_gradient(p -> sum_along(first(attention(first(embedding(ids, p, se)), pa, sa; mask))), pe)
	@assert any(!iszero, gradient.token.weight) && iszero(gradient.positions.positions[:, (T + 1):end])
	println("  ✓ The gradient reaches the embeddings")
	println("🎉 ALL TESTS PASSED! Module 12 is complete.")
end

test_module()

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

Questions 1 and 2 are yours to work out from the tables of this module; questions 3 to 5 come with what to consider.

### Question 1: Quadratic Memory and Context

**Question**: in `Float32`, how many MB does one head's $T \times T$ matrix take at $T = 1{,}024$, and at $2{,}048$?
By what factor does doubling $T$ multiply it, and why is that factor the same at every $T$? For GPT-3, $L = 96$ and
$H = 96$ at $T = 2{,}048$, how much for one sequence, against the 80 GB of an accelerator?

### Question 2: Attention Against the Feed-Forward Network

**Question**: for a model dimension $D$ and a feed-forward network of $4D$ inside (Module 13), write the parameters,
the operations and the memory of its activations as functions of $T$ and $D$; then those of attention, its operations
split into the projections ($T D^2$) and the scores ($T^2 D$). Which grows faster with $T$? At what $T$ do the
activations of attention equal those of the feed-forward network, for heads of $d = 64$? Compare with the lengths that
models serve.

### Question 3: Eight Heads or One

**Question**: $H = 8$ heads of $d = 64$ against one head of $d = 512$, for $D = 512$: compare parameters, operations,
memory and what each can represent.

**Consider**:
- Parameters: four $512 \times 512$ projections either way, 1,048,576 weights
- Operations: $8 \times T^2 \times 64 = T^2 \times 512$ multiply-adds for the scores, the same as one head
- Memory: 8 matrices of $T \times T$ against one, 8 times as much
- Hardware: one large product keeps an accelerator busier than 8 small ones, unless they run as one batched product,
  as your trailing batch dimensions do
- What 8 heads gain: 8 weightings of the same tokens, one for each relation

### Question 4: What the Causal Mask Saves

**Question**: the causal mask hides half the matrix. How many operations and bytes does your attention save by it?

**Consider**:
- None: it computes all $T^2$ scores, writes $-\infty$ in $\frac{T^2 - T}{2}$ of them, and keeps the whole matrix
- Production kernels, such as FlashAttention-2 in causal mode, cut the matrix in tiles of $128 \times 128$ and never
  compute the tiles wholly in the future: nearly half the work saved; only the tiles on the diagonal are masked

### Question 5: The Softmax Barrier

**Question**: why must the $T \times T$ matrix be written at all?

**Consider**:
- The softmax of a column divides by the sum of its exponentials: it needs every key before it gives any weight
- 📊 measured the arrays your forward pass allocates for each matrix of weights
- FlashAttention's online softmax keeps a running maximum and a running sum, corrects the partial output as each tile
  of keys arrives, and never stores the matrix
- Training keeps the weights, as the softmax's rule needs them ($\partial S = A \odot (\partial A - \sum A \odot
  \partial A)$), and makes a gradient of the same size; recomputing them in the walk back, activation checkpointing,
  trades about a third more computation for that memory

After these, consider: what surprised you most? Which trade-offs did you meet, memory or time, one head or many?
=#

# %% [markdown]
#=
## ⭐ Aha Moment: Attention Finds Relationships

**What you built:** attention, which lets each token look at every other and decide what matters to it.

**Why it matters:** before attention, a model took the tokens one at a time; with it, the word "it" can find "the
cat" wherever it is. Nothing is trained yet, so the demonstration plants the match: key 3 is made a copy of query 1,
among random keys, for vectors of 8, 64 and 512 dimensions.
=#

# %%
function demo_attention()
	println("🎯 AHA MOMENT: Attention Finds Relationships")
	println("4 tokens; key 3 a copy of query 1; query 1's weights over the keys:")
	for d in (8, 64, 512)
		rng = Xoshiro(1234)
		Q, K, V = randn(rng, Float32, d, 4), randn(rng, Float32, d, 4), randn(rng, Float32, d, 4)
		K[:, 3] = Q[:, 1]
		_, weights = scaled_dot_product_attention(Q, K, V)
		column = weights[:, 1]
		println("  d = ", rpad(d, 4), round.(column; digits = 3), ": key ", argmax(column), ", ",
			round(100maximum(column); digits = 1), "% of the weight")
	end
	println("✨ Attention sent query 1 to the key that matches it, and the more surely the longer the vectors!")
end

demo_attention()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Attention

Congratulations! You have built the operation that transformers are built on.

### Key Accomplishments
- `attention_scores`, `scale_scores` and `apply_mask`, put together in `scaled_dot_product_attention`, for any number
  of batch dimensions, in NNlib's layout: keys down the rows, each query's weights a column
- `causal_mask` and `padding_mask`, which combine by `.&`
- `split_heads` and `merge_heads`, and `MultiHeadAttention`, four projections around the heads
- All tests pass (`test_module()`), up to a later token that changes no earlier output and padding that no token sees

### Systems Insights Discovered
- **Quadratic growth**: each doubling of the length multiplied the layer's time by 2.3 to 3.9, nearing 4 as
attention's share rose from 42% at 32 tokens to 95% at 512
- **Memory**: a forward pass allocated 5 to 7 times the memory of the weights, a training step 13 to
18 times, growing as $T^2$
- **The scale keeps the softmax alive**: unscaled, the scores' standard deviation reached 31.8 at $d = 1{,}024$ and a
  query put 96% of its weight on one key; scaled, it stayed near 1
- **Heads cost memory, not operations**: $H$ heads of $D/H$ do the work of one head of $D$, with $H$ matrices of
  $T \times T$
- **A mask hides; it does not save**: the causal mask computes every score and then discards half

### Ready for Next Steps
Tokens can now look at each other.

**Next**: Module 13 puts attention and a feed-forward network together, with layer normalisation and residual
connections, into the transformer block, and stacks blocks into a language model.
=#
