# Module 18 of Spinther: Memoisation.
# The source of notebooks/18_memoisation.ipynb, src/memoisation.jl and test/modules/18_memoisation.jl, written from it
# by scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 18: Memoisation

Welcome to Module 18! Module 13's `generate` runs the whole text through the model for every token it adds, and Module
13 measured the cost: the 96th token took twenty times the first. You are about to remove that work rather than speed
it up: the keys and values of the tokens already seen do not change, so they are kept, in a key-value cache, and each
new token is computed alone.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 18: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: `MultiHeadAttention` (Module 12), `GPT` and `generate` (Module 13), and the instruments of Module 14.
**You'll Build**: `KVCache`, its memory by `cache_bytes` and `kv_cache_bytes`, `causal_offset_mask`,
`cached_attention!`, `cached_forward!` and `generate_cached`.
**You'll Enable**: Generation whose cost for each token grows with the text slowly, not as the whole model on the
whole text; Module 19 benchmarks it, Module 20 serves with it.

**Connection Map**:
```
Transformers (13): generate, the whole text each step → Memoisation (18): one token each step → Benchmarking (19)
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Explain which part of a transformer's work on a token never changes once computed, and why
2. Build a cache of keys and values, with its size in bytes for any model, and append to it in place
3. Run attention for new tokens against all the cached ones, with the causal mask shifted by their position
4. Generate with the cache, and check that it gives exactly the tokens generation without it gives
5. Measure the time saved, the memory paid, and why the saving falls short of the operations removed
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/18_memoisation.ipynb`.
**Building Side:** The same code is in the package, in `src/memoisation.jl`.

```julia
using Spinther   # KVCache, cached_forward!, generate_cached, and Modules 01 to 17
```

**Why this matters:**
- **Learning:** memoisation, keeping a result so as not to compute it again, is the oldest of optimisations; in a
  transformer it turns generation's cost from the square of the length to the length
- **Building:** `generate_cached` takes the arguments of Module 13's `generate` and returns the same tokens; the
  model, its layers and its parameters are unchanged
- **Comparison:** TinyTorch wraps the model's attention in place, and restores it afterwards; here the cached pass is
  a function of its own, beside the model's, which Julia's dispatch makes natural. Every serving system, Hugging Face's
  `past_key_values`, vLLM, llama.cpp, keeps such a cache
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: Modules 11 (Embeddings), 12 (Attention), 13 (Transformers) and 14 (Profiling).

**External Dependencies**: Julia's standard library `Random`.

**Spinther Dependencies**: `MultiHeadAttention`, `split_heads`, `merge_heads`, `scaled_dot_product_attention` and
`causal_mask` of Module 12; `GPT`, `generate`, `sample_next_token`, `next_token_loss` and the layers of Module 13;
`add` and `reshape_to` of Module 01; `setup`, `value_and_gradient`, `Adam` and `update!` to train a small model; and
`measure_latency` and `count_flops` of Module 14. All from the package.

**Dependency Flow**:
```
GPT (13) ──→ KVCache: for each block, keys and values (head dimension, positions, heads, batch)
new tokens → embedding at their positions → for each block: cached_attention! (appends, attends to all) → logits
generate_cached: prefill the prompt once, then one token a step
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **6.7 Transformers: Parallel Sequence Processing** (p. 320): a decoding step appends one key and one value to the
  cache, at an arithmetic intensity near 1 FLOP/byte.
- **13.10 LLM Serving** (p. 811): the two phases of generation, the prompt's prefill and the token-by-token decode.
- **13.10.2 The decode floor** (p. 812): why a decoding step's time is the time to read the weights.
- **13.10.5 Memory and KV cache** (p. 815): the cache's size, its fragmentation, and PagedAttention.
=#

# %% [markdown]
#=
Your code uses earlier modules' functions; it imports them from the package, so that this module works whether or not
you finished those.
=#

# %%
using Spinther: Layer, setup, add, reshape_to, MultiHeadAttention, split_heads, merge_heads
using Spinther: scaled_dot_product_attention, causal_mask, GPT, generate, sample_next_token, next_token_loss
using Spinther: value_and_gradient, Adam, update!, CharTokeniser, build_vocabulary!, encode, decode, vocabulary_size
using Spinther: measure_latency, count_flops, parameter_count
using Random
using Random: AbstractRNG, default_rng

# %% export
export KVCache, reset!, cache_bytes, kv_cache_bytes, causal_offset_mask
export cached_attention!, cached_forward!, generate_cached

# %% [markdown]
#=
## 💡 Introduction: Work Done Again

To add token $t$, Module 13's `generate` runs the model on tokens $1$ to $t$. In every block, every earlier token's
query, key and value are projected again, its attention computed again, its MLP run again: all to obtain the logits
of the last position, which alone are used. For the earlier positions, nothing has changed since the step before.

| Step | Tokens run through the model | Of which new |
|:---|:---|:---|
| 1 | 1 | 1 |
| 2 | 2 | 1 |
| $t$ | $t$ | 1 |
| total over $S$ steps | $S(S + 1)/2$ | $S$ |

For 100 tokens, 5,050 token passes do the work of 100: 98% of it repeated.
=#

# %% [markdown]
#=
## 📐 Foundations

### What Can Be Kept

In a causal transformer, the vector of token $i$ in a block depends only on tokens $1$ to $i$. Adding token $t + 1$
changes nothing for tokens $1$ to $t$, in any block. Of what token $i$ computed, the later tokens need only two things:
its key $k_i = W_K x_i$ and its value $v_i = W_V x_i$, in each block, which their attention reads. So for each block
the cache keeps
$$K_{1:t} = [k_1, \ldots, k_t] \qquad V_{1:t} = [v_1, \ldots, v_t]$$
and a step projects only the new token, appends its key and value, and attends from its query to all of them:
$$a_{t+1} = \mathrm{softmax}\!\left(\frac{K_{1:t+1}^\top q_{t+1}}{\sqrt{d}}\right), \qquad o_{t+1} = V_{1:t+1}\, a_{t+1}$$

### The Shifted Mask

The prompt is run through the model once, all its tokens together (the **prefill**); later calls bring one token, or a
few. New tokens at positions $s + 1$ to $s + n$, after $s$ cached ones, see keys $1$ to $s + n$, and new token $i$
sees key $j$ if $j \le s + i$: Module 12's causal mask, shifted by $s$ and with $s$ more rows.

### Cost

| | Without the cache, step $t$ | With the cache, step $t$ |
|:---|:---|:---|
| Projections and MLP | $t$ tokens: $24 D^2 t$ per block | one token: $24 D^2$ per block |
| Attention scores and mixture | $4 t^2 D$ per block | $4 t D$ per block |
| The output head | $2 D V t$ | $2 D V$ |

### Memory

Each block keeps a key and a value for each position, head and sequence:
$$M = 2 \times L \times B \times H \times S_\text{max} \times d \times (\text{bytes a number})$$
for $L$ blocks, a batch of $B$, $H$ heads of dimension $d$, and $S_\text{max}$ positions. For GPT-2 small, 12 blocks of
12 heads of 64, 1,024 positions, in Float32: 75.5 MB a sequence. The cache trades this memory for the work.
=#

# %% [markdown]
#=
## 🏗️ Implementation: The Cache

`KVCache` holds, for each block, two arrays `(d, S_max, H, B)` of zeros, filled as tokens arrive, and the number of
positions filled. The layout follows `split_heads`'s `(d, T, H, B)`, so that a block's new keys are written into it
by one assignment. `KVCache(model)` sizes it for a `GPT`.
=#

# %% export
"""
    KVCache(layers, heads, head_dimension, max_length; batch = 1)
    KVCache(model::GPT; batch = 1, max_length = the model's)

For each of `layers` blocks, keys and values `(head_dimension, max_length, heads, batch)`, and `length`, the positions
filled so far.
"""
mutable struct KVCache
	keys::Vector{Array{Float32, 4}}
	values::Vector{Array{Float32, 4}}
	length::Int
end

function KVCache(layers::Integer, heads::Integer, head_dimension::Integer, max_length::Integer; batch::Integer = 1)
	all(>=(1), (layers, heads, head_dimension, max_length, batch)) || throw(ArgumentError(
		"a cache needs at least one layer, head, dimension, position and sequence"))
	buffer() = zeros(Float32, head_dimension, max_length, heads, batch)
	return KVCache([buffer() for _ in 1:layers], [buffer() for _ in 1:layers], 0)
end

function KVCache(model::GPT; batch::Integer = 1, max_length::Integer = model.embedding.positions.max_length)
	attention = first(model.blocks).attention
	return KVCache(length(model.blocks), attention.heads, attention.dimension ÷ attention.heads, max_length; batch)
end

Base.show(io::IO, cache::KVCache) = print(io, "KVCache(", length(cache.keys), " layers, ", cache.length, " of ",
	size(first(cache.keys), 2), " positions, batch ", size(first(cache.keys), 4), ")")

"""
    reset!(cache)

Empties the cache for a new text: its length back to 0. The arrays are kept, to be written over.
"""
reset!(cache::KVCache) = (cache.length = 0; cache)

"""
    cache_bytes(cache)

The bytes of the cache's arrays, filled or not.
"""
cache_bytes(cache::KVCache) = sum(sizeof, cache.keys) + sum(sizeof, cache.values)

"""
    kv_cache_bytes(layers, heads, head_dimension, max_length; batch = 1, bytes_per_number = 4)

`2 × layers × batch × heads × max_length × head_dimension × bytes_per_number`: the bytes of a cache of keys and values.
"""
function kv_cache_bytes(layers::Integer, heads::Integer, head_dimension::Integer, max_length::Integer;
		batch::Integer = 1, bytes_per_number::Real = 4)
	# TODO: 📐's formula.
	# BEGIN SOLUTION
	return 2 * layers * batch * heads * max_length * head_dimension * bytes_per_number
	# END SOLUTION
end

"""
    causal_offset_mask(start, new)

The mask of `new` tokens at positions `start + 1` to `start + new` over keys `1` to `start + new`: `true` at `[j, i]` if
key `j` may be seen by new token `i`, that is `j ≤ start + i`.
"""
function causal_offset_mask(start::Integer, new::Integer)
	(start >= 0 && new >= 1) || throw(ArgumentError("at least one new token, after 0 or more: got $(start) and $(new)"))
	# TODO: One comprehension, keys down the rows.
	#
	# EXAMPLE:
	# >>> causal_offset_mask(2, 2)
	# 4×2 BitMatrix: [1 1; 1 1; 1 1; 0 1]
	# BEGIN SOLUTION
	return BitMatrix([j <= start + i for j in 1:(start + new), i in 1:new])
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: The Cache

**What we're testing**: the arrays' sizes for a `GPT`, their bytes against the formula, `reset!`, and the shifted mask
against Module 12's causal mask
**Why it matters**: the mask decides which cached tokens a new one may see; one wrong row lets a token see the future
**Expected**: 8,192 bytes for 2 blocks of 4 heads of 8 over 16 positions; with no tokens before, the shifted mask is the
causal mask
=#

# %% test
using Random: Xoshiro

function test_unit_kv_cache()
	println("🧪 Unit Test: The Cache...")
	model = GPT(30 => 32; layers = 2, heads = 4, max_length = 16)
	cache = KVCache(model)
	@assert length(cache.keys) == length(cache.values) == 2 && size(cache.keys[1]) == (8, 16, 4, 1)
	@assert cache.length == 0 && cache_bytes(cache) == kv_cache_bytes(2, 4, 8, 16) == 2 * 2 * 4 * 16 * 8 * 4 == 8192
	@assert kv_cache_bytes(12, 12, 64, 1024) == 75_497_472 "GPT-2 small, Float32"
	@assert kv_cache_bytes(12, 12, 64, 1024; batch = 8, bytes_per_number = 2) == 4 * 75_497_472
	@assert size(KVCache(model; batch = 3, max_length = 10).keys[2]) == (8, 10, 4, 3)
	cache.length = 5
	@assert reset!(cache).length == 0
	println("  ✓ Sizes, bytes and reset!")
	@assert causal_offset_mask(0, 5) == causal_mask(5) "No tokens before: the causal mask"
	@assert causal_offset_mask(2, 2) == BitMatrix([1 1; 1 1; 1 1; 0 1])
	@assert causal_offset_mask(7, 1) == trues(8, 1) "One new token sees every key"
	@assert try causal_offset_mask(3, 0); false catch e; e isa ArgumentError end
	@assert try KVCache(0, 1, 1, 1); false catch e; e isa ArgumentError end
	println("  ✓ The shifted mask")
	println("✅ The cache works correctly!")
end

test_unit_kv_cache()

# %% [markdown]
#=
## 🏗️ Implementation: Attention with a Cache

`cached_attention!(cache, l, layer, ps, x)` runs Module 12's `MultiHeadAttention` for the new tokens `x`, `(D, n, B)`,
of block `l`: it projects them, writes their keys and values after the `cache.length` cached ones, and attends from
their queries to all `cache.length + n` keys with the shifted mask. It does not advance `cache.length`: the other
blocks still need the same positions, and `cached_forward!` advances it once they are done.
=#

# %% export
"""
    cached_attention!(cache, l, layer::MultiHeadAttention, ps, x)

The attention of block `l` for new tokens `x` (D, n, B), their keys and values appended to the cache after its
`length` positions, attending to all the cached ones; returns `(D, n, B)`.
"""
function cached_attention!(cache::KVCache, l::Integer, layer::MultiHeadAttention, ps, x::AbstractArray)
	D, n, B, H = layer.dimension, size(x, 2), size(x, 3), layer.heads
	(size(x, 1) == D && ndims(x) == 3) || throw(DimensionMismatch("new vectors of ($(D), n, B), got $(size(x))"))
	start = cache.length
	start + n <= size(cache.keys[l], 2) || throw(ArgumentError(
		"the cache holds $(size(cache.keys[l], 2)) positions: $(start) are filled, and $(n) more do not fit\n" *
		"  🔧 Make a KVCache with a larger max_length, or reset! it"))
	B == size(cache.keys[l], 4) || throw(DimensionMismatch("a batch of $(B) for a cache of $(size(cache.keys[l], 4))"))
	# TODO: Project, append, attend to everything cached, and project back.
	#
	# APPROACH:
	# 1. `flat = reshape_to(x, D, :)`; for each of `(layer.query, ps.query)`, `(layer.key, ps.key)`,
	#    `(layer.value, ps.value)`: `split_heads(reshape_to(first(projection(flat, p, NamedTuple())), D, n, B), H)`
	# 2. `positions = (start + 1):(start + n)`; `cache.keys[l][:, positions, :, :] = k`, the same for the values
	# 3. `K = cache.keys[l][:, 1:(start + n), :, :]`, the same for `V`
	# 4. `y, _ = scaled_dot_product_attention(q, K, V; mask = causal_offset_mask(start, n))`
	# 5. `out, _ = layer.output(reshape_to(merge_heads(y), D, :), ps.output, NamedTuple())`; return
	#    `reshape_to(out, D, n, B)`
	# BEGIN SOLUTION
	flat = reshape_to(x, D, :)
	project((projection, p)) = split_heads(reshape_to(first(projection(flat, p, NamedTuple())), D, n, B), H)
	q, k, v = project((layer.query, ps.query)), project((layer.key, ps.key)), project((layer.value, ps.value))
	positions = (start + 1):(start + n)
	cache.keys[l][:, positions, :, :] = k
	cache.values[l][:, positions, :, :] = v
	K, V = cache.keys[l][:, 1:(start + n), :, :], cache.values[l][:, 1:(start + n), :, :]
	y, _ = scaled_dot_product_attention(q, K, V; mask = causal_offset_mask(start, n))
	out, _ = layer.output(reshape_to(merge_heads(y), D, :), ps.output, NamedTuple())
	return reshape_to(out, D, n, B)
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Attention with a Cache

**What we're testing**: a sequence of six tokens through Module 12's attention with the causal mask, against the same
sequence through `cached_attention!`, four at once then one by one, for a batch of two
**Why it matters**: the cache must change the work, never the result
**Expected**: the same outputs at every position
=#

# %% test
function test_unit_cached_attention()
	println("🧪 Unit Test: Attention with a Cache...")
	layer = MultiHeadAttention(16; heads = 4)
	ps, st = setup(Xoshiro(1), layer)
	x = randn(Xoshiro(2), Float32, 16, 6, 2)
	full, _ = layer(x, ps, st; mask = causal_mask(6))
	cache = KVCache(1, 4, 4, 8; batch = 2)
	first_four = cached_attention!(cache, 1, layer, ps, x[:, 1:4, :])
	@assert cache.length == 0 "cached_attention! leaves the length to cached_forward!"
	cache.length = 4
	@assert first_four ≈ full[:, 1:4, :]
	for t in 5:6
		y = cached_attention!(cache, 1, layer, ps, x[:, t:t, :])
		cache.length += 1
		@assert y ≈ full[:, t:t, :] "Token $(t), alone, against the cache"
	end
	@assert cache.keys[1][:, 7:8, :, :] == zeros(Float32, 4, 2, 4, 2) "Nothing written past the tokens"
	println("  ✓ Four together, then one by one: the outputs of the full pass")
	@assert try cached_attention!(cache, 1, layer, ps, x[:, 1:3, :]); false catch e; e isa ArgumentError end
	@assert try cached_attention!(cache, 1, layer, ps, x[:, 1:1, 1:1]); false catch e; e isa DimensionMismatch end
	println("  ✓ A full cache and a wrong batch refused")
	println("✅ Attention with a cache works correctly!")
end

test_unit_cached_attention()

# %% [markdown]
#=
## 🏗️ Implementation: A Model with a Cache, and Generation

`cached_forward!(model, ps, st, ids, cache)` is Module 13's `GPT` forward pass for new tokens `ids`, `(n,)` or
`(n, B)`, after the cached ones: their embedding at their positions (Module 11's `start`), each block with
`cached_attention!` in place of the attention, and the logits of the new tokens. It advances `cache.length` by `n`.

`generate_cached` is Module 13's `generate`, with the same arguments and the same sampling: the prompt in one call
(the prefill), then one call of one token for each token added.
=#

# %% export
"""
    cached_forward!(model::GPT, ps, st, ids, cache) -> logits

The logits `(V, size(ids)...)` of new tokens `ids`, `(n,)` or `(n, B)`, after the `cache.length` cached ones; their keys
and values are added to the cache, and its length advanced by `n`.
"""
function cached_forward!(model::GPT, ps, st, ids::AbstractArray{<:Integer}, cache::KVCache)
	ndims(ids) in (1, 2) || throw(ArgumentError("token numbers of (n,) or (n, B), got an array of size $(size(ids))"))
	D, V = model.norm.dimension, model.embedding.token.vocabulary
	n, B, start = size(ids, 1), size(ids, 2), cache.length
	# TODO: Embed at the right positions; each block with the cached attention; advance; the logits.
	#
	# APPROACH:
	# 1. `x, _ = model.embedding(ids, ps.embedding, st.embedding; start = start + 1)`; `x = reshape_to(x, D, n, B)`
	# 2. For each `(l, (block, p))` in `enumerate(zip(model.blocks, ps.blocks))`, Module 13's block with
	#    `cached_attention!`:
	#    `h, _ = block.norm1(x, p.norm1, st)`; `x = add(x, cached_attention!(cache, l, block.attention, p.attention, h))`;
	#    `h, _ = block.norm2(x, p.norm2, st)`; `m, _ = block.mlp(h, p.mlp, st)`; `x = add(x, m)`
	# 3. `cache.length = start + n`
	# 4. `model.norm`, then `model.head` on `reshape_to(x, D, :)`; return `reshape_to(logits, V, size(ids)...)`
	# BEGIN SOLUTION
	x, _ = model.embedding(ids, ps.embedding, st.embedding; start = start + 1)
	x = reshape_to(x, D, n, B)
	for (l, (block, p)) in enumerate(zip(model.blocks, ps.blocks))
		h, _ = block.norm1(x, p.norm1, st)
		x = add(x, cached_attention!(cache, l, block.attention, p.attention, h))
		h, _ = block.norm2(x, p.norm2, st)
		m, _ = block.mlp(h, p.mlp, st)
		x = add(x, m)
	end
	cache.length = start + n
	x, _ = model.norm(x, ps.norm, st)
	logits, _ = model.head(reshape_to(x, D, :), ps.head, st)
	return reshape_to(logits, V, size(ids)...)
	# END SOLUTION
end

"""
    generate_cached(model, ps, st, prompt; max_new_tokens = 50, temperature = 1.0, rng = default_rng(),
        cache = KVCache(model))

Module 13's `generate`, with a key-value cache: the prompt in one pass, then one token a pass. The same tokens.
"""
function generate_cached(model::GPT, ps, st, prompt::AbstractVector{<:Integer}; max_new_tokens::Integer = 50,
		temperature::Real = 1.0, rng::AbstractRNG = default_rng(), cache::KVCache = KVCache(model))
	isempty(prompt) && throw(ArgumentError("generate_cached needs a prompt of at least one token"))
	max_new_tokens >= 0 || throw(ArgumentError("max_new_tokens must not be negative"))
	# TODO: Reset the cache; the prefill; then sample, append and run one token at a time.
	#
	# APPROACH:
	# 1. `reset!(cache)`; `tokens = collect(Int, prompt)`
	# 2. `logits = cached_forward!(model, ps, st, tokens, cache)`
	# 3. For each `step` in `1:max_new_tokens`: `next = sample_next_token(rng, logits[:, end]; temperature)`;
	#    `push!(tokens, next)`; unless it is the last step, `logits = cached_forward!(model, ps, st, [next], cache)`
	# 4. Return `tokens`
	#
	# HINT: The last token needs no pass: nothing will be sampled after it
	# BEGIN SOLUTION
	reset!(cache)
	tokens = collect(Int, prompt)
	logits = cached_forward!(model, ps, st, tokens, cache)
	for step in 1:max_new_tokens
		next = sample_next_token(rng, logits[:, end]; temperature)
		push!(tokens, next)
		step < max_new_tokens && (logits = cached_forward!(model, ps, st, [next], cache))
	end
	return tokens
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: A Model with a Cache, and Generation

**What we're testing**: the logits of a `GPT` on a text, against the prefill of its first five tokens and the rest one
at a time, for one sequence and for two; the tokens of `generate_cached` against Module 13's `generate`, greedy and
sampled; a text longer than the cache
**Why it matters**: a cache that changes one token is a bug users read
**Expected**: the same logits at every position; the same tokens
=#

# %% test
function test_unit_generate_cached()
	println("🧪 Unit Test: A Model with a Cache, and Generation...")
	model = GPT(30 => 32; layers = 2, heads = 4, max_length = 12)
	ps, st = setup(Xoshiro(3), model)
	for ids in (rand(Xoshiro(4), 1:30, 9), rand(Xoshiro(5), 1:30, 9, 2))
		full, _ = model(ids, ps, st)
		cache = KVCache(model; batch = size(ids, 2))
		prefill = cached_forward!(model, ps, st, ids[1:5, :], cache)
		@assert cache.length == 5 && prefill ≈ full[:, 1:5, :]
		for t in 6:9
			@assert cached_forward!(model, ps, st, ids[t:t, :], cache) ≈ full[:, t:t, :] "Token $(t)"
		end
		@assert cache.length == 9
	end
	println("  ✓ The logits of the full pass, from the prefill and one token at a time, for one and two sequences")
	prompt = [3, 14, 15]
	@assert generate_cached(model, ps, st, prompt; max_new_tokens = 9, temperature = 0) ==
		generate(model, ps, st, prompt; max_new_tokens = 9, temperature = 0) "Greedy"
	@assert generate_cached(model, ps, st, prompt; max_new_tokens = 9, rng = Xoshiro(6)) ==
		generate(model, ps, st, prompt; max_new_tokens = 9, rng = Xoshiro(6)) "Sampled, with the same random numbers"
	@assert generate_cached(model, ps, st, prompt; max_new_tokens = 0) == prompt
	println("  ✓ The tokens of Module 13's generate, greedy and sampled")
	@assert try generate_cached(model, ps, st, prompt; max_new_tokens = 11); false catch e; e isa ArgumentError end
	@assert try generate_cached(model, ps, st, Int[]); false catch e; e isa ArgumentError end
	println("  ✓ A text longer than the model's positions, and an empty prompt, refused")
	println("✅ A model with a cache, and generation, work correctly!")
end

test_unit_generate_cached()

# %% [markdown]
#=
## 🔧 Integration: Two Texts at Once

A cache with a batch of two: two prompts of the same length prefilled together, then each step one new token for each,
greedy, against each text generated alone. Serving systems batch many sequences in one cache in this way, so that the
weights read for a step serve them all.
=#

# %%
function generate_two_at_once()
	model = GPT(30 => 32; layers = 2, heads = 4, max_length = 24)
	ps, st = setup(Xoshiro(10), model)
	prompts = [3 7; 14 1; 15 29]
	cache = KVCache(model; batch = 2)
	logits = cached_forward!(model, ps, st, prompts, cache)
	texts = [prompts[:, 1], prompts[:, 2]]
	for step in 1:12
		next = [argmax(logits[:, end, b]) for b in 1:2]
		push!.(texts, next)
		step < 12 && (logits = cached_forward!(model, ps, st, reshape(next, 1, 2), cache))
	end
	for b in 1:2
		alone = generate(model, ps, st, prompts[:, b]; max_new_tokens = 12, temperature = 0)
		println("Text ", b, ": ", texts[b], texts[b] == alone ? ", as generated alone" : ", NOT as generated alone")
	end
end

generate_two_at_once()

# %% [markdown]
#=
## 📊 Systems Analysis: Work Saved, Memory Paid

### The Memory of the Cache

📐's formula for models of several sizes, in the precision they are served in, beside the bytes of their weights. The
first row is measured by `cache_bytes`; the others are architectures' published sizes: GPT-2 small, Llama 2 7B (32
blocks of 32 heads of 128, 4,096 positions), and Llama 3 8B, whose 32 query heads share 8 heads of keys and values
(grouped-query attention).
=#

# %%
function analyze_cache_memory()
	println("📊 The Memory of the Cache, for One Sequence at the Longest")
	model = GPT(64 => 64; layers = 2, heads = 4, max_length = 256)
	println(rpad("Model", 34), lpad("Cache", 12), lpad("Weights", 12), lpad("Cache ÷ weights", 17))
	show_row(name, cache, weights) = println(rpad(name, 34), lpad(string(round(cache / 1e6; digits = 2), " MB"), 12),
		lpad(string(round(weights / 1e6; digits = 1), " MB"), 12), lpad(round(cache / weights; digits = 3), 17))
	show_row("This module's GPT, Float32", cache_bytes(KVCache(model)), 4 * parameter_count(model))
	show_row("GPT-2 small, Float32", kv_cache_bytes(12, 12, 64, 1024), 4 * 124_439_808)
	show_row("GPT-2 small, Float32, batch of 8", kv_cache_bytes(12, 12, 64, 1024; batch = 8), 4 * 124_439_808)
	show_row("Llama 2 7B, Float16", kv_cache_bytes(32, 32, 128, 4096; bytes_per_number = 2), 2 * 6_738_415_616)
	show_row("Llama 3 8B, Float16, 8 KV heads", kv_cache_bytes(32, 8, 128, 8192; bytes_per_number = 2), 2 * 8_030_261_248)
	show_row("Llama 3 8B, batch of 32", kv_cache_bytes(32, 8, 128, 8192; batch = 32, bytes_per_number = 2),
		2 * 8_030_261_248)
end

analyze_cache_memory()

# %% [markdown]
#=
**What the measurement shows**: for this module's small model the cache at its 256 positions is half the size of its weights;
for GPT-2 small, 15%: 75.5 MB against 498 MB. A batch of 8 sequences of GPT-2 needs 604 MB, more than the weights.
Llama 2 7B needs 2.1 GB a sequence against 13.5 GB of weights; Llama 3 8B, whose 32 query heads share 8 heads of keys
and values, needs half that at twice the positions, 1.07 GB at 8,192 tokens, and a batch of 32 of them 34.4 GB, more
than twice its weights. In serving, the cache, not the weights, limits how many users a machine holds.
=#

# %% [markdown]
#=
### Time Saved

A `GPT` of $D = 64$, 2 blocks of 4 heads, 64 tokens, from a prompt of 8, generating 16 to 240 tokens: the time without
the cache and with it, and the ratio of the operations each did, counted by 📐's table.
=#

# %%
function step_flops(model, context, new)
	D, V, L = model.norm.dimension, model.embedding.token.vocabulary, length(model.blocks)
	return L * (24D^2 * new + 4 * context * new * D) + 2D * V * new
end

function analyze_time_saved()
	println("📊 Time Saved (D = 64, 2 blocks, 4 heads, a prompt of 8)")
	model = GPT(64 => 64; layers = 2, heads = 4, max_length = 256)
	ps, st = setup(Xoshiro(20), model)
	prompt = rand(Xoshiro(21), 1:64, 8)
	generate(model, ps, st, prompt; max_new_tokens = 2, temperature = 0)
	generate_cached(model, ps, st, prompt; max_new_tokens = 2, temperature = 0)
	println(rpad("New tokens", 12), lpad("Without (s)", 13), lpad("With (s)", 10), lpad("Faster", 8),
		lpad("Operations ÷", 14), lpad("Same tokens", 13))
	for new in (16, 64, 128, 240)
		start = time_ns()
		plain = generate(model, ps, st, prompt; max_new_tokens = new, temperature = 0)
		without = (time_ns() - start) / 1e9
		start = time_ns()
		cached = generate_cached(model, ps, st, prompt; max_new_tokens = new, temperature = 0)
		with = (time_ns() - start) / 1e9
		naive_flops = sum(t -> step_flops(model, t, t), 8:(8 + new - 1))
		cached_flops = step_flops(model, 8, 8) + sum(t -> step_flops(model, t, 1), 9:(8 + new - 1); init = 0)
		println(rpad(new, 12), lpad(round(without; digits = 2), 13), lpad(round(with; digits = 3), 10),
			lpad(string(round(without / with; digits = 1), "×"), 8), lpad(round(naive_flops / cached_flops; digits = 1), 14),
			lpad(plain == cached, 13))
	end
end

analyze_time_saved()

# %% [markdown]
#=
**What the measurement shows**: the cache made generation 8.3 times faster for 16 tokens and 77.4 times faster for 240, while the
operations fell 10.9 and 133.6 times. The saving grew with the length, as the work without the cache grows with its
square, and stayed below the operations removed, by a factor of 1.3 to 1.7: what remains of each step (reading every
weight, copying the cached keys and values, running loops on one column) does not shrink with the operations. Every
text was the same, token for token.
=#

# %% [markdown]
#=
### One Step, as the Text Grows

The time of one step at contexts of 16 to 240 tokens: without the cache, the whole context through the model; with it,
one token against the cached keys and values. Then the prompt's two phases: 64 tokens in one prefill pass against the
same 64 tokens one decoding step at a time.
=#

# %%
function analyze_step_time()
	println("📊 One Step, as the Text Grows")
	model = GPT(64 => 64; layers = 2, heads = 4, max_length = 256)
	ps, st = setup(Xoshiro(30), model)
	text = rand(Xoshiro(31), 1:64, 241)
	println(rpad("Context", 10), lpad("Without (ms)", 14), lpad("With (ms)", 11))
	for context in (16, 64, 128, 240)
		without = measure_latency(() -> model(text[1:(context + 1)], ps, st); warmup = 1, iterations = 3).median
		cache = KVCache(model)
		cached_forward!(model, ps, st, text[1:context], cache)
		with = measure_latency(() -> (cache.length = context; cached_forward!(model, ps, st, text[context + 1:context + 1],
			cache)); warmup = 1, iterations = 10).median
		println(rpad(context, 10), lpad(round(without; digits = 2), 14), lpad(round(with; digits = 3), 11))
	end
	cache = KVCache(model)
	prefill = measure_latency(() -> (reset!(cache); cached_forward!(model, ps, st, text[1:64], cache));
		warmup = 1, iterations = 5).median
	decode = measure_latency(() -> begin
		reset!(cache)
		for t in 1:64
			cached_forward!(model, ps, st, text[t:t], cache)
		end
	end; warmup = 1, iterations = 3).median
	println("64 tokens: one prefill pass ", round(prefill; digits = 2), " ms, 64 decoding steps ", round(decode; digits = 2),
		" ms: ", round(decode / prefill; digits = 1), " times as long for the same tokens")
end

analyze_step_time()

# %% [markdown]
#=
**What the measurement shows**: without the cache, one step took 1.55 ms at a context of 16 and 40.5 ms at 240: 26 times more for
15 times the context, the attention's square beginning to show beside the projections. With it, from 0.125 to 0.32 ms:
the projections and the MLP of one token stay the same, and only the attention to the cached keys grows. The 64
tokens in one prefill pass took 6.63 ms, and one at a time 8.59 ms, 1.3 times as long: on your loops a product of one
column costs about as much for each operation as one of 64.
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again; then a model trained for a few steps generates with the cache and without it, greedy and
sampled, from three prompts: the same texts each time, and a cache reused across them.
=#

# %% test
function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_kv_cache()
	test_unit_cached_attention()
	test_unit_generate_cached()
	println("Running integration scenarios...")
	model = GPT(12 => 16; layers = 2, heads = 2, max_length = 24)
	ps, st = setup(Xoshiro(40), model)
	stream = repeat(collect(1:12), 4)
	optimiser = setup(Adam(0.01f0), ps)
	for step in 1:30
		ids = reshape(stream[step % 12 .+ (1:16)], 16, 1)
		_, (gradient,) = value_and_gradient(p -> next_token_loss(first(model(ids, p, st)), ids), ps)
		update!(optimiser, ps, gradient)
	end
	cache = KVCache(model)
	for (prompt, seed) in (([1, 2, 3], 41), ([7], 42), ([5, 6, 7, 8, 9], 43))
		@assert generate_cached(model, ps, st, prompt; max_new_tokens = 15, temperature = 0, cache) ==
			generate(model, ps, st, prompt; max_new_tokens = 15, temperature = 0)
		@assert generate_cached(model, ps, st, prompt; max_new_tokens = 15, rng = Xoshiro(seed), cache) ==
			generate(model, ps, st, prompt; max_new_tokens = 15, rng = Xoshiro(seed))
	end
	println("  ✓ A trained model, three prompts, greedy and sampled, one cache reused: the same texts")
	println("🎉 ALL TESTS PASSED! Module 18 is complete.")
end

test_module()

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: The Size of the Cache

**Question**: a model of 12 blocks, 12 heads of 64, serves 8 sequences of up to 2,048 tokens in Float32. How large is
its cache, and how does that compare with its 125 million parameters' weights?

**Consider**:
- `kv_cache_bytes(12, 12, 64, 2048; batch = 8)`: 1.21 GB, against 500 MB of weights: 2.4 times
- The cache grows with the batch and the length; the weights do not
- Grouped-query attention shares each key-value head among several query heads: 📊's Llama 3 row

### Question 2: Why Not the Whole Saving

**Question**: 📊 counted the operations the cache removed, and timed the generation. Why did the time fall less than
the operations?

**Consider**:
- What the cache cannot remove: each step still reads every weight, and runs Module 01's loops on one column, where
  they are slowest for each operation
- Each step copies the cached keys and values it attends to (`cache.keys[l][:, 1:t, :, :]` makes a new array)
- The textbook's 13.10.2: a decoding step is bound by the bytes of the weights, not by its operations

### Question 3: Prefill and Decode

**Question**: 📊 ran 64 tokens as one prefill pass and as 64 decoding steps, and the steps took only 1.3 times as long.
Why so little with your loops, and why would it be far more on BLAS?

**Consider**:
- The prefill multiplies each weight matrix by 64 columns at once; a decoding step by one
- Your loop product runs at about the same rate for one column as for 64; Module 14 measured BLAS at 11.0 GFLOP/s for
  one column and 80.8 for 64: one column is far below the ridge
- Serving systems process prompts in one pass, and batch the decoding steps of many users together

### Question 4: A Full Cache

**Question**: a conversation reaches the cache's last position. What can a server do?

**Consider**:
- Stop, or start again with a shorter context: what is forgotten?
- Keep the first few tokens and a window of the latest (StreamingLLM: the first tokens draw much of the attention)
- Allocate the cache in blocks as it grows, not at the longest from the start (PagedAttention, the textbook's 13.10.5)

After these, consider: what surprised you most? Which trade-off did you meet: memory for work, or one fast pass for
many slow ones?
=#

# %% [markdown]
#=
## ⭐ Aha Moment: The Same Text, Without the Repeated Work

**What you built:** a key-value cache, attention against it, and generation with it.

**Why it matters:** a small model trained on one sentence writes the same text with the cache as without it, in a
fraction of the time. It was trained on windows of 24 characters, so past the 24th position its learned positions are
untrained and its text decays; the cache reproduces that decay too, token for token.
=#

# %%
function windows(stream, starts, length)
	return reduce(hcat, [stream[s:(s + length - 1)] for s in starts])
end

function demo_memoisation()
	println("🎯 AHA MOMENT: The Same Text, Without the Repeated Work")
	text = repeat("the cat sat on the mat. ", 20)
	tokeniser = build_vocabulary!(CharTokeniser(), [text])
	stream = encode(tokeniser, text)
	model = GPT(vocabulary_size(tokeniser) => 32; layers = 2, heads = 4, max_length = 200)
	ps, st = setup(Xoshiro(60), model)
	optimiser = setup(Adam(0.01f0), ps)
	rng = Xoshiro(61)
	for _ in 1:150
		ids = windows(stream, rand(rng, 1:(length(stream) - 24), 8), 24)
		_, (gradient,) = value_and_gradient(p -> next_token_loss(first(model(ids, p, st)), ids), ps)
		update!(optimiser, ps, gradient)
	end
	prompt = encode(tokeniser, "the ")
	generate(model, ps, st, prompt; max_new_tokens = 2, temperature = 0)
	generate_cached(model, ps, st, prompt; max_new_tokens = 2, temperature = 0)
	start = time_ns()
	plain = generate(model, ps, st, prompt; max_new_tokens = 190, temperature = 0)
	without = (time_ns() - start) / 1e9
	start = time_ns()
	cached = generate_cached(model, ps, st, prompt; max_new_tokens = 190, temperature = 0)
	with = (time_ns() - start) / 1e9
	println("The first 24 characters, the positions it was trained on: \"", decode(tokeniser, cached[1:24]), "\"")
	println("190 tokens: ", round(without; digits = 2), " s without the cache, ", round(with; digits = 2), " s with it, ",
		round(without / with; digits = 1), " times faster; the same text: ", plain == cached)
	println("✨ The tokens already seen are never computed again!")
end

demo_memoisation()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Memoisation

Congratulations! Your language model now generates without redoing its work.

### Key Accomplishments
- `KVCache`, sized for any `GPT`, `reset!`, `cache_bytes` and `kv_cache_bytes`
- `causal_offset_mask`, Module 12's mask shifted by the tokens already cached
- `cached_attention!` and `cached_forward!`: a model's pass for new tokens only
- `generate_cached`: Module 13's `generate`, the same tokens, without the repeated work
- All tests pass (`test_module()`), up to a trained model generating the same texts with and without the cache

### Systems Insights Discovered
- **Memory**: GPT-2 small's cache is 15% of its weights for one sequence and 121% for eight; Llama 3 8B's, for 32 sequences, twice its weights
- **Time**: 8.3 to 77.4 times faster for 16 to 240 tokens, the same texts; less than the 10.9 to 133.6 times fewer operations
- **One step**: a step without the cache grew from 1.55 to 40.5 ms as the context grew from 16 to 240; with it, from 0.125 to 0.32 ms

### Ready for Next Steps
You can now generate long texts at a cost that grows with their length, not its square.

**Next**: Module 19 measures every optimisation of Modules 14 to 18 with the same care: repeated runs, confidence
intervals, and comparisons that say when a difference is real.
=#
