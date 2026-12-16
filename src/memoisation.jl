# Written by scripts/build_course.jl from course/18_memoisation.jl: edit that file, not this one.

export KVCache, reset!, cache_bytes, kv_cache_bytes, causal_offset_mask
export cached_attention!, cached_forward!, generate_cached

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
	return 2 * layers * batch * heads * max_length * head_dimension * bytes_per_number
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
	return BitMatrix([j <= start + i for j in 1:(start + new), i in 1:new])
end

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
end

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
	reset!(cache)
	tokens = collect(Int, prompt)
	logits = cached_forward!(model, ps, st, tokens, cache)
	for step in 1:max_new_tokens
		next = sample_next_token(rng, logits[:, end]; temperature)
		push!(tokens, next)
		step < max_new_tokens && (logits = cached_forward!(model, ps, st, [next], cache))
	end
	return tokens
end
