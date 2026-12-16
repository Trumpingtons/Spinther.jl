# Written by scripts/build_course.jl from course/12_attention.jl: edit that file, not this one.

export check_attention_shapes, attention_scores, scale_scores, causal_mask, padding_mask, apply_mask
export scaled_dot_product_attention, split_heads, merge_heads, MultiHeadAttention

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
	batch = size(Q)[3:end]
	q = reshape_to(Q, size(Q, 1), size(Q, 2), :)
	k = reshape_to(K, size(K, 1), size(K, 2), :)
	scores = matmul(transpose_dims(k, 1, 2), q)
	return reshape_to(scores, size(K, 2), size(Q, 2), batch...)
end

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
	return multiply(scores, 1 / sqrt(Float32(d)))
end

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
	return BitMatrix([j <= i for j in 1:T, i in 1:T])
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
	return masked_fill(scores, .!mask, -Inf32)
end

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
	scores = scale_scores(attention_scores(Q, K), size(Q, 1))
	if mask !== nothing
		scores = apply_mask(scores, mask)
	end
	weights = softmax(scores; dims = 1)
	v = reshape_to(V, size(V, 1), size(V, 2), :)
	w = reshape_to(weights, size(weights, 1), size(weights, 2), :)
	output = matmul(v, w)
	return reshape_to(output, size(V, 1), size(Q, 2), size(Q)[3:end]...), weights
end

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
	return permute(reshape_to(x, D ÷ heads, heads, T, B), (1, 3, 2, 4))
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
	return reshape_to(permute(x, (1, 3, 2, 4)), d * H, T, B)
end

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
	return (; query = initial_parameters(rng, layer.query), key = initial_parameters(rng, layer.key),
		value = initial_parameters(rng, layer.value), output = initial_parameters(rng, layer.output))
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
end
