# Written by scripts/build_course.jl from course/11_embeddings.jl: edit that file, not this one.

export check_token_ids, embedding_lookup, Embedding, PositionalEncoding, sinusoidal_table, EmbeddingLayer
export pad_sequences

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
	return weight[:, ids]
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
		Δweight = zeros(Float32, size(weight))
		Δcolumns = reshape(Δ, size(weight, 1), :)
		for (k, id) in enumerate(ids)
			@views Δweight[:, id] .+= Δcolumns[:, k]
		end
		return Δweight, nothing
	end
	return y, embedding_pullback
end

embedding_lookup(weight::Variable, ids::AbstractArray{<:Integer}) = record(embedding_lookup, weight, ids)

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
	limit = sqrt(6.0f0 / (layer.vocabulary + layer.dimension))
	weight = rand(rng, Float32, layer.dimension, layer.vocabulary) .* (2limit) .- limit
	return (; weight)
end

"""
    parameter_count(layer::Embedding)

`V × D`: a vector of `D` numbers for each of the `V` tokens.
"""
function parameter_count(layer::Embedding)
	return layer.vocabulary * layer.dimension
end

"""
    (layer::Embedding)(ids, ps, st)

The vectors of the token numbers `ids`, `(D, size(ids)...)`, and the state, unchanged.

TODO: Look up the columns of `ps.weight`.
"""
function (layer::Embedding)(ids, ps, st)
	check_token_ids(ids, layer.vocabulary)
	return embedding_lookup(ps.weight, ids), st
end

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
	limit = sqrt(2.0f0 / layer.dimension)
	return (; positions = rand(rng, Float32, layer.dimension, layer.max_length) .* (2limit) .- limit)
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
	columns = ps.positions[:, start:(start + size(x, 2) - 1)]
	return add(x, columns), st
end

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
	table = zeros(Float32, dimension, max_length)
	for t in 1:max_length, r in 1:dimension
		angle = (t - 1) / 10000.0^(2((r - 1) ÷ 2) / dimension)
		table[r, t] = isodd(r) ? sin(angle) : cos(angle)
	end
	return table
end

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
	token = initial_parameters(rng, layer.token)
	layer.kind == :learned || return (; token)
	return (; token, positions = initial_parameters(rng, layer.positions))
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
end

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
	T = length === nothing ? maximum(Base.length, sequences; init = 0) : length
	ids = fill(Int(pad_id), T, Base.length(sequences))
	mask = falses(T, Base.length(sequences))
	for (b, sequence) in enumerate(sequences)
		n = min(Base.length(sequence), T)
		ids[1:n, b] = sequence[1:n]
		mask[1:n, b] .= true
	end
	return ids, mask
end
