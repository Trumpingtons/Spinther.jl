# Written by scripts/build_course.jl from course/13_transformers.jl: edit that file, not this one.

export layernorm, LayerNorm, MLP, TransformerBlock, GPT, next_token_loss, sample_next_token, generate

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
	D = size(x, 1)
	μ = sum(x; dims = 1) ./ D
	centred = x .- μ
	σ² = sum(abs2, centred; dims = 1) ./ D
	return scale .* centred ./ sqrt.(σ² .+ epsilon) .+ bias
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
	return (; scale = ones(Float32, layer.dimension), bias = zeros(Float32, layer.dimension))
end

parameter_count(layer::LayerNorm) = 2 * layer.dimension

function (layer::LayerNorm)(x, ps, st)
	size(x, 1) == layer.dimension || throw(DimensionMismatch(
		"$(layer) expects vectors of $(layer.dimension), got $(size(x, 1)) (input of size $(size(x)))"))
	return layernorm(x, ps.scale, ps.bias; layer.epsilon), st
end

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
	h, _ = layer.up(reshape_to(x, layer.dimension, :), ps.up, st)
	y, _ = layer.down(h, ps.down, st)
	return reshape_to(y, size(x)...), st
end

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
	h, _ = block.norm1(x, ps.norm1, st)
	a, _ = block.attention(h, ps.attention, st; mask)
	x = add(x, a)
	h, _ = block.norm2(x, ps.norm2, st)
	m, _ = block.mlp(h, ps.mlp, st)
	return add(x, m), st
end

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
	return (; embedding = initial_parameters(rng, model.embedding),
		blocks = Tuple(initial_parameters(rng, block) for block in model.blocks),
		norm = initial_parameters(rng, model.norm), head = initial_parameters(rng, model.head))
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
	x, _ = model.embedding(ids, ps.embedding, st.embedding)
	mask = causal_mask(size(ids, 1))
	for (block, p) in zip(model.blocks, ps.blocks)
		x, _ = block(x, p, st; mask)
	end
	x, _ = model.norm(x, ps.norm, st)
	logits, _ = model.head(reshape_to(x, D, :), ps.head, st)
	return reshape_to(logits, V, size(ids)...), st
end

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
	V, T = size(logits, 1), size(ids, 1)
	predictions = reshape_to(logits[:, 1:(T - 1), :], V, :)
	targets = vec(ids[2:T, :])
	return cross_entropy_loss(predictions, targets)
end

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
	temperature == 0 && return argmax(logits)
	z = (Float64.(logits) .- maximum(logits)) ./ temperature
	p = exp.(z) ./ sum(exp.(z))
	r = rand(rng)
	return something(findfirst(>(r), cumsum(p)), length(p))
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
	tokens = collect(Int, prompt)
	for _ in 1:max_new_tokens
		logits, _ = model(tokens, ps, st)
		push!(tokens, sample_next_token(rng, logits[:, end]; temperature))
	end
	return tokens
end
