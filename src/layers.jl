# Written by scripts/build_course.jl from course/03_layers.jl: edit that file, not this one.

using Random: AbstractRNG, Xoshiro

export Layer, setup, initial_parameters, initial_states, apply, parameter_count, parameter_arrays
export set_training_mode, trainmode, testmode
export Linear, Dropout, should_apply_dropout, dropout_mask, Sequential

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
	scale = sqrt(1.0f0 / layer.in_features)
	weight = randn(rng, Float32, layer.out_features, layer.in_features) .* scale
	layer.use_bias || return (; weight)
	return (; weight, bias = zeros(Float32, layer.out_features))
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
	y = matmul(ps.weight, x)
	if layer.use_bias
		y = add(y, ps.bias)
	end
	return layer.activation(y), st
end

"""
    parameter_count(layer::Linear)

The number of parameters of `layer`: `out × in` weights, and `out` biases if it has a bias.

TODO: Count them from the layer's sizes, without making them.
"""
function parameter_count(layer::Linear)
	return layer.out_features * layer.in_features + (layer.use_bias ? layer.out_features : 0)
end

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
		0 <= p <= 1 || throw(ArgumentError(
			"Invalid dropout probability: $(p)\n" *
			"  ❌ p must be between 0 and 1\n" *
			"  💡 p is the probability of DROPPING a unit, not of keeping it: 0 keeps all, 1 drops all\n" *
			"  🔧 Common values: Dropout(0.1), light; Dropout(0.3), moderate; Dropout(0.5), strong"))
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
	return training && dropout.p > 0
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
	keep = 1.0f0 - dropout.p
	scale = 1.0f0 / keep
	return map(u -> u < keep ? scale : 0.0f0, rand(rng, Float32, dims))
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
	should_apply_dropout(dropout, st.training) || return x, st
	rng = copy(st.rng)
	mask = dropout_mask(rng, dropout, size(x))
	return multiply(x, mask), merge(st, (; rng))
end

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
