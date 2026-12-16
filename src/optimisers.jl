# Written by scripts/build_course.jl from course/07_optimisers.jl: edit that file, not this one.

export AbstractRule, SGD, Adam, AdamW, Leaf, init, apply!, update_moments!, update!

"""
    AbstractRule

The supertype of the optimisers' rules: `SGD`, `Adam` and `AdamW`. A rule holds its hyperparameters; its methods
`init` and `apply!` say what state it keeps for an array and how it makes a step.
"""
abstract type AbstractRule end

"""Throws unless each named value is finite and at least zero, and, if `below_one`, less than one."""
function check_hyperparameters(; below_one = (), values...)
	for (name, value) in pairs(values)
		isfinite(value) && value >= 0 || throw(ArgumentError(
			"$name must be finite and at least zero, not $value\n" *
			"  💡 A negative learning rate climbs the loss; a negative decay grows the weights\n" *
			"  🔧 Pass a value such as $name = 0.01"))
		name in below_one && value >= 1 && throw(ArgumentError(
			"$name must be less than one, not $value\n" *
			"  💡 A moving average with a factor of one never forgets, and above one it grows without bound\n" *
			"  🔧 Pass a value such as 0.9"))
	end
end

"""
    SGD(learning_rate = 0.01; momentum = 0, weight_decay = 0)

Stochastic gradient descent: `x .-= learning_rate .* v`, where the velocity `v = momentum .* v .+ g` is kept for each
array when `momentum > 0`, and `g` is the gradient plus `weight_decay .* x`.
"""
struct SGD <: AbstractRule
	learning_rate::Float32
	momentum::Float32
	weight_decay::Float32
	function SGD(learning_rate::Real = 0.01; momentum::Real = 0, weight_decay::Real = 0)
		check_hyperparameters(; learning_rate, momentum, weight_decay, below_one = (:momentum,))
		return new(learning_rate, momentum, weight_decay)
	end
end

"""
    init(rule, x)

The state that `rule` keeps for the array `x`: for `SGD`, its velocity, an array of zeros of the size of `x` when
`rule.momentum > 0`, else `nothing`.

TODO: Return the velocity of `x`, or `nothing` without momentum.

APPROACH:
1. Without momentum, `rule.momentum == 0`, there is no state: `nothing`
2. With it, the velocity starts at zero: `zero(x)`, an array of zeros of the size and type of `x`

EXAMPLE:
```julia
julia> init(SGD(0.1; momentum = 0.9), Float32[1, 2])
2-element Vector{Float32}:
 0.0
 0.0
```
"""
function init(rule::SGD, x::AbstractArray)
	return rule.momentum == 0 ? nothing : zero(x)
end

"""
    apply!(rule, state, x, dx)

One step of `rule` for the array `x`, whose gradient is `dx`: the new state, and the step to subtract from `x`. The
state's arrays are changed in place; `x` is not.

TODO: Write SGD's step, with weight decay and momentum.

APPROACH:
1. The gradient: `dx`, plus `rule.weight_decay .* x` if the decay is not zero
2. Without momentum (`state === nothing`): return `nothing` and `rule.learning_rate .* g`
3. With it: `state .= rule.momentum .* state .+ g`, in place, then return `state` and `rule.learning_rate .* state`

EXAMPLE:
```julia
julia> apply!(SGD(0.1), nothing, Float32[1, 2], Float32[0.1, 0.2])
(nothing, Float32[0.01, 0.02])
```

HINT: `.=` writes into the array that is already there: the velocity is kept from step to step without a new one.
"""
function apply!(rule::SGD, state, x::AbstractArray, dx::AbstractArray)
	g = rule.weight_decay == 0 ? dx : dx .+ rule.weight_decay .* x
	state === nothing && return nothing, rule.learning_rate .* g
	state .= rule.momentum .* state .+ g
	return state, rule.learning_rate .* state
end

"""
    Adam(learning_rate = 0.001; betas = (0.9, 0.999), epsilon = 1e-8, weight_decay = 0)

Adam: each array's step is `learning_rate .* m̂ ./ (sqrt.(v̂) .+ epsilon)`, from moving averages of the gradient and
of its square kept for each array, corrected for their start at zero. Weight decay is added to the gradient.
"""
struct Adam <: AbstractRule
	learning_rate::Float32
	betas::NTuple{2, Float32}
	epsilon::Float32
	weight_decay::Float32
	function Adam(learning_rate::Real = 0.001; betas = (0.9, 0.999), epsilon::Real = 1e-8, weight_decay::Real = 0)
		β1, β2 = betas
		check_hyperparameters(; learning_rate, β1, β2, epsilon, weight_decay, below_one = (:β1, :β2))
		return new(learning_rate, (β1, β2), epsilon, weight_decay)
	end
end

"""
    AdamW(learning_rate = 0.001; betas = (0.9, 0.999), epsilon = 1e-8, weight_decay = 0.01)

Adam with decoupled weight decay: each array's step is
`learning_rate .* (m̂ ./ (sqrt.(v̂) .+ epsilon) .+ weight_decay .* x)`, the moments averaging the gradient alone.
"""
struct AdamW <: AbstractRule
	learning_rate::Float32
	betas::NTuple{2, Float32}
	epsilon::Float32
	weight_decay::Float32
	function AdamW(learning_rate::Real = 0.001; betas = (0.9, 0.999), epsilon::Real = 1e-8, weight_decay::Real = 0.01)
		β1, β2 = betas
		check_hyperparameters(; learning_rate, β1, β2, epsilon, weight_decay, below_one = (:β1, :β2))
		return new(learning_rate, (β1, β2), epsilon, weight_decay)
	end
end

"""
    init(rule::Union{Adam, AdamW}, x)

The state of Adam and AdamW for the array `x`: the named tuple `(m, v, t)` of the two moments, arrays of zeros of the
size of `x`, and the count of the steps they have averaged, zero.

TODO: Return the moments and the count of a new array.

EXAMPLE:
```julia
julia> init(Adam(), Float32[1, 2])
(m = Float32[0.0, 0.0], v = Float32[0.0, 0.0], t = 0)
```

HINT: `(m = ..., v = ..., t = ...)` makes a named tuple; `zero(x)` twice makes two arrays, not one.
"""
function init(rule::Union{Adam, AdamW}, x::AbstractArray)
	return (m = zero(x), v = zero(x), t = 0)
end

"""
    update_moments!(rule, state, dx)

Averages the gradient `dx` into the moments of `state`, in place, and counts the step: the new state `(m, v, t)`, and
the corrected moments `m̂` and `v̂`, new arrays.

TODO: Update the moments and return the state with the corrected moments.

APPROACH:
1. `β1, β2 = rule.betas`, and `(; m, v, t) = state` takes the state apart
2. `m .= β1 .* m .+ (1 - β1) .* dx` and `v .= β2 .* v .+ (1 - β2) .* dx .^ 2`: in place
3. `t + 1` is the new count
4. `m̂ = m ./ (1 - β1^t)` and `v̂ = v ./ (1 - β2^t)`, with the new count
5. Return `(m = m, v = v, t = t)`, `m̂` and `v̂`

EXAMPLE:
```julia
julia> state, m̂, v̂ = update_moments!(Adam(), init(Adam(), Float32[1, 2]), Float32[0.1, 0.2]);

julia> m̂, v̂   # at the first step, the gradient and its square
(Float32[0.1, 0.2], Float32[0.01, 0.04])
```

HINT: `(; m, v, t) = state` sets `m`, `v` and `t` from the fields of the same names.
"""
function update_moments!(rule::Union{Adam, AdamW}, state, dx::AbstractArray)
	β1, β2 = rule.betas
	(; m, v, t) = state
	m .= β1 .* m .+ (1 - β1) .* dx
	v .= β2 .* v .+ (1 - β2) .* dx .^ 2
	t += 1
	m̂ = m ./ (1 - β1^t)
	v̂ = v ./ (1 - β2^t)
	return (m = m, v = v, t = t), m̂, v̂
end

"""
    apply!(rule::Adam, state, x, dx)

Adam's step for the array `x`, whose gradient is `dx`: the new state and the step,
`learning_rate .* m̂ ./ (sqrt.(v̂) .+ epsilon)`.

TODO: Write Adam's step with `update_moments!`.

APPROACH:
1. The gradient: `dx`, plus `rule.weight_decay .* x` if the decay is not zero
2. `state, m̂, v̂ = update_moments!(rule, state, g)`
3. Return `state` and `rule.learning_rate .* m̂ ./ (sqrt.(v̂) .+ rule.epsilon)`

EXAMPLE:
```julia
julia> rule = Adam(0.01); _, step = apply!(rule, init(rule, Float32[1, 2]), Float32[1, 2], Float32[0.1, 0.2]);

julia> step   # at the first step, the learning rate times the gradient's sign
2-element Vector{Float32}:
 0.01
 0.01
```
"""
function apply!(rule::Adam, state, x::AbstractArray, dx::AbstractArray)
	g = rule.weight_decay == 0 ? dx : dx .+ rule.weight_decay .* x
	state, m̂, v̂ = update_moments!(rule, state, g)
	return state, rule.learning_rate .* m̂ ./ (sqrt.(v̂) .+ rule.epsilon)
end

"""
    apply!(rule::AdamW, state, x, dx)

AdamW's step for the array `x`, whose gradient is `dx`: the new state and the step,
`learning_rate .* (m̂ ./ (sqrt.(v̂) .+ epsilon) .+ weight_decay .* x)`, the moments averaging `dx` alone.

TODO: Write AdamW's step, the decay outside the moments.

APPROACH:
1. `state, m̂, v̂ = update_moments!(rule, state, dx)`: the gradient alone, no decay
2. Return `state` and `rule.learning_rate .* (m̂ ./ (sqrt.(v̂) .+ rule.epsilon) .+ rule.weight_decay .* x)`

EXAMPLE:
```julia
julia> rule = AdamW(0.1; betas = (0, 0), weight_decay = 0.5);

julia> last(apply!(rule, init(rule, Float32[2]), Float32[2], Float32[1]))   # 0.1 × (1 + 0.5 × 2)
1-element Vector{Float32}:
 0.2
```
"""
function apply!(rule::AdamW, state, x::AbstractArray, dx::AbstractArray)
	state, m̂, v̂ = update_moments!(rule, state, dx)
	return state, rule.learning_rate .* (m̂ ./ (sqrt.(v̂) .+ rule.epsilon) .+ rule.weight_decay .* x)
end

"""
    Leaf(rule, state)

The optimiser's state for one array: the rule, and what it keeps for that array, changed by each `update!`.
"""
mutable struct Leaf{R <: AbstractRule, S}
	rule::R
	state::S
end

Base.show(io::IO, leaf::Leaf) = print(io, "Leaf(", nameof(typeof(leaf.rule)), ")")

"""
    setup(rule::AbstractRule, ps)

The optimiser's state for the parameters `ps`: a tree of the shape of `ps`, through tuples and named tuples, with a
`Leaf(rule, init(rule, x))` for each array `x` of floating-point numbers and `nothing` for anything else. Throws if
an array appears twice.
"""
function setup(rule::AbstractRule, ps)
	return make_leaves(rule, ps, IdDict{Any, Nothing}())
end

function make_leaves(rule, x::AbstractArray{<:AbstractFloat}, seen)
	haskey(seen, x) && throw(ArgumentError(
		"The same array appears twice in the parameters\n" *
		"  💡 It would get two states and two steps at each update\n" *
		"  🔧 Keep each array once in the parameters, or give each place an array of its own"))
	seen[x] = nothing
	return Leaf(rule, init(rule, x))
end
make_leaves(rule, x::Union{Tuple, NamedTuple}, seen) = map(p -> make_leaves(rule, p, seen), x)
make_leaves(rule, x, seen) = nothing

"""
    update!(state, ps, grads)

One step of the optimiser for every array of the parameters `ps`, in place, from their gradients `grads`, both of the
shape of `state` (which `setup` made): each `Leaf`'s state is updated, and its step subtracted from its array. A
gradient of `nothing` leaves the array and its state unchanged. Returns `ps`.
"""
function update!(state::Union{Tuple, NamedTuple}, ps, grads)
	grads === nothing && return ps
	map((s, p, g) -> update!(s, p, g), state, ps, grads)
	return ps
end

update!(::Nothing, x, dx) = x

"""
    update!(leaf::Leaf, x, dx)

One step of the leaf's rule for the array `x`, whose gradient is `dx`: the leaf's state is updated, and the step is
subtracted from `x`, in place. Nothing changes if `dx` is `nothing`. Returns `x`.

TODO: Take the step and store the new state.

APPROACH:
1. `state, step = apply!(leaf.rule, leaf.state, x, dx)`
2. `leaf.state = state`: the leaf is mutable, so the state is kept for the next step
3. `x .-= step`, in place: the network's arrays are the ones that change

HINT: `leaf.state, step = apply!(...)` stores the state in one line.
"""
function update!(leaf::Leaf, x::AbstractArray, dx)
	dx === nothing && return x
	size(dx) == size(x) || throw(DimensionMismatch(
		"A gradient of size $(size(dx)) for an array of size $(size(x))\n" *
		"  💡 The gradients must have the structure and the sizes of the parameters\n" *
		"  🔧 Pass gradient(loss_of, ps)[1], the gradient with respect to ps"))
	leaf.state, step = apply!(leaf.rule, leaf.state, x, dx)
	x .-= step
	return x
end
