# Written by scripts/build_course.jl from course/06_autograd.jl: edit that file, not this one.

export Variable, value, record, rrule, unbroadcast, one_hot
export topological_order, backward!, zero_grad!, track, value_and_gradient, gradient

"""
    rrule(f, args...; kwargs...)

The rule of `f`: its result `y = f(args...; kwargs...)` and its pullback, a function that takes the gradient of the
loss with respect to `y` and returns a tuple with the gradient with respect to each argument, or `nothing` for one
without. Each function this module differentiates has a method; this one says that `f` has none.
"""
function rrule(f, args...; kwargs...)
	throw(ArgumentError(
		"$(nameof(f)) has no rule: a gradient cannot pass back through it\n" *
		"  💡 Each function that a Variable goes through needs a method of rrule\n" *
		"  🔧 Write rrule(::typeof($(nameof(f))), args...) returning its result and its pullback"))
end

"""
    unbroadcast(Δ, x)

The gradient `Δ`, of the size of a broadcast result, summed back to the size of the input `x`: along every
dimension that `x` lacks or has of size 1, and to a number if `x` is a number.

TODO: Sum `Δ` back to the size of `x`.

APPROACH:
1. If `x` is a number, return `Δ` if it is a number too, else `sum_along(Δ)`
2. If `size(Δ) == size(x)`, return `Δ` unchanged
3. The dimensions to sum: each `d` in `1:ndims(Δ)` with `d > ndims(x)` or `size(x, d) == 1`
4. `sum_along(Δ; dims)` keeps them with size 1: `reshape` the sum to `size(x)`

EXAMPLE:
```julia
julia> unbroadcast(ones(Float32, 3, 4), zeros(Float32, 3))
3-element Vector{Float32}:
 4.0
 4.0
 4.0
```

HINT: `Tuple(d for d in 1:ndims(Δ) if ...)` collects the dimensions.
"""
function unbroadcast(Δ, x)
	x isa Number && return Δ isa Number ? Δ : sum_along(Δ)
	size(Δ) == size(x) && return Δ
	dims = Tuple(d for d in 1:ndims(Δ) if d > ndims(x) || size(x, d) == 1)
	return reshape(sum_along(Δ; dims), size(x))
end

"""
    rrule(::typeof(add), a, b)

The rule of `add`: `y = a + b`, broadcast; each input's gradient is `Δ` itself, summed back to its size.

TODO: Return the gradient of `a` and the gradient of `b`.

APPROACH:
1. `∂(a + b)/∂a = 1` and `∂(a + b)/∂b = 1`: each gets `Δ`
2. Sum each back to its input's size: `unbroadcast(Δ, a)`, `unbroadcast(Δ, b)`

EXAMPLE:
```julia
julia> y, pullback = rrule(add, Float32[1 2; 3 4], Float32[10, 20]);

julia> pullback(ones(Float32, 2, 2))
(Float32[1.0 1.0; 1.0 1.0], Float32[2.0, 2.0])
```
"""
function rrule(::typeof(add), a, b)
	y = add(a, b)
	function add_pullback(Δ)
		return unbroadcast(Δ, a), unbroadcast(Δ, b)
	end
	return y, add_pullback
end

"""
    rrule(::typeof(subtract), a, b)

The rule of `subtract`: `y = a - b`; `a` gets `Δ`, `b` gets `-Δ`, each summed back to its size.

TODO: Return the gradient of `a` and the gradient of `b`.

HINT: `multiply(Δ, -1)` is `-Δ`; the minus sign is the whole difference from `add`.
"""
function rrule(::typeof(subtract), a, b)
	y = subtract(a, b)
	function subtract_pullback(Δ)
		return unbroadcast(Δ, a), unbroadcast(multiply(Δ, -1), b)
	end
	return y, subtract_pullback
end

"""
    rrule(::typeof(multiply), a, b)

The rule of `multiply`: `y = a ⊙ b`; each input's gradient is `Δ` times the *other* input, summed back to its size.

TODO: Return the gradient of `a` and the gradient of `b`.

APPROACH:
1. `∂(a ⊙ b)/∂a = b`: `unbroadcast(multiply(Δ, b), a)`
2. `∂(a ⊙ b)/∂b = a`: `unbroadcast(multiply(Δ, a), b)`

EXAMPLE:
```julia
julia> y, pullback = rrule(multiply, Float32[2, 3], Float32[4, 5]);

julia> pullback(Float32[1, 1])
(Float32[4.0, 5.0], Float32[2.0, 3.0])
```
"""
function rrule(::typeof(multiply), a, b)
	y = multiply(a, b)
	function multiply_pullback(Δ)
		return unbroadcast(multiply(Δ, b), a), unbroadcast(multiply(Δ, a), b)
	end
	return y, multiply_pullback
end

"""
    rrule(::typeof(divide), a, b)

The rule of `divide`: `y = a / b`; `a` gets `Δ / b`, `b` gets `-Δ ⊙ a / b²`, each summed back to its size.

TODO: Return the gradient of `a` and the gradient of `b`.

APPROACH:
1. `∂(a / b)/∂a = 1 / b`: `unbroadcast(divide(Δ, b), a)`
2. `∂(a / b)/∂b = -a / b²`: `Δ` times `divide(multiply(a, -1), multiply(b, b))`, summed back to the size of `b`

EXAMPLE:
```julia
julia> y, pullback = rrule(divide, Float32[8, 12], Float32[2, 3]);

julia> pullback(Float32[1, 1])
(Float32[0.5, 0.33333334], Float32[-2.0, -1.3333334])
```
"""
function rrule(::typeof(divide), a, b)
	y = divide(a, b)
	function divide_pullback(Δ)
		Δa = unbroadcast(divide(Δ, b), a)
		Δb = unbroadcast(multiply(Δ, divide(multiply(a, -1), multiply(b, b))), b)
		return Δa, Δb
	end
	return y, divide_pullback
end

"""
    rrule(::typeof(matmul), a, b)

The rule of `matmul`: `Ā = Ȳ Bᵀ` and `B̄ = Aᵀ Ȳ`, for two vectors, a matrix and a vector, two matrices or two
batches of matrices.

TODO: Return the gradient of `a` and the gradient of `b`.

APPROACH:
1. Two vectors: `Δ` is a 0-dimensional array; `Δ[]` is its number: `multiply(Δ[], b)`, `multiply(Δ[], a)`
2. A matrix and a vector `b` of length `k`: `Ā = matmul(reshape(Δ, :, 1), reshape(b, 1, :))`, the outer product,
   and `B̄ = matmul(transpose_dims(a), Δ)`
3. Otherwise: `matmul(Δ, transpose_dims(b))` and `matmul(transpose_dims(a), Δ)`

EXAMPLE:
```julia
julia> y, pullback = rrule(matmul, Float32[1 2], Float32[3; 4;;]);

julia> pullback(ones(Float32, 1, 1))
(Float32[3.0 4.0], Float32[1.0; 2.0;;])
```

HINT: Check the sizes: `Ā` has the size of `a`, `B̄` the size of `b`.
"""
function rrule(::typeof(matmul), a, b)
	y = matmul(a, b)
	function matmul_pullback(Δ)
		if ndims(a) == 1
			return multiply(Δ[], b), multiply(Δ[], a)
		elseif ndims(b) == 1
			return matmul(reshape(Δ, :, 1), reshape(b, 1, :)), matmul(transpose_dims(a), Δ)
		else
			return matmul(Δ, transpose_dims(b)), matmul(transpose_dims(a), Δ)
		end
	end
	return y, matmul_pullback
end

"""
    rrule(::typeof(permute), a, order)

The rule of `permute`: the gradient permuted back by the inverse permutation; `order` gets `nothing`.

TODO: Return the gradient of `a` and `nothing`.

HINT: `invperm(collect(order))` is the inverse permutation.
"""
function rrule(::typeof(permute), a, order)
	y = permute(a, order)
	function permute_pullback(Δ)
		return permute(Δ, invperm(collect(order))), nothing
	end
	return y, permute_pullback
end

"""
    rrule(::typeof(transpose_dims), a, d1 = 1, d2 = 2)

The rule of `transpose_dims`: the gradient with the same two dimensions swapped back; `d1` and `d2` get `nothing`.

TODO: Return the gradient of `a`, then `nothing` twice.
"""
function rrule(::typeof(transpose_dims), a, d1 = 1, d2 = 2)
	y = transpose_dims(a, d1, d2)
	function transpose_pullback(Δ)
		return transpose_dims(Δ, d1, d2), nothing, nothing
	end
	return y, transpose_pullback
end

"""
    rrule(::typeof(reshape_to), a, dims...)

The rule of `reshape_to`: the gradient reshaped back to the size of `a`; each of `dims` gets `nothing`.

TODO: Return the gradient of `a`, then `nothing` for each of `dims`.

HINT: `map(_ -> nothing, dims)...` gives one `nothing` for each.
"""
function rrule(::typeof(reshape_to), a, dims...)
	y = reshape_to(a, dims...)
	function reshape_pullback(Δ)
		return reshape(Δ, size(a)), map(_ -> nothing, dims)...
	end
	return y, reshape_pullback
end

"""
    rrule(::typeof(getindex), x, I...)

The rule of indexing, `x[I...]`: an array of zeros of the size of `x`, with the gradient added at each position
chosen; each index gets `nothing`.

TODO: Scatter the gradient back into the positions `I` chose, adding where a position was chosen twice.

APPROACH:
1. `Δx = zeros(Float32, size(x))`
2. `positions = LinearIndices(x)[I...]`: the position in `x` of each element of the result, a number for one element
3. For each `(p, d)` in `zip(positions, Δ)`: `Δx[p] += d`
4. Return `Δx`, then `nothing` for each index

EXAMPLE:
```julia
julia> y, pullback = rrule(getindex, Float32[1, 2, 3, 4], [2, 2, 4]);

julia> first(pullback(Float32[10, 20, 30]))
4-element Vector{Float32}:
  0.0
 30.0
  0.0
 30.0
```

HINT: `zip` of a number and a number gives one pair, so one element chosen needs no case of its own.
"""
function rrule(::typeof(getindex), x::AbstractArray, I...)
	y = x[I...]
	function getindex_pullback(Δ)
		Δx = zeros(Float32, size(x))
		positions = LinearIndices(x)[I...]
		for (p, d) in zip(positions, Δ)
			Δx[p] += d
		end
		return Δx, map(_ -> nothing, I)...
	end
	return y, getindex_pullback
end

"""
    rrule(::typeof(copy), x)

The rule of `copy`: the gradient passes through unchanged.

TODO: Return a tuple with `Δ`.
"""
function rrule(::typeof(copy), x)
	y = copy(x)
	function copy_pullback(Δ)
		return (Δ,)
	end
	return y, copy_pullback
end

"""
    rrule(::typeof(masked_fill), a, mask, value)

The rule of `masked_fill`: the gradient, with 0 where `mask` is `true`; `mask` and `value` get `nothing`.

TODO: Return the gradient of `a`, then `nothing` twice.

HINT: `masked_fill(Δ, mask, 0)` is the gradient with the masked positions set to 0.
"""
function rrule(::typeof(masked_fill), a, mask, value)
	y = masked_fill(a, mask, value)
	function masked_fill_pullback(Δ)
		return masked_fill(Δ, mask, 0), nothing, nothing
	end
	return y, masked_fill_pullback
end

"""
    rrule(::typeof(sum_along), a; dims = nothing)

The rule of `sum_along`: every element of `a` gets the gradient of the sum it took part in.

TODO: Return a tuple with `Δ` broadcast back to the size of `a`.

HINT: `multiply(ones(Float32, size(a)), Δ)`, whether `Δ` is a number or an array with size 1 along `dims`.
"""
function rrule(::typeof(sum_along), a; dims = nothing)
	y = sum_along(a; dims)
	function sum_pullback(Δ)
		return (multiply(ones(Float32, size(a)), Δ),)
	end
	return y, sum_pullback
end

"""
    rrule(::typeof(mean_along), a; dims = nothing)

The rule of `mean_along`: every element gets the gradient of its mean, divided by the number of elements averaged.

TODO: Return a tuple with `Δ` broadcast back to the size of `a`, divided by the count.

APPROACH:
1. The count: `length(a)` without `dims`, else the product of `size(a, d)` for each `d` in `Tuple(dims)`
2. `divide(multiply(ones(Float32, size(a)), Δ), count)`
"""
function rrule(::typeof(mean_along), a; dims = nothing)
	y = mean_along(a; dims)
	function mean_pullback(Δ)
		count = dims === nothing ? length(a) : prod(size(a, d) for d in Tuple(dims))
		return (divide(multiply(ones(Float32, size(a)), Δ), count),)
	end
	return y, mean_pullback
end

"""
    rrule(::typeof(max_along), a; dims = nothing)

The rule of `max_along`: the gradient goes to the largest elements, shared equally among ties, and 0 to the rest.

TODO: Return a tuple with the gradient of `a`.

APPROACH:
1. `winners = elementwise((v, top) -> v == top ? 1 : 0, a, m)`: 1 where `a` equals its maximum `m`
2. `ties = sum_along(winners; dims)`: how many share each maximum
3. `multiply(winners, divide(Δ, ties))`

EXAMPLE:
```julia
julia> y, pullback = rrule(max_along, Float32[1 5; 4 2]; dims = 1);

julia> first(pullback(Float32[10 20]))
2×2 Matrix{Float32}:
  0.0  20.0
 10.0   0.0
```
"""
function rrule(::typeof(max_along), a; dims = nothing)
	m = max_along(a; dims)
	function max_pullback(Δ)
		winners = elementwise((v, top) -> v == top ? 1 : 0, a, m)
		ties = sum_along(winners; dims)
		return (multiply(winners, divide(Δ, ties)),)
	end
	return m, max_pullback
end

"""
    rrule(::typeof(relu), x)

The rule of `relu`: the gradient where `x > 0`, 0 elsewhere.

TODO: Return a tuple with the gradient of `x`.

HINT: `elementwise((d, v) -> v > 0 ? d : 0, Δ, x)`.
"""
function rrule(::typeof(relu), x)
	y = relu(x)
	function relu_pullback(Δ)
		return (elementwise((d, v) -> v > 0 ? d : 0, Δ, x),)
	end
	return y, relu_pullback
end

"""
    rrule(::typeof(sigmoid), x)

The rule of `sigmoid`: `Δ ⊙ s(1 - s)`, from the output `s`.

TODO: Return a tuple with the gradient of `x`, from the output `y`.

HINT: `multiply(Δ, map(s -> s * (1 - s), y))`.
"""
function rrule(::typeof(sigmoid), x)
	y = sigmoid(x)
	function sigmoid_pullback(Δ)
		return (multiply(Δ, map(s -> s * (1 - s), y)),)
	end
	return y, sigmoid_pullback
end

"""
    rrule(::typeof(tanh_activation), x)

The rule of `tanh_activation`: `Δ ⊙ (1 - t²)`, from the output `t`.

TODO: Return a tuple with the gradient of `x`, from the output `y`.
"""
function rrule(::typeof(tanh_activation), x)
	y = tanh_activation(x)
	function tanh_pullback(Δ)
		return (multiply(Δ, map(t -> 1 - t^2, y)),)
	end
	return y, tanh_pullback
end

"""
    rrule(::typeof(gelu), x)

The rule of `gelu`, `x σ(1.702x)`: `Δ ⊙ (s + 1.702 x s(1 - s))` with `s = σ(1.702x)`, and `s` alone where `x` is
infinite.

TODO: Return a tuple with the gradient of `x`.

APPROACH:
1. The derivative of one element `v`: `s = sigmoid(1.702f0 * v)`, then `isinf(v) ? s : s + 1.702f0 * v * s * (1 - s)`
2. `multiply(Δ, map(derivative, x))`
"""
function rrule(::typeof(gelu), x)
	y = gelu(x)
	function gelu_pullback(Δ)
		function derivative(v)
			s = sigmoid(1.702f0 * v)
			return isinf(v) ? s : s + 1.702f0 * v * s * (1 - s)
		end
		return (multiply(Δ, map(derivative, x)),)
	end
	return y, gelu_pullback
end

"""
    rrule(::typeof(softmax), x; dims = 1)

The rule of `softmax`: `y ⊙ (Δ - Σ(Δ ⊙ y))`, the sum along `dims`, from the output `y`.

TODO: Return a tuple with the gradient of `x`.

APPROACH:
1. `sum_along(multiply(Δ, y); dims)`: the sum, kept with size 1 along `dims`
2. `multiply(y, subtract(Δ, that sum))`
"""
function rrule(::typeof(softmax), x; dims = 1)
	y = softmax(x; dims)
	function softmax_pullback(Δ)
		return (multiply(y, subtract(Δ, sum_along(multiply(Δ, y); dims))),)
	end
	return y, softmax_pullback
end

"""
    rrule(::typeof(mse_loss), predictions, targets)

The rule of `mse_loss`: `2Δ(p - t)/N` for the predictions, its opposite for the targets.

TODO: Return the gradient of the predictions and the gradient of the targets.

APPROACH:
1. `g = multiply(subtract(predictions, targets), 2 * Δ / length(predictions))`
2. Return `g` and `multiply(g, -1)`

EXAMPLE:
```julia
julia> y, pullback = rrule(mse_loss, Float32[2, 3], Float32[1, 2]);

julia> pullback(1.0f0)
(Float32[1.0, 1.0], Float32[-1.0, -1.0])
```
"""
function rrule(::typeof(mse_loss), predictions, targets)
	loss = mse_loss(predictions, targets)
	function mse_pullback(Δ)
		g = multiply(subtract(predictions, targets), 2 * Δ / length(predictions))
		return g, multiply(g, -1)
	end
	return loss, mse_pullback
end

"""
    rrule(::typeof(binary_cross_entropy_loss), predictions, targets)

The rule of `binary_cross_entropy_loss`: `Δ(p - t) / (p(1 - p)N)` with `p` clamped as Module 04 clamps it, and 0 for
a prediction outside the clamp; `Δ(log(1 - p) - log p)/N` for the targets.

TODO: Return the gradient of the predictions and the gradient of the targets.

APPROACH:
1. `scale = Δ / length(predictions)` and `clamped(p) = clamp(p, BCE_EPSILON, 1 - BCE_EPSILON)`
2. The predictions: for each pair `(p, t)`, `scale * (q - t) / (q * (1 - q))` with `q = clamped(p)` if
   `BCE_EPSILON <= p <= 1 - BCE_EPSILON`, else 0: `map((p, t) -> ..., predictions, targets)`
3. The targets: `scale * (log(1 - q) - log(q))` for each `p`

HINT: `map` of two arrays of one size goes through them in pairs.
"""
function rrule(::typeof(binary_cross_entropy_loss), predictions, targets)
	loss = binary_cross_entropy_loss(predictions, targets)
	function bce_pullback(Δ)
		scale = Δ / length(predictions)
		clamped(p) = clamp(p, BCE_EPSILON, 1 - BCE_EPSILON)
		inside(p) = BCE_EPSILON <= p <= 1 - BCE_EPSILON
		Δp = map((p, t) -> inside(p) ? scale * (clamped(p) - t) / (clamped(p) * (1 - clamped(p))) : zero(scale),
			predictions, targets)
		Δt = map(p -> scale * (log(1 - clamped(p)) - log(clamped(p))), predictions)
		return Δp, Δt
	end
	return loss, bce_pullback
end

"""
    one_hot(targets, n_classes)

The classes `targets`, from 1 to `n_classes`, as a `Float32` matrix `(n_classes, length(targets))`: a column for each
sample, 1 in the row of its class, 0 elsewhere. One class, a number, gives one column.

TODO: Build the matrix.

APPROACH:
1. `encoded = zeros(Float32, n_classes, length(targets))`
2. For each `(b, t)` in `enumerate(targets)`: `encoded[t, b] = 1`
3. Return `encoded`

EXAMPLE:
```julia
julia> one_hot([1, 3, 2], 3)
3×3 Matrix{Float32}:
 1.0  0.0  0.0
 0.0  0.0  1.0
 0.0  1.0  0.0
```
"""
function one_hot(targets, n_classes::Integer)
	encoded = zeros(Float32, n_classes, length(targets))
	for (b, t) in enumerate(targets)
		encoded[t, b] = 1
	end
	return encoded
end

"""
    rrule(::typeof(cross_entropy_loss), logits, targets)

The rule of `cross_entropy_loss`: `Δ (softmax(logits) - onehot(targets)) / B` for the logits, `nothing` for the
targets.

TODO: Return the gradient of the logits and `nothing`.

APPROACH:
1. `probabilities = softmax(logits; dims = 1)`
2. `targets_hot = reshape(one_hot(targets, size(logits, 1)), size(logits))`: the reshape lets logits of one sample, a
   vector, take one column
3. `multiply(subtract(probabilities, targets_hot), Δ / size(logits, 2))`

EXAMPLE:
```julia
julia> y, pullback = rrule(cross_entropy_loss, Float32[2.0; 1.0; 0.1;;], [1]);

julia> first(pullback(1.0f0))
3×1 Matrix{Float32}:
 -0.34099707
  0.24243298
  0.09856409
```

HINT: `size(v, 2)` of a vector is 1.
"""
function rrule(::typeof(cross_entropy_loss), logits, targets)
	loss = cross_entropy_loss(logits, targets)
	function cross_entropy_pullback(Δ)
		probabilities = softmax(logits; dims = 1)
		targets_hot = reshape(one_hot(targets, size(logits, 1)), size(logits))
		return multiply(subtract(probabilities, targets_hot), Δ / size(logits, 2)), nothing
	end
	return loss, cross_entropy_pullback
end

"""
    rrule(::typeof(log_softmax), x; dims = 1)

The rule of `log_softmax`: `Δ - exp(y) ⊙ Σ Δ`, the sum along `dims`, from the output `y`.

TODO: Return a tuple with the gradient of `x`.

HINT: `map(exp, y)` is the softmax; `sum_along(Δ; dims)` the sum, kept with size 1.
"""
function rrule(::typeof(log_softmax), x; dims = 1)
	y = log_softmax(x; dims)
	function log_softmax_pullback(Δ)
		return (subtract(Δ, multiply(map(exp, y), sum_along(Δ; dims))),)
	end
	return y, log_softmax_pullback
end

"""
    Variable(value)

A value, an array or a number, whose gradient the engine computes: a leaf, made by you. Each function given a
`Variable` returns one too, which remembers the function, the arguments and the pullback that made it; `grad` holds
the gradient once `backward!` has run.
"""
mutable struct Variable{T}
	value::T
	grad::Any
	op::Any
	parents::Tuple
	pullback::Any
	released::Bool
end

Variable(value) = Variable(value, nothing, nothing, (), nothing, false)

"""
    value(x)

The array or the number a `Variable` holds; `x` itself for anything else.
"""
value(x::Variable) = x.value
value(x) = x

Base.size(x::Variable, d...) = size(x.value, d...)
Base.ndims(x::Variable) = ndims(x.value)
Base.length(x::Variable) = length(x.value)
Base.eltype(x::Variable) = eltype(x.value)
Base.lastindex(x::Variable, d...) = lastindex(x.value, d...)
Base.axes(x::Variable, d...) = axes(x.value, d...)

function Base.show(io::IO, x::Variable)
	print(io, "Variable(", x.value isa AbstractArray ? summary(x.value) : x.value)
	x.op === nothing || print(io, ", from ", nameof(x.op))
	x.grad === nothing || print(io, ", with its gradient")
	print(io, ")")
end

"""
    record(f, args...; kwargs...)

Run `f` through its rule on the plain values of `args`, and return the result as a `Variable` that remembers `f`, the
arguments and the pullback.
"""
function record(f, args...; kwargs...)
	y, pullback = rrule(f, map(value, args)...; kwargs...)
	return Variable(y, nothing, f, args, pullback, false)
end

# The method of each function for a Variable: it records itself
for f in (:add, :subtract, :multiply, :divide, :matmul, :mse_loss, :binary_cross_entropy_loss)
	@eval begin
		$f(a::Variable, b::Variable) = record($f, a, b)
		$f(a::Variable, b) = record($f, a, b)
		$f(a, b::Variable) = record($f, a, b)
	end
end
for f in (:relu, :sigmoid, :tanh_activation, :gelu)
	@eval $f(x::Variable) = record($f, x)
end
softmax(x::Variable; dims = 1) = record(softmax, x; dims)
log_softmax(x::Variable; dims = 1) = record(log_softmax, x; dims)
sum_along(a::Variable; dims = nothing) = record(sum_along, a; dims)
mean_along(a::Variable; dims = nothing) = record(mean_along, a; dims)
max_along(a::Variable; dims = nothing) = record(max_along, a; dims)
cross_entropy_loss(logits::Variable, targets) = record(cross_entropy_loss, logits, targets)
permute(a::Variable, order) = record(permute, a, order)
transpose_dims(a::Variable, d1::Integer = 1, d2::Integer = 2) = record(transpose_dims, a, d1, d2)
reshape_to(a::Variable, dims...) = record(reshape_to, a, dims...)
masked_fill(a::Variable, mask, value) = record(masked_fill, a, mask, value)
Base.copy(x::Variable) = record(copy, x)
Base.getindex(x::Variable, I...) = record(getindex, x, I...)

"""
    topological_order(y)

The `Variable`s of the graph of `y`, each after every `Variable` that used it: `y` first, leaves last. Throws if the
graph was released by an earlier `backward!`.
"""
function topological_order(y::Variable)
	order = Variable[]
	seen = IdDict{Variable, Bool}()
	stack = Tuple{Variable, Bool}[(y, false)]   # a stack, not recursion: thousands of operations deep is fine
	while !isempty(stack)
		node, expanded = pop!(stack)
		if expanded
			push!(order, node)                   # after all its parents: the post-order
			continue
		end
		haskey(seen, node) && continue
		node.released && throw(ArgumentError(
			"backward! through a graph that was released\n" *
			"  ❌ An earlier backward! freed the record of how this value was made\n" *
			"  💡 The record is freed so that its memory can go\n" *
			"  🔧 Run the forward pass again, or call the first backward! with retain_graph = true"))
		seen[node] = true
		push!(stack, (node, true))
		for parent in node.parents
			parent isa Variable && push!(stack, (parent, false))
		end
	end
	return reverse!(order)
end

"""
    backward!(y, seed = nothing; retain_graph = false)

Walk the graph of `y` back from `y`, and add to the `grad` of each `Variable` the gradient with respect to it of
`y`, seeded with `seed`: 1 for a number or an array of one element, which may omit it. Unless `retain_graph`, the
graph is released afterwards. Returns `y`.
"""
function backward!(y::Variable, seed = nothing; retain_graph::Bool = false)
	if seed === nothing
		length(y.value) == 1 || throw(ArgumentError(
			"backward! of a value of size $(size(y.value)) needs a seed\n" *
			"  💡 The walk back starts from one number, the loss, whose gradient with respect to itself is 1\n" *
			"  🔧 Reduce to a loss first, or pass the gradient of the loss with respect to this value as the seed"))
		seed = y.value isa Number ? one(y.value) : ones(Float32, size(y.value))
	end
	size(seed) == size(y.value) || throw(DimensionMismatch(
		"The seed, of size $(size(seed)), must have the size of the value, $(size(y.value))"))
	order = topological_order(y)
	pending = IdDict{Variable, Any}(y => seed)   # the gradient gathered so far for each Variable
	for node in order
		Δ = get(pending, node, nothing)
		Δ === nothing && continue
		node.grad = node.grad === nothing ? Δ : node.grad .+ Δ
		node.pullback === nothing && continue    # a leaf
		for (parent, Δparent) in zip(node.parents, node.pullback(Δ))
			(parent isa Variable && Δparent !== nothing) || continue
			size(Δparent) == size(parent.value) || throw(DimensionMismatch(
				"The rule of $(nameof(node.op)) gave a gradient of size $(size(Δparent)) for an argument of size " *
				"$(size(parent.value))"))
			pending[parent] = haskey(pending, parent) ? pending[parent] .+ Δparent : Δparent
		end
	end
	if !retain_graph
		for node in order
			if node.pullback !== nothing
				node.pullback, node.parents, node.released = nothing, (), true
			end
		end
	end
	return y
end

"""
    zero_grad!(x)

Empty the gradient of the `Variable` `x`, so that the next `backward!` does not add to it. Returns `x`.
"""
function zero_grad!(x::Variable)
	x.grad = nothing
	return x
end

"""
    track(x)

`x` with each array of floating-point numbers, and each such number, wrapped in a new `Variable`, through tuples and
named tuples: the leaves of a computation.
"""
track(x::AbstractArray{<:AbstractFloat}) = Variable(x)
track(x::AbstractFloat) = Variable(x)
track(x::Union{Tuple, NamedTuple}) = map(track, x)
track(x) = x

"""The gradients of the leaves `tracked` made, in its structure: zeros for a leaf the loss did not use."""
gradients_of(x::Variable) = x.grad === nothing ? zero(x.value) : x.grad
gradients_of(x::Union{Tuple, NamedTuple}) = map(gradients_of, x)
gradients_of(x) = nothing

"""
    value_and_gradient(f, args...)

`f(args...)`, a number, and its gradient with respect to each array of floating-point numbers in `args`, in the
structure of `args`: a tuple with one entry for each argument, `nothing` for one with no such array.
"""
function value_and_gradient(f, args...)
	tracked = map(track, args)
	y = f(tracked...)
	y isa Variable || throw(ArgumentError(
		"The function did not use any array of floating-point numbers of its arguments: there is no gradient\n" *
		"  💡 Only what goes through the functions with a rule is recorded\n" *
		"  🔧 Check that the function computes its result from its arguments, with Spinther's functions"))
	backward!(y)
	return y.value, map(gradients_of, tracked)
end

"""
    gradient(f, args...)

The gradient of the number `f(args...)` with respect to each array of floating-point numbers in `args`, in the
structure of `args`: a tuple with one entry for each argument. `gradient(loss, ps)[1]` has the structure of `ps`.
"""
gradient(f, args...) = last(value_and_gradient(f, args...))
