# Written by scripts/build_course.jl from course/02_activations.jl: edit that file, not this one.

export sigmoid, relu, tanh_activation, gelu, softmax

"""
    sigmoid(x)

The sigmoid of `x`, `1 / (1 + exp(-x))`, computed so that it never overflows: of a number, or of each element of a
tensor.

TODO: Compute the sigmoid of a number, without overflow and without losing small values.

APPROACH:
1. `z = exp(-abs(x))`: its exponent is never positive, so `z` is between 0 and 1
2. For `x >= 0` return `1 / (1 + z)`
3. For `x < 0` return `z / (1 + z)`

EXAMPLE:
```julia
julia> sigmoid(0f0)
0.5f0
julia> sigmoid(-100f0) > 0     # the formula 1 / (1 + exp(100)) gives 0
true
```

HINT: `one(x)` is 1 in the type of `x`, so a `Float32` stays a `Float32`.
"""
function sigmoid(x::Real)
	z = exp(-abs(x))
	return x >= 0 ? one(z) / (one(z) + z) : z / (one(z) + z)
end

sigmoid(x::AbstractArray) = map(sigmoid, x)

"""
    relu(x)

`max(0, x)`: of a number, or of each element of a tensor.

TODO: Return `x` when it is positive, 0 otherwise.

HINT: `zero(x)` is 0 in the type of `x`.
"""
function relu(x::Real)
	return x > 0 ? x : zero(x)
end

relu(x::AbstractArray) = map(relu, x)

"""
    tanh_activation(x)

The hyperbolic tangent of `x`, `2 sigmoid(2x) - 1`, which never overflows: of a number, or of each element of a
tensor.

TODO: Compute tanh from your sigmoid.

EXAMPLE:
```julia
julia> tanh_activation(0f0)
0.0f0
```
"""
function tanh_activation(x::Real)
	return 2 * sigmoid(2x) - one(x)
end

tanh_activation(x::AbstractArray) = map(tanh_activation, x)

"""
    gelu(x)

The GELU of `x`, `x * sigmoid(1.702x)`, with `gelu(-Inf) = 0`: of a number, or of each element of a tensor.

TODO: Compute GELU with your sigmoid.

APPROACH:
1. Return 0 for `x == -Inf`, the limit
2. Otherwise `x * sigmoid(1.702x)`, in the type of `x`

HINT: `oftype(x, 1.702)` writes the constant in the type of `x`: a `Float32` times a `Float64` would be a `Float64`.
"""
function gelu(x::Real)
	x == -Inf && return zero(x)
	return x * sigmoid(oftype(x, 1.702) * x)
end

gelu(x::AbstractArray) = map(gelu, x)

"""
    softmax(x; dims = 1)

Softmax of tensor `x` along `dims`: each slice along `dims` (each column, by default) turned into probabilities that
sum to 1, safe from overflow; a slice of only `-Inf` becomes zeros.

TODO: Compute a stable softmax with the reductions of Module 01.

APPROACH:
1. `m = max_along(x; dims)`, then replace each `-Inf32` in `m` by 0
2. `e = map(exp, subtract(x, m))`
3. `s = sum_along(e; dims)`, then replace each 0 in `s` by 1
4. Return `divide(e, s)`

EXAMPLE:
```julia
julia> softmax(Float32[1, 2, 3])
3-element Vector{Float32}:
 0.09003057
 0.24472848
 0.66524094
```
"""
function softmax(x::AbstractArray; dims = 1)
	m = map(v -> v == -Inf32 ? 0.0f0 : v, max_along(x; dims))
	e = map(exp, subtract(x, m))
	s = map(v -> iszero(v) ? 1.0f0 : v, sum_along(e; dims))
	return divide(e, s)
end
