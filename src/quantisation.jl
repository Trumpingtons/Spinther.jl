# Written by scripts/build_course.jl from course/15_quantisation.jl: edit that file, not this one.

export quantisation_parameters, quantise_codes, QuantisedArray, quantise_int8, dequantise, relative_error, sqnr
export integer_matmul, QuantisedLinear, quantise, input_ranges, quantise_model

"""
    quantisation_parameters(low, high; symmetric = false) -> (scale::Float32, zero_point::Int32)

The scale and zero point that map `[low, high]`, widened to hold 0, onto the codes `-128:127` of an `Int8`: asymmetric,
or `symmetric` with the zero point at 0 and the codes `-127:127`.
"""
function quantisation_parameters(low::Real, high::Real; symmetric::Bool = false)
	(isfinite(low) && isfinite(high) && low <= high) || throw(ArgumentError(
		"a range of finite numbers, low ≤ high, is needed: got [$(low), $(high)]\n" *
		"  💡 A NaN or Inf in a tensor makes its range infinite\n" *
		"  🔧 Find where it came from before quantising"))
	# TODO: Widen the range to hold 0; the scale and zero point of each kind.
	#
	# APPROACH:
	# 1. `low, high = min(low, 0), max(high, 0)`; if `low == high` (both 0), return `(1.0f0, Int32(0))`
	# 2. Symmetric: `scale = max(-low, high) / 127`, zero point 0
	# 3. Asymmetric: `scale = (high - low) / 255`, `zero_point = round(-128 - low / scale)`, clamped to -128:127
	# 4. Return the scale as Float32, the zero point as Int32
	#
	# EXAMPLE:
	# >>> quantisation_parameters(-1, 2)
	# (0.011764706f0, -43)
	low, high = min(low, 0), max(high, 0)
	low == high && return (1.0f0, Int32(0))
	symmetric && return (Float32(max(-low, high) / 127), Int32(0))
	scale = (high - low) / 255
	return (Float32(scale), Int32(clamp(round(Int, -128 - low / scale), -128, 127)))
end

"""
    quantise_codes(x, scale, zero_point)

The `Int8` codes of `x`: `round(x / scale) + zero_point`, clamped to `-128:127`. `scale` and `zero_point` are numbers,
or vectors with one entry for each row of `x`.
"""
function quantise_codes(x::AbstractArray, scale, zero_point)
	# TODO: Divide, round, add the zero point, clamp, and convert.
	#
	# APPROACH: one broadcast: `Int8.(clamp.(round.(x ./ scale) .+ zero_point, -128, 127))`
	#
	# HINT: Round before adding the zero point, as the formula does: the zero point is an integer, so 0 lands on it
	# exactly
	return Int8.(clamp.(round.(Int32, x ./ scale) .+ zero_point, -128, 127))
end

"""
    QuantisedArray(codes, scale, zero_point)

An array stored as `Int8` codes, with `scale` and `zero_point` vectors of length 1 (one range for the array) or of
`size(codes, 1)` (one range for each row).
"""
struct QuantisedArray{N}
	codes::Array{Int8, N}
	scale::Vector{Float32}
	zero_point::Vector{Int32}
	function QuantisedArray(codes::Array{Int8, N}, scale::Vector{Float32}, zero_point::Vector{Int32}) where {N}
		length(scale) == length(zero_point) && length(scale) in (1, size(codes, 1)) || throw(DimensionMismatch(
			"$(length(scale)) scales and $(length(zero_point)) zero points for codes of size $(size(codes)): " *
			"one of each, or one for each row"))
		return new{N}(codes, scale, zero_point)
	end
end

Base.size(q::QuantisedArray) = size(q.codes)
Base.show(io::IO, q::QuantisedArray) = print(io, "QuantisedArray(", join(size(q), " × "), ", ",
	length(q.scale) == 1 ? "one range" : "a range for each of $(length(q.scale)) rows", ")")

# The walk of Module 03's parameter_arrays, and so Module 14's parameter_bytes, counts the codes, scales and zero
# points of a QuantisedArray; `nothing` marks a range not calibrated, and holds no array.
collect_arrays!(arrays, q::QuantisedArray) = push!(arrays, q.codes, q.scale, q.zero_point)
collect_arrays!(arrays, ::Nothing) = arrays

"""
    quantise_int8(x; per_row = false, symmetric = false) -> QuantisedArray

The codes of `x`, with one range for the array, or one for each row of a matrix.
"""
function quantise_int8(x::AbstractArray{<:Real}; per_row::Bool = false, symmetric::Bool = false)
	isempty(x) && throw(ArgumentError("an empty array has no range to quantise"))
	per_row && ndims(x) != 2 && throw(ArgumentError(
		"one range for each row needs a matrix, not an array of $(ndims(x)) dimensions"))
	# TODO: The ranges, their parameters, the codes.
	#
	# APPROACH:
	# 1. The ranges: `[extrema(x)]`, or `[extrema(view(x, i, :)) for i in axes(x, 1)]` for each row
	# 2. `parameters = [quantisation_parameters(low, high; symmetric) for (low, high) in ranges]`
	# 3. `scale = first.(parameters)`, `zero_point = last.(parameters)`
	# 4. `QuantisedArray(quantise_codes(x, scale, zero_point), scale, zero_point)`
	#
	# HINT: A vector of length 1 broadcasts against every row, as one of length size(x, 1) goes row by row
	ranges = per_row ? [extrema(view(x, i, :)) for i in axes(x, 1)] : [extrema(x)]
	parameters = [quantisation_parameters(low, high; symmetric) for (low, high) in ranges]
	scale, zero_point = first.(parameters), last.(parameters)
	return QuantisedArray(quantise_codes(x, scale, zero_point), scale, zero_point)
end

"""
    dequantise(q::QuantisedArray)

The Float32 values the codes stand for: `scale × (code - zero_point)`.
"""
function dequantise(q::QuantisedArray)
	# TODO: One broadcast.
	return (q.codes .- q.zero_point) .* q.scale
end

"""
    relative_error(x, x̂)

`‖x - x̂‖ / ‖x‖`, the Frobenius norms.
"""
relative_error(x, x̂) = sqrt(sum(abs2, x .- x̂) / sum(abs2, x))

"""
    sqnr(x, x̂)

The signal-to-quantisation-noise ratio in decibels: `10 log10(Σ x² / Σ (x - x̂)²)`.
"""
sqnr(x, x̂) = 10 * log10(sum(abs2, x) / sum(abs2, x .- x̂))

"""
    integer_matmul(A, a_zero, B, b_zero) -> Matrix{Int32}

`Σ_k (A[i, k] - a_zero[i]) * (B[k, j] - b_zero)` for `Int8` codes, accumulated in `Int32`; `a_zero` has one entry, or one
for each row of `A`.
"""
function integer_matmul(A::AbstractMatrix{Int8}, a_zero::AbstractVector{<:Integer}, B::AbstractMatrix{Int8},
		b_zero::Integer)
	size(A, 2) == size(B, 1) || throw(DimensionMismatch("codes of size $(size(A)) and $(size(B)) do not multiply"))
	length(a_zero) in (1, size(A, 1)) || throw(DimensionMismatch(
		"$(length(a_zero)) zero points for $(size(A, 1)) rows: one, or one for each row"))
	# TODO: Three loops, the products in Int32.
	#
	# APPROACH:
	# 1. `C = Matrix{Int32}(undef, size(A, 1), size(B, 2))`
	# 2. For each `j` and `i`: `za = Int32(a_zero[length(a_zero) == 1 ? 1 : i])`; `s = Int32(0)`;
	#    for each `k`, `s += (Int32(A[i, k]) - za) * (Int32(B[k, j]) - Int32(b_zero))`; `C[i, j] = s`
	#
	# HINT: Convert to Int32 before subtracting: Int8(-128) - Int8(1) wraps round to 127
	C = Matrix{Int32}(undef, size(A, 1), size(B, 2))
	zb = Int32(b_zero)
	for j in axes(B, 2), i in axes(A, 1)
		za = Int32(a_zero[length(a_zero) == 1 ? 1 : i])
		s = Int32(0)
		for k in axes(A, 2)
			s += (Int32(A[i, k]) - za) * (Int32(B[k, j]) - zb)
		end
		C[i, j] = s
	end
	return C
end

"""
    QuantisedLinear(in_features, out_features, activation, use_bias)

A `Linear` layer with `Int8` weights; made by `quantise(layer::Linear, ps)`. Its parameters are `(; weight, bias,
input)`: a `QuantisedArray`, a Float32 bias, and the inputs' calibrated `(; scale, zero_point)` or `nothing`.
"""
struct QuantisedLinear{F} <: Layer
	in_features::Int
	out_features::Int
	activation::F
	use_bias::Bool
end

function Base.show(io::IO, layer::QuantisedLinear)
	print(io, "QuantisedLinear(", layer.in_features, " => ", layer.out_features)
	layer.activation === identity || print(io, ", ", nameof(layer.activation))
	print(io, ")")
end

parameter_count(layer::QuantisedLinear) = layer.in_features * layer.out_features + (layer.use_bias ? layer.out_features : 0)

count_flops(layer::QuantisedLinear, input_size::Tuple) =
	count_flops(Linear(layer.in_features => layer.out_features), input_size)

"""
    quantise(layer::Linear, ps; per_row = false, input_range = nothing) -> (QuantisedLinear, parameters)

The layer with its weight in `Int8` codes, and, given the `(low, high)` range of its inputs, the parameters to turn
them into codes too.
"""
function quantise(layer::Linear, ps; per_row::Bool = false, input_range = nothing)
	# TODO: The layer, and its parameters.
	#
	# APPROACH:
	# 1. `weight = quantise_int8(ps.weight; per_row)`
	# 2. `bias = layer.use_bias ? copy(ps.bias) : Float32[]`
	# 3. `input`: `nothing` without a range; else `scale, zero_point = quantisation_parameters(input_range...)` and
	#    `(; scale = [scale], zero_point = [zero_point])`
	# 4. Return `QuantisedLinear(layer.in_features, layer.out_features, layer.activation, layer.use_bias)` and
	#    `(; weight, bias, input)`
	weight = quantise_int8(ps.weight; per_row)
	bias = layer.use_bias ? copy(ps.bias) : Float32[]
	input = if input_range === nothing
		nothing
	else
		scale, zero_point = quantisation_parameters(input_range...)
		(; scale = [scale], zero_point = [zero_point])
	end
	return QuantisedLinear(layer.in_features, layer.out_features, layer.activation, layer.use_bias),
		(; weight, bias, input)
end

function (layer::QuantisedLinear)(x, ps, st)
	(ndims(x) == 2 && size(x, 1) == layer.in_features) || throw(DimensionMismatch(
		"$(layer) expects an input of size ($(layer.in_features), batch), got $(size(x))"))
	# TODO: The product in either mode, then the bias and the activation.
	#
	# APPROACH:
	# 1. Without `ps.input`: `y = matmul(dequantise(ps.weight), x)`
	# 2. With it: `s, z = ps.input.scale[1], ps.input.zero_point[1]`; `codes = quantise_codes(x, s, z)`;
	#    `y = integer_matmul(ps.weight.codes, ps.weight.zero_point, codes, z) .* (ps.weight.scale .* s)`
	# 3. Add the bias if the layer has one; return `layer.activation(y), st`
	y = if ps.input === nothing
		matmul(dequantise(ps.weight), x)
	else
		s, z = ps.input.scale[1], ps.input.zero_point[1]
		integer_matmul(ps.weight.codes, ps.weight.zero_point, quantise_codes(x, s, z), z) .* (ps.weight.scale .* s)
	end
	if layer.use_bias
		y = y .+ ps.bias
	end
	return layer.activation(y), st
end

"""
    input_ranges(model::Sequential, ps, st, batches) -> Vector

For each layer of `model`, the `(low, high)` of the inputs it received over `batches`, if it is a `Linear` layer, and
`nothing` otherwise.
"""
function input_ranges(model::Sequential, ps, st, batches)
	# TODO: Run each batch through the layers, recording the range of each Linear layer's input.
	#
	# APPROACH:
	# 1. `ranges = Any[nothing for _ in model.layers]`
	# 2. For each `x` in `batches`, for each `(i, layer)` of `model.layers`:
	#    - if `layer isa Linear`: `low, high = extrema(x)`; widen `ranges[i]` to hold them (or set it, the first time)
	#    - `x = first(apply(layer, x, ps[i], st[i]))`
	# 3. Return `ranges`
	ranges = Any[nothing for _ in model.layers]
	for batch in batches
		x = batch
		for (i, layer) in enumerate(model.layers)
			if layer isa Linear
				low, high = extrema(x)
				ranges[i] = ranges[i] === nothing ? (low, high) : (min(ranges[i][1], low), max(ranges[i][2], high))
			end
			x = first(apply(layer, x, ps[i], st[i]))
		end
	end
	return ranges
end

"""
    quantise_model(model::Sequential, ps, st; per_row = false, calibration = nothing) -> (model, parameters)

`model` with each `Linear` layer quantised: its weights only, or, given `calibration` batches, its inputs too. The
state `st` of the original serves the new model.
"""
function quantise_model(model::Sequential, ps, st; per_row::Bool = false, calibration = nothing)
	# TODO: The ranges if there is calibration data, then each layer.
	#
	# APPROACH:
	# 1. `ranges = calibration === nothing ? fill(nothing, length(model.layers)) : input_ranges(model, ps, st, calibration)`
	# 2. For each `(i, layer)`: a `Linear` becomes `quantise(layer, ps[i]; per_row, input_range = ranges[i])`; any
	#    other layer stays, with `ps[i]`
	# 3. Return `Sequential(layers...)` and `NamedTuple{keys(ps)}(Tuple(parameters))`
	ranges = calibration === nothing ? fill(nothing, length(model.layers)) : input_ranges(model, ps, st, calibration)
	layers, parameters = Any[], Any[]
	for (i, layer) in enumerate(model.layers)
		if layer isa Linear
			qlayer, qps = quantise(layer, ps[i]; per_row, input_range = ranges[i])
			push!(layers, qlayer)
			push!(parameters, qps)
		else
			push!(layers, layer)
			push!(parameters, ps[i])
		end
	end
	return Sequential(layers...), NamedTuple{keys(ps)}(Tuple(parameters))
end
