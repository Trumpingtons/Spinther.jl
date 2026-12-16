# Written by scripts/build_course.jl from course/14_profiling.jl: edit that file, not this one.

export count_flops, arithmetic_intensity, measure_latency, measure_allocations, parameter_bytes, training_memory
export profile, profile_training, quick_profile, weight_distribution

"""
    count_flops(layer, input_size) -> (; flops, size)

The floating-point operations of a call of `layer` on an input of size `input_size`, a multiply-add counting 2 (the
multiply-adds of products and convolutions; biases, activations, softmaxes and normalisations left out), and the size
of its output.
"""
function count_flops end

count_flops(f::Function, input_size::Tuple) = (; flops = 0, size = size(f(zeros(Float32, input_size))))

function count_flops(layer::Union{MaxPool2d, AvgPool2d}, input_size::Tuple)
	H, W, C, N = input_size
	sizes = ntuple(d -> output_size(input_size[d], layer.window[d], layer.stride[d], layer.padding[d]), 2)
	return (; flops = 0, size = (sizes..., C, N))
end

count_flops(::BatchNorm2d, input_size::Tuple) = (; flops = 0, size = input_size)

"""
    count_flops(layer::Linear, input_size)

`2 × in × out` for each column of the input: `(in,)` is one column, `(in, B)` or `(in, T, B)` are `B` or `T B`.
"""
function count_flops(layer::Linear, input_size::Tuple)
	# TODO: The operations of the product, and the output's size.
	#
	# APPROACH:
	# 1. `columns = prod(input_size[2:end]; init = 1)`
	# 2. `flops = 2 * layer.in_features * layer.out_features * columns`
	# 3. The output's size: `(layer.out_features, input_size[2:end]...)`
	#
	# EXAMPLE:
	# >>> count_flops(Linear(784 => 256), (784, 32))
	# (flops = 12845056, size = (256, 32))
	columns = prod(input_size[2:end]; init = 1)
	return (; flops = 2 * layer.in_features * layer.out_features * columns,
		size = (layer.out_features, input_size[2:end]...))
end

"""
    count_flops(layer::Conv2d, input_size)

For images `(H, W, C_in, N)`: `2 × H_out × W_out × C_in × k_h × k_w × C_out × N`.
"""
function count_flops(layer::Conv2d, input_size::Tuple)
	# TODO: The output's height and width by Module 09's `output_size`, then the operations.
	#
	# APPROACH:
	# 1. `H, W, C, N = input_size`
	# 2. `H_out = output_size(H, layer.kernel[1], layer.stride[1], layer.padding[1])`, and `W_out` the same with [2]
	# 3. `flops = 2 * H_out * W_out * C * prod(layer.kernel) * layer.out_channels * N`
	# 4. The output's size: `(H_out, W_out, layer.out_channels, N)`
	#
	# EXAMPLE:
	# >>> count_flops(Conv2d((3, 3), 3 => 16; padding = 1), (32, 32, 3, 1))
	# (flops = 884736, size = (32, 32, 16, 1))
	H, W, C, N = input_size
	H_out = output_size(H, layer.kernel[1], layer.stride[1], layer.padding[1])
	W_out = output_size(W, layer.kernel[2], layer.stride[2], layer.padding[2])
	return (; flops = 2 * H_out * W_out * C * prod(layer.kernel) * layer.out_channels * N,
		size = (H_out, W_out, layer.out_channels, N))
end

"""
    count_flops(model::Sequential, input_size)

The sum over the layers of the chain, each counted on the size of the output of the one before.
"""
function count_flops(model::Sequential, input_size::Tuple)
	# TODO: Walk the layers, adding their operations and passing on the size.
	#
	# APPROACH:
	# 1. `flops, current = 0, input_size`
	# 2. For each `layer` in `model.layers`: `counted = count_flops(layer, current)`; add `counted.flops`;
	#    `current = counted.size`
	# 3. Return `(; flops, size = current)`
	flops, current = 0, input_size
	for layer in model.layers
		counted = count_flops(layer, current)
		flops += counted.flops
		current = counted.size
	end
	return (; flops, size = current)
end

count_flops(::LayerNorm, input_size::Tuple) = (; flops = 0, size = input_size)

function count_flops(layer::MultiHeadAttention, input_size::Tuple)
	D, T = input_size[1], input_size[2]
	B = prod(input_size[3:end]; init = 1)
	return (; flops = 8 * D^2 * T * B + 4 * T^2 * D * B, size = input_size)
end

count_flops(layer::MLP, input_size::Tuple) =
	(; flops = 4 * layer.dimension * layer.hidden * prod(input_size[2:end]; init = 1), size = input_size)

function count_flops(block::TransformerBlock, input_size::Tuple)
	return (; flops = count_flops(block.attention, input_size).flops + count_flops(block.mlp, input_size).flops,
		size = input_size)
end

function count_flops(model::GPT, input_size::Tuple)
	D, V = model.norm.dimension, model.embedding.token.vocabulary
	vectors = (D, input_size...)
	blocks = sum(block -> count_flops(block, vectors).flops, model.blocks)
	return (; flops = blocks + 2 * D * V * prod(input_size), size = (V, input_size...))
end

"""
    arithmetic_intensity(flops, bytes; ridge) -> (; intensity, ridge, bound)

FLOPs for each byte moved, and the bound it puts the computation under on a machine whose ridge point is `ridge`
FLOP/byte: `:memory` below the ridge, `:compute` at or above it.
"""
function arithmetic_intensity(flops::Real, bytes::Real; ridge::Real)
	bytes > 0 || throw(ArgumentError("a computation moves some bytes: got $(bytes)"))
	# TODO: The ratio, and the bound.
	#
	# EXAMPLE:
	# >>> arithmetic_intensity(1_000_000, 2_000_000; ridge = 9.6)
	# (intensity = 0.5, ridge = 9.6, bound = :memory)
	intensity = flops / bytes
	return (; intensity, ridge, bound = intensity >= ridge ? :compute : :memory)
end

"""
    measure_latency(f; warmup = 10, iterations = 100) -> (; median, minimum, maximum)

Milliseconds of a call of `f()`: `warmup` calls untimed, then `iterations` timed, and their median, minimum and maximum.
"""
function measure_latency(f; warmup::Integer = 10, iterations::Integer = 100)
	(iterations >= 1 && warmup >= 0) || throw(ArgumentError("iterations must be at least 1 and warmup at least 0"))
	# TODO: Warm up, time each call, sort, take the median.
	#
	# APPROACH:
	# 1. Call `f()` `warmup` times
	# 2. `times = Float64[]`; for each iteration, `start = time_ns()`, `f()`, `push!(times, (time_ns() - start) / 1e6)`
	# 3. `sort!(times)`; the median is `times[(n + 1) ÷ 2]` for an odd `n`, the mean of `times[n ÷ 2]` and
	#    `times[n ÷ 2 + 1]` for an even one
	# 4. Return `(; median, minimum = first(times), maximum = last(times))`
	#
	# HINT: `isodd(n)` chooses between the two medians
	for _ in 1:warmup
		f()
	end
	times = Float64[]
	for _ in 1:iterations
		start = time_ns()
		f()
		push!(times, (time_ns() - start) / 1e6)
	end
	sort!(times)
	n = length(times)
	median = isodd(n) ? times[(n + 1) ÷ 2] : (times[n ÷ 2] + times[n ÷ 2 + 1]) / 2
	return (; median, minimum = first(times), maximum = last(times))
end

"""
    parameter_bytes(ps)

The bytes of the arrays of the parameters `ps`.
"""
parameter_bytes(ps) = sum(sizeof, parameter_arrays(ps); init = 0)

"""
    measure_allocations(f)

The bytes that a call of `f()` allocates, after a first call that compiles it.
"""
function measure_allocations(f)
	f()
	return @allocated f()
end

"""
    training_memory(parameters; optimiser = :adam) -> (; weights, gradients, optimiser, total)

Bytes, in Float32, of the weights, the gradients and the optimiser's state (`:sgd`, `:momentum` or `:adam`) of a model
of `parameters` parameters; activations not included.
"""
function training_memory(parameters::Integer; optimiser::Symbol = :adam)
	optimiser in (:sgd, :momentum, :adam) || throw(ArgumentError(
		"unknown optimiser :$(optimiser): :sgd, :momentum or :adam (AdamW keeps Adam's state)"))
	# TODO: The three pools and their total.
	#
	# EXAMPLE:
	# >>> training_memory(1_000_000)
	# (weights = 4000000, gradients = 4000000, optimiser = 8000000, total = 16000000)
	weights = gradients = 4parameters
	state = optimiser == :sgd ? 0 : optimiser == :momentum ? 4parameters : 8parameters
	return (; weights, gradients, optimiser = state, total = weights + gradients + state)
end

"""
    profile(layer, ps, st, x; warmup = 3, iterations = 20)

`(; parameters, parameter_bytes, flops, latency_ms, allocated_bytes, gflops_per_second)` for a call of `layer` on `x`.
"""
function profile(layer, ps, st, x; warmup::Integer = 3, iterations::Integer = 20)
	# TODO: Count, time, measure, and divide.
	#
	# APPROACH:
	# 1. `call = () -> layer(x, ps, st)`
	# 2. `flops = count_flops(layer, size(x)).flops`
	# 3. `latency_ms = measure_latency(call; warmup, iterations).median`
	# 4. `allocated_bytes = measure_allocations(call)`
	# 5. Return the NamedTuple, with `parameters = parameter_count(layer)`, `parameter_bytes(ps)`, and
	#    `gflops_per_second = flops / (latency_ms / 1000) / 1e9`
	call = () -> layer(x, ps, st)
	flops = count_flops(layer, size(x)).flops
	latency_ms = measure_latency(call; warmup, iterations).median
	allocated_bytes = measure_allocations(call)
	return (; parameters = parameter_count(layer), parameter_bytes = parameter_bytes(ps), flops, latency_ms,
		allocated_bytes, gflops_per_second = flops / (latency_ms / 1000) / 1e9)
end

"""
    profile_training(layer, ps, st, x, loss; warmup = 2, iterations = 10)

`(; forward_ms, training_ms, time_ratio, forward_bytes, training_bytes, memory_ratio)`: a forward pass of `layer` on `x`
against a forward and backward pass, `value_and_gradient` of `loss(output)` with respect to `ps`.
"""
function profile_training(layer, ps, st, x, loss; warmup::Integer = 2, iterations::Integer = 10)
	# TODO: Time and measure both, and divide.
	#
	# APPROACH:
	# 1. `forward = () -> layer(x, ps, st)`
	# 2. `training = () -> value_and_gradient(p -> loss(first(layer(x, p, st))), ps)`
	# 3. The median time of each by `measure_latency`, the bytes of each by `measure_allocations`
	# 4. Return them with `time_ratio = training_ms / forward_ms` and `memory_ratio = training_bytes / forward_bytes`
	forward = () -> layer(x, ps, st)
	training = () -> value_and_gradient(p -> loss(first(layer(x, p, st))), ps)
	forward_ms = measure_latency(forward; warmup, iterations).median
	training_ms = measure_latency(training; warmup, iterations).median
	forward_bytes = measure_allocations(forward)
	training_bytes = measure_allocations(training)
	return (; forward_ms, training_ms, time_ratio = training_ms / forward_ms, forward_bytes, training_bytes,
		memory_ratio = training_bytes / forward_bytes)
end

"""
    quick_profile(layer, ps, st, x)

Prints the profile of a call of `layer` on `x`, and returns it.
"""
function quick_profile(layer, ps, st, x)
	p = profile(layer, ps, st, x)
	println("Profile of ", layer, " on ", size(x))
	println("  Parameters:  ", p.parameters, " (", round(p.parameter_bytes / 1e6; digits = 3), " MB)")
	println("  Operations:  ", round(p.flops / 1e6; digits = 3), " MFLOP")
	println("  Latency:     ", round(p.latency_ms; digits = 3), " ms, the median")
	println("  Allocated:   ", round(p.allocated_bytes / 1e6; digits = 3), " MB")
	println("  Rate:        ", round(p.gflops_per_second; digits = 3), " GFLOP/s")
	return p
end

"""
    weight_distribution(ps; percentiles = (10, 25, 50, 75, 90))

The magnitudes of all the parameters' numbers at the given percentiles, a `Dict`, and their count.
"""
function weight_distribution(ps; percentiles = (10, 25, 50, 75, 90))
	magnitudes = sort!(abs.(reduce(vcat, vec.(parameter_arrays(ps)))))
	at(q) = magnitudes[clamp(ceil(Int, q / 100 * length(magnitudes)), 1, length(magnitudes))]
	return (; count = length(magnitudes), percentiles = Dict(q => at(q) for q in percentiles))
end
