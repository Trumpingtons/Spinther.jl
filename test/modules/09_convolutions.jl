# Written by scripts/build_course.jl from course/09_convolutions.jl: edit that file, not this one.

using Random: Xoshiro, randperm

function test_unit_output_size()
	println("🧪 Unit Test: Output Sizes...")
	@assert output_size(32, 3, 1, 1) == 32 "Same padding keeps the size"
	@assert output_size(32, 3, 1, 0) == 30 "Without padding, smaller by the kernel less 1"
	@assert output_size(32, 3, 2, 0) == 15 && output_size(32, 3, 2, 1) == 16 "A stride of 2 about halves"
	@assert output_size(28, 5, 1, 0) == 24 && output_size(14, 3, 1, 1) == 14 "Other kernels and sizes"
	println("  ✓ The table's sizes")
	@assert output_size(4, 5, 2, 0) == 0 "A kernel of 5 does not fit in 4: no output (fld, not ÷)"
	println("  ✓ No output when the kernel does not fit")
	println("✅ Output sizes work correctly!")
end

test_unit_output_size()

function test_unit_pad_spatial()
	println("🧪 Unit Test: Padding...")
	x = reshape(Float32[1 2 3; 4 5 6; 7 8 9], 3, 3, 1, 1)
	@assert pad_spatial(x, (0, 0)) === x "No padding: the input itself, not a copy"
	padded = pad_spatial(x, 1)
	@assert size(padded) == (5, 5, 1, 1) && padded[2:4, 2:4, 1, 1] == x[:, :, 1, 1] "The image in the middle"
	@assert all(iszero, padded[[1, 5], :, 1, 1]) && all(iszero, padded[:, [1, 5], 1, 1]) "Zeros all around"
	println("  ✓ A border of zeros")
	@assert size(pad_spatial(ones(Float32, 4, 4, 3, 2), (2, 2))) == (8, 8, 3, 2) "Channels and batch unchanged"
	@assert size(pad_spatial(ones(Float32, 4, 6, 1, 1), (2, 1))) == (8, 8, 1, 1) "Each dimension its own padding"
	@assert pad_spatial(x, (1, 1), -Inf32)[1, 1, 1, 1] == -Inf32 "Another value"
	println("  ✓ Height and width only, by their own amounts, with any value")
	println("✅ Padding works correctly!")
end

test_unit_pad_spatial()

function test_unit_conv2d()
	println("🧪 Unit Test: The Convolution...")
	x = reshape(Float32[1 2 3; 4 5 6; 7 8 9], 3, 3, 1, 1)
	@assert conv2d(x, reshape(Float32[1 0; 0 1], 2, 2, 1, 1))[:, :, 1, 1] == Float32[6 8; 12 14] "The windows by hand"
	y = conv2d(x, cat(ones(Float32, 2, 2, 1, 1), fill(2.0f0, 2, 2, 1, 1); dims = 4))
	@assert y[:, :, 1, 1] == Float32[12 16; 24 28] && y[:, :, 2, 1] == 2 .* y[:, :, 1, 1] "One output channel per filter"
	foundations = reshape(Float32[1 2 3 4; 5 6 7 8; 9 0 1 2], 3, 4, 1, 1)
	@assert conv2d(foundations, reshape(Float32[1 0; 0 1], 2, 2, 1, 1))[:, :, 1, 1] == Float32[7 9 11; 5 7 9] "📐's example"
	println("  ✓ The windows by hand")
	rng = Xoshiro(1)
	@assert size(conv2d(randn(rng, Float32, 32, 32, 3, 2), randn(rng, Float32, 3, 3, 3, 16))) == (30, 30, 16, 2)
	@assert size(conv2d(randn(rng, Float32, 28, 28, 3, 1), randn(rng, Float32, 3, 3, 3, 8); padding = 1)) == (28, 28, 8, 1)
	@assert size(conv2d(randn(rng, Float32, 16, 16, 1, 1), randn(rng, Float32, 3, 3, 1, 4); stride = 2)) == (7, 7, 4, 1)
	println("  ✓ Sizes with padding and stride")
	x, w = randn(rng, Float32, 7, 6, 2, 2), randn(rng, Float32, 3, 3, 2, 3)
	y = conv2d(x, w; stride = 2, padding = 1)
	padded = zeros(Float32, 9, 8, 2, 2)
	padded[2:8, 2:7, :, :] .= x
	reference = [sum(padded[(2i - 1):(2i + 1), (2j - 1):(2j + 1), :, b] .* w[:, :, :, o]) for i in 1:4, j in 1:3, o in 1:3, b in 1:2]
	@assert size(y) == (4, 3, 3, 2) && isapprox(y, reference; rtol = 1.0f-5) "Every window of every filter and sample"
	println("  ✓ Padded, strided, rectangular, several channels: the formula")
	@assert try conv2d(randn(Float32, 5, 5, 3, 1), w); false catch error; error isa DimensionMismatch end
	@assert try conv2d(randn(Float32, 5, 5, 2), w); false catch error; error isa ArgumentError end
	println("  ✓ A wrong number of channels or dimensions refused")
	println("✅ The convolution works correctly!")
end

test_unit_conv2d()

"""The gradient of the number `f(x)` with respect to each element of `x`, by central differences of step `ε`."""
function numerical_gradient(f, x::AbstractArray; ε = 1.0f-2)
	g = zeros(Float32, size(x))
	for i in eachindex(x)
		up, down = copy(x), copy(x)
		up[i] += ε
		down[i] -= ε
		g[i] = (f(up) - f(down)) / (2ε)
	end
	return g
end

function test_unit_conv2d_backward()
	println("🧪 Unit Test: The Convolution's Gradients...")
	rng = Xoshiro(2)
	x, w = randn(rng, Float32, 5, 4, 2, 2), randn(rng, Float32, 3, 3, 2, 3)
	upstream = randn(rng, Float32, 3, 2, 3, 2)
	loss(x, w) = sum(upstream .* conv2d(x, w; stride = 2, padding = 1))
	y, pullback = rrule(conv2d, x, w; stride = 2, padding = 1)
	Δx, Δw = pullback(upstream)
	@assert size(y) == size(upstream) && size(Δx) == size(x) && size(Δw) == size(w) "Gradients of the inputs' sizes"
	@assert isapprox(Δx, numerical_gradient(v -> loss(v, w), x); rtol = 1.0f-2, atol = 1.0f-2) "The input's gradient"
	@assert isapprox(Δw, numerical_gradient(v -> loss(x, v), w); rtol = 1.0f-2, atol = 1.0f-2) "The filters' gradient"
	println("  ✓ The rule matches finite differences")
	_, (gx, gw) = value_and_gradient((x, w) -> sum_along(conv2d(x, w)), x, w)
	_, pullback = rrule(conv2d, x, w)
	@assert (gx, gw) == pullback(ones(Float32, 3, 2, 3, 2)) "Through Module 06's engine"
	println("  ✓ Recorded and walked back by the engine")
	println("✅ The convolution's gradients work correctly!")
end

test_unit_conv2d_backward()

function test_unit_conv2d_layer()
	println("🧪 Unit Test: The Conv2d Layer...")
	layer = Conv2d((3, 3), 3 => 16, relu; padding = 1)
	ps, st = setup(Xoshiro(3), layer)
	@assert size(ps.weight) == (3, 3, 3, 16) && ps.bias == zeros(Float32, 16) "Filters, and a bias of zeros"
	large = Conv2d(3, 64 => 128)
	weights = first(setup(Xoshiro(4), large)).weight
	@assert isapprox(sqrt(sum(abs2, weights) / length(weights)), sqrt(2 / 576); rtol = 0.02) "He's scale"
	@assert parameter_count(large) == 73_856 == sum(length, parameter_arrays(first(setup(Xoshiro(4), large)))) "Counted"
	no_bias = Conv2d(5, 3 => 16; bias = false)
	@assert keys(first(setup(Xoshiro(5), no_bias))) == (:weight,) && parameter_count(no_bias) == 1_200 "Without a bias"
	println("  ✓ Parameters: sizes, scale and count")
	ps = (weight = ps.weight, bias = randn(Xoshiro(6), Float32, 16))
	x = randn(Xoshiro(7), Float32, 8, 8, 3, 2)
	y, state = layer(x, ps, st)
	expected = map(v -> max(v, 0.0f0), conv2d(x, ps.weight; padding = 1) .+ reshape(ps.bias, 1, 1, :))
	@assert size(y) == (8, 8, 16, 2) && y ≈ expected && state === st "relu(conv2d(x, W) .+ b)"
	println("  ✓ The forward pass")
	linear = Conv2d((3, 3), 3 => 16; padding = 1)
	_, (grads,) = value_and_gradient(p -> sum_along(first(linear(x, p, st))), ps)
	@assert grads.bias == fill(Float32(8 * 8 * 2), 16) && size(grads.weight) == (3, 3, 3, 16) "∂ sum / ∂ b = H·W·N"
	println("  ✓ Gradients reach the filters and the bias")
	@assert try layer(randn(Float32, 8, 8, 4, 1), ps, st); false catch error; error isa DimensionMismatch end
	println("  ✓ The wrong number of channels refused")
	println("✅ The Conv2d layer works correctly!")
end

test_unit_conv2d_layer()

function test_unit_maxpool2d()
	println("🧪 Unit Test: Max Pooling...")
	x = reshape(Float32[1 2 3 4; 5 6 7 8; 9 10 11 12; 13 14 15 16], 4, 4, 1, 1)
	@assert maxpool2d(x, 2)[:, :, 1, 1] == Float32[6 8; 14 16] "The maxima by hand"
	@assert maxpool2d(reshape(Float32[-5 -1; -3 -2], 2, 2, 1, 1), 2)[1] == -1 "Negative values"
	foundations = reshape(Float32[1 3 2 4; 5 6 7 8; 2 9 1 3; 0 1 9 3], 4, 4, 1, 1)
	@assert maxpool2d(foundations, 2)[:, :, 1, 1] == Float32[6 8; 9 9] "📐's example"
	println("  ✓ The maxima by hand")
	rng = Xoshiro(8)
	@assert size(maxpool2d(randn(rng, Float32, 8, 8, 3, 2), 2)) == (4, 4, 3, 2) "Halved"
	@assert size(maxpool2d(randn(rng, Float32, 16, 8, 1, 1), (2, 2))) == (8, 4, 1, 1) "Not square"
	@assert size(maxpool2d(randn(rng, Float32, 5, 5, 1, 1), 3; stride = 1)) == (3, 3, 1, 1) "Overlapping windows"
	@assert all(==(-2.0f0), maxpool2d(fill(-2.0f0, 4, 4, 1, 1), 3; stride = 1, padding = 1)) "The padding never wins"
	@assert try MaxPool2d(2; padding = 2); false catch error; error isa ArgumentError end
	println("  ✓ Sizes, overlap and padding")
	pool = MaxPool2d(2)
	ps, st = setup(Xoshiro(9), pool)
	@assert ps == NamedTuple() && parameter_count(pool) == 0 && first(pool(x, ps, st)) == maxpool2d(x, 2) "The layer"
	println("  ✓ The layer, without parameters")
	println("✅ Max pooling works correctly!")
end

test_unit_maxpool2d()

function test_unit_avgpool2d()
	println("🧪 Unit Test: Average Pooling...")
	x = reshape(Float32[1 2 3 4; 5 6 7 8; 9 10 11 12; 13 14 15 16], 4, 4, 1, 1)
	@assert avgpool2d(x, 2)[:, :, 1, 1] == Float32[3.5 5.5; 11.5 13.5] "The means by hand"
	foundations = reshape(Float32[1 3 2 4; 5 6 7 8; 2 9 1 3; 0 1 9 3], 4, 4, 1, 1)
	@assert avgpool2d(foundations, 2)[:, :, 1, 1] == Float32[3.75 5.25; 3.0 4.0] "📐's example"
	random = randn(Xoshiro(10), Float32, 6, 6, 2, 2)
	@assert all(avgpool2d(random, 3; stride = 1) .<= maxpool2d(random, 3; stride = 1)) "Never above the maximum"
	println("  ✓ The means by hand")
	@assert avgpool2d(ones(Float32, 2, 2, 1, 1), 2; padding = 1)[:, :, 1, 1] == fill(0.25f0, 2, 2) "Padding counts"
	@assert size(avgpool2d(randn(Float32, 16, 16, 16, 2), 2)) == (8, 8, 16, 2) "Halved"
	@assert vec(avgpool2d(x, 4)) == [8.5f0] "Over the whole map: its mean"
	pool = AvgPool2d(2)
	@assert first(pool(x, NamedTuple(), NamedTuple())) == avgpool2d(x, 2) && parameter_count(pool) == 0 "The layer"
	println("  ✓ Padding, a whole map, and the layer")
	println("✅ Average pooling works correctly!")
end

test_unit_avgpool2d()

function test_unit_pooling_backward()
	println("🧪 Unit Test: Pooling's Gradients...")
	x = reshape(Float32[1 2 3 4; 5 6 7 8; 9 10 11 12; 13 14 15 16], 4, 4, 1, 1)
	_, pullback = rrule(maxpool2d, x, 2)
	Δx, Δwindow = pullback(reshape(Float32[1 2; 3 4], 2, 2, 1, 1))
	@assert Δx[:, :, 1, 1] == Float32[0 0 0 0; 0 1 0 2; 0 0 0 0; 0 3 0 4] && Δwindow === nothing "To each winner"
	peak = reshape(Float32[0 0 0; 0 9 0; 0 0 0], 3, 3, 1, 1)
	_, pullback = rrule(maxpool2d, peak, 2; stride = 1)
	@assert first(pullback(ones(Float32, 2, 2, 1, 1)))[:, :, 1, 1] == Float32[0 0 0; 0 4 0; 0 0 0] "Four windows, one winner"
	println("  ✓ Max pooling: to the winners, added where shared")
	_, pullback = rrule(avgpool2d, x, 2)
	@assert first(pullback(ones(Float32, 2, 2, 1, 1))) == fill(0.25f0, 4, 4, 1, 1) "A quarter to each"
	println("  ✓ Average pooling: shared equally")
	rng = Xoshiro(11)
	x = reshape(Float32.(randperm(rng, 100)) ./ 10, 5, 5, 2, 2)   # values 0.1 apart: no ties within ε
	for f in (maxpool2d, avgpool2d)
		y, pullback = rrule(f, x, 3; stride = 2, padding = 1)
		upstream = randn(rng, Float32, size(y))
		numeric = numerical_gradient(v -> sum(upstream .* f(v, 3; stride = 2, padding = 1)), x)
		@assert isapprox(first(pullback(upstream)), numeric; rtol = 1.0f-2, atol = 1.0f-2) "$(f): finite differences"
	end
	println("  ✓ Both against finite differences, with padding and overlap")
	println("✅ Pooling's gradients work correctly!")
end

test_unit_pooling_backward()

function test_unit_channel_statistics()
	println("🧪 Unit Test: Channel Statistics...")
	x = zeros(Float32, 2, 2, 2, 3)
	x[:, :, 1, :] .= 2
	x[:, :, 2, :] .= reshape(Float32[1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1], 2, 2, 3)
	mean, variance = channel_statistics(x)
	@assert mean ≈ [2, 0] && variance ≈ [0, 1] "Channels of 2s and of ±1"
	println("  ✓ Values by hand")
	y = randn(Xoshiro(12), Float32, 3, 4, 5, 6)
	mean, variance = channel_statistics(y)
	for c in 1:5
		values = vec(y[:, :, c, :])
		@assert mean[c] ≈ sum(values) / 72 && variance[c] ≈ sum(abs2, values .- sum(values) / 72) / 72 "Channel $c"
	end
	println("  ✓ Each channel over its positions and images")
	println("✅ Channel statistics work correctly!")
end

test_unit_channel_statistics()

function test_unit_batchnorm2d()
	println("🧪 Unit Test: The BatchNorm2d Layer...")
	bn = BatchNorm2d(8)
	ps, st = setup(Xoshiro(13), bn)
	@assert ps.scale == ones(Float32, 8) && ps.bias == zeros(Float32, 8) && parameter_count(bn) == 16 "Parameters"
	@assert st.running_mean == zeros(Float32, 8) && st.running_var == ones(Float32, 8) && st.training "State"
	println("  ✓ Parameters and state")
	x = randn(Xoshiro(14), Float32, 4, 4, 8, 32) .* 10 .+ 5
	y, trained = bn(x, ps, st)
	mean, variance = channel_statistics(y)
	@assert all(abs.(mean) .< 1.0f-4) && all(abs.(variance .- 1) .< 1.0f-3) "Each channel to mean 0, variance 1"
	batch_mean, batch_variance = channel_statistics(x)
	@assert trained.running_mean ≈ 0.1f0 .* batch_mean "The running mean, moved a tenth of the way"
	@assert trained.running_var ≈ 0.9f0 .+ 0.1f0 .* batch_variance .* (512 / 511) "The running variance, unbiased"
	@assert st.running_mean == zeros(Float32, 8) "The state passed in unchanged"
	println("  ✓ Training: normalised by the batch, the running statistics updated")
	frozen = testmode(trained)
	z, kept = bn(x, ps, frozen)
	@assert kept === frozen "Test mode keeps the state"
	@assert z ≈ (x .- reshape(trained.running_mean, 1, 1, :)) ./ sqrt.(reshape(trained.running_var, 1, 1, :) .+ 1.0f-5)
	@assert first(bn(x[:, :, :, 1:1], ps, frozen)) ≈ z[:, :, :, 1:1] "One image alone, as in its batch"
	println("  ✓ Test mode: the running statistics, read only")
	@assert try bn(randn(Float32, 4, 4, 3, 2), ps, st); false catch error; error isa DimensionMismatch end
	@assert try bn(randn(Float32, 1, 1, 8, 1), ps, st); false catch error; error isa ArgumentError end
	@assert size(first(bn(randn(Float32, 1, 1, 8, 1), ps, frozen))) == (1, 1, 8, 1) "One value in test mode"
	println("  ✓ The wrong channels refused, and one value per channel in training")
	println("✅ The BatchNorm2d layer works correctly!")
end

test_unit_batchnorm2d()

function test_unit_batchnorm_backward()
	println("🧪 Unit Test: Batch Normalisation's Gradients...")
	rng = Xoshiro(15)
	x, scale, bias = randn(rng, Float32, 2, 2, 2, 3), Float32[1.3, 0.7], Float32[0.2, -0.4]
	upstream = randn(rng, Float32, 2, 2, 2, 3)
	mean, variance = channel_statistics(x)
	_, pullback = rrule(batchnorm, x, scale, bias, mean, variance; training = true)
	Δx, Δscale, Δbias, Δmean, Δvariance = pullback(upstream)
	moving(v) = sum(upstream .* batchnorm(v, scale, bias, channel_statistics(v)...; training = true))
	@assert isapprox(Δx, numerical_gradient(moving, x); rtol = 1.0f-2, atol = 1.0f-2) "Three routes"
	@assert all(abs.(sum(Δx; dims = (1, 2, 4))) .< 1.0f-4) "Shifting a whole channel changes nothing"
	scaled(s) = sum(upstream .* batchnorm(x, s, bias, mean, variance))
	@assert isapprox(Δscale, numerical_gradient(scaled, scale); rtol = 1.0f-2, atol = 1.0f-2) "The scale"
	@assert Δbias ≈ vec(sum(upstream; dims = (1, 2, 4))) && Δmean === nothing && Δvariance === nothing "The bias"
	println("  ✓ Training: the three routes, against finite differences")
	fixed_mean, fixed_variance = Float32[0.5, -0.2], Float32[2.0, 0.5]
	_, pullback = rrule(batchnorm, x, scale, bias, fixed_mean, fixed_variance)
	fixed(v) = sum(upstream .* batchnorm(v, scale, bias, fixed_mean, fixed_variance))
	@assert isapprox(first(pullback(upstream)), numerical_gradient(fixed, x); rtol = 1.0f-2, atol = 1.0f-2) "One route"
	println("  ✓ Test mode: one route")
	bn = BatchNorm2d(3)
	ps, st = setup(Xoshiro(16), bn)
	images = randn(Xoshiro(17), Float32, 2, 2, 3, 4)
	_, (grads,) = value_and_gradient(p -> sum_along(first(bn(images, p, st))), ps)
	@assert grads.bias == fill(16.0f0, 3) && all(abs.(grads.scale) .< 1.0f-4) "∂ sum / ∂ bias = 16, ∂ sum / ∂ scale = Σ x̂ = 0"
	println("  ✓ Through the layer and the engine, to the scale and the bias")
	println("✅ Batch normalisation's gradients work correctly!")
end

test_unit_batchnorm_backward()

function test_unit_simple_cnn()
	println("🧪 Unit Test: The CNN...")
	model = simple_cnn(10)
	ps, st = setup(Xoshiro(18), model)
	@assert size(first(model(randn(Xoshiro(19), Float32, 32, 32, 3, 2), ps, st))) == (10, 2) "Ten scores per image"
	@assert parameter_count(model) == 25_578 == sum(length, parameter_arrays(ps)) "The table's 25,578 parameters"
	@assert size(first(model(randn(Xoshiro(20), Float32, 32, 32, 3, 8), ps, st))) == (10, 8) "A batch of 8"
	println("  ✓ Scores, parameters and batches")
	println("✅ The CNN works correctly!")
end

test_unit_simple_cnn()

"""
    bar_images(rng, n; columns = 1:12)

`n` images `12 × 12 × 1` of noise with a bar of 5 pixels, horizontal (label 1) or vertical (label 2), placed in the
columns `columns`; their labels; and the rightmost column of each bar.
"""
function bar_images(rng, n; columns = 1:12)
	x = 0.2f0 .* randn(rng, Float32, 12, 12, 1, n)
	labels = rand(rng, 1:2, n)
	rightmost = zeros(Int, n)
	for k in 1:n
		if labels[k] == 1
			row, left = rand(rng, 1:12), rand(rng, first(columns):(last(columns) - 4))
			x[row, left:(left + 4), 1, k] .+= 1
			rightmost[k] = left + 4
		else
			top, column = rand(rng, 1:8), rand(rng, columns)
			x[top:(top + 4), column, 1, k] .+= 1
			rightmost[k] = column
		end
	end
	return x, labels, rightmost
end

"""A CNN for `bar_images`: convolutions, batch normalisation, pooling, and global average pooling."""
bar_cnn() = Sequential(
	Conv2d((3, 3), 1 => 8; padding = 1), BatchNorm2d(8), relu, MaxPool2d(2),
	Conv2d((3, 3), 8 => 16, relu; padding = 1), AvgPool2d(6), flatten, Linear(16 => 2))

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_output_size()
	test_unit_pad_spatial()
	test_unit_conv2d()
	test_unit_conv2d_backward()
	test_unit_conv2d_layer()
	test_unit_maxpool2d()
	test_unit_avgpool2d()
	test_unit_pooling_backward()
	test_unit_channel_statistics()
	test_unit_batchnorm2d()
	test_unit_batchnorm_backward()
	test_unit_simple_cnn()
	println("Running integration scenarios...")
	model = Sequential(
		Conv2d((3, 3), 3 => 8; padding = 1), BatchNorm2d(8), relu, MaxPool2d(2),
		Conv2d((3, 3), 8 => 16; padding = 1), BatchNorm2d(16), relu, AvgPool2d(2))
	ps, st = setup(Xoshiro(40), model)
	features, trained = model(randn(Xoshiro(41), Float32, 32, 32, 3, 4), ps, st)
	@assert size(features) == (8, 8, 16, 4) "32 × 32 to 8 × 8, 16 channels"
	@assert parameter_count(model) == 224 + 16 + 1168 + 32 == sum(length, parameter_arrays(ps)) "Parameters"
	@assert trained.layer_2.running_mean != st.layer_2.running_mean "Training moved the running statistics"
	single, _ = model(randn(Xoshiro(42), Float32, 32, 32, 3, 1), ps, testmode(trained))
	@assert size(single) == (8, 8, 16, 1) "One image in test mode"
	@assert length(maxpool2d(randn(Float32, 32, 32, 32, 1), 2)) * 4 == 32 * 32 * 32 "Pooling keeps a quarter"
	println("  ✓ Convolutions, batch normalisation and pooling, in both modes")
	train = DataLoader(TensorDataset(bar_images(Xoshiro(43), 512; columns = 1:6)[1:2]...); batch_size = 32,
		shuffle = true, rng = Xoshiro(44))
	unseen = DataLoader(TensorDataset(bar_images(Xoshiro(45), 256; columns = 7:12)[1:2]...); batch_size = 128)
	model = bar_cnn()
	ps, st = setup(Xoshiro(46), model)
	trainer = Trainer(model, ps, st, Adam(0.01), cross_entropy_loss)
	for _ in 1:10
		train_epoch!(trainer, train)
	end
	_, accuracy = evaluate(trainer, unseen)
	@assert accuracy > 0.85 "Bars at new places: $accuracy"
	println("  ✓ Trained on the left half, ", round(100accuracy; digits = 1), "% right on the right half")
	println("🎉 ALL TESTS PASSED! Module 09 is complete.")
end

test_module()
