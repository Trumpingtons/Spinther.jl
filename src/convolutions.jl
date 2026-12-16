# Written by scripts/build_course.jl from course/09_convolutions.jl: edit that file, not this one.

export check_image_batch, spatial_pair, output_size, pad_spatial
export conv2d, Conv2d, maxpool2d, MaxPool2d, avgpool2d, AvgPool2d
export channel_statistics, batchnorm, BatchNorm2d, flatten, simple_cnn

"""
    spatial_pair(n)

`n` as a pair `(height, width)`: `(n, n)` for an integer, the pair itself for a tuple of two integers.
"""
spatial_pair(n::Integer) = (Int(n), Int(n))
spatial_pair(n::Tuple{Integer, Integer}) = (Int(n[1]), Int(n[2]))

"""
    check_image_batch(x, name)

Throws an `ArgumentError` unless `x` is a batch of images, an array `(H, W, C, N)`, saying how to reshape the
commonest mistakes.
"""
function check_image_batch(x, name)
	ndims(x) == 4 && return nothing
	h, w = size(x, 1), ndims(x) >= 2 ? size(x, 2) : 1
	hint = if ndims(x) == 3
		"  💡 One dimension is missing; which one depends on what x holds\n" *
		"  🔧 One image of $(size(x, 3)) channels: reshape(x, $h, $w, $(size(x, 3)), 1); " *
		"a batch of $(size(x, 3)) grey images: reshape(x, $h, $w, 1, $(size(x, 3)))"
	elseif ndims(x) == 2
		"  💡 A matrix is one grey image, without its channel and batch dimensions\n" *
		"  🔧 One grey image: reshape(x, $h, $w, 1, 1)"
	else
		"  💡 $(name) takes (height, width, channels, batch)\n" *
		"  🔧 Reshape the input to four dimensions"
	end
	throw(ArgumentError(
		"$(name) expects a batch of images (H, W, C, N), got $(ndims(x)) dimensions: $(size(x))\n" * hint))
end

"""
    output_size(input, kernel, stride, padding)

The length, along one dimension, of the output of a convolution or a pooling: `⌊(input + 2padding - kernel) / stride⌋
+ 1`; 0 or less when the kernel does not fit in the padded input.

TODO: Apply the formula.

EXAMPLE:
```julia
julia> output_size(32, 3, 1, 1), output_size(32, 3, 1, 0), output_size(32, 3, 2, 0)
(32, 30, 15)
```

HINT: `fld(a, b)` rounds the quotient down, as Python's `//`. Julia's `÷` rounds towards zero: for a kernel of 5 on
an input of 4 with stride 2, `(4 - 5) ÷ 2 + 1` is 1, as if the kernel fitted, where `fld` gives 0.
"""
function output_size(input::Integer, kernel::Integer, stride::Integer, padding::Integer)
	return fld(input + 2padding - kernel, stride) + 1
end

"""
    pad_spatial(x, padding, value = 0)

`x` with `padding = (ph, pw)` rows of `value` above and below and `pw` columns left and right, along its first two
dimensions, the others unchanged; `x` itself when there is no padding. An integer pads both dimensions alike.

TODO: Make the padded array and copy `x` into its middle.

APPROACH:
1. For `(0, 0)`, return `x` itself: nothing to copy
2. `padded = fill(convert(eltype(x), value), h + 2ph, w + 2pw, size(x)[3:end]...)`
3. Copy `x` into `padded[(ph + 1):(ph + h), (pw + 1):(pw + w), :, …]`, a colon for each other dimension

EXAMPLE:
```julia
julia> size(pad_spatial(ones(Float32, 3, 3, 1, 1), (1, 1)))
(5, 5, 1, 1)
```

HINT: `ntuple(_ -> Colon(), ndims(x) - 2)...` gives the colons, whatever the number of dimensions.
"""
function pad_spatial(x::AbstractArray, padding::Tuple{Integer, Integer}, value = 0)
	all(>=(0), padding) || throw(ArgumentError("pad_spatial: the padding must be at least 0, not $(padding)"))
	padding == (0, 0) && return x
	ph, pw = padding
	h, w = size(x, 1), size(x, 2)
	padded = fill(convert(eltype(x), value), h + 2ph, w + 2pw, size(x)[3:end]...)
	padded[(ph + 1):(ph + h), (pw + 1):(pw + w), ntuple(_ -> Colon(), ndims(x) - 2)...] .= x
	return padded
end

pad_spatial(x::AbstractArray, padding::Integer, value = 0) = pad_spatial(x, spatial_pair(padding), value)

"""
    conv2d(x, weight; stride = 1, padding = 0)

The convolution, without flipping the kernel (cross-correlation), of a batch of images `x`, `(H, W, C_in, N)`, with
the filters `weight`, `(K_h, K_w, C_in, C_out)`: an array `(H_out, W_out, C_out, N)` of `Float32`. `stride` and
`padding` are integers or pairs `(height, width)`; the input is padded with zeros.

TODO: Pad the input and run the seven loops.

APPROACH:
1. `padded = pad_spatial(x, padding)`
2. `y = zeros(Float32, out_h, out_w, out_channels, batch)`
3. For each sample `b`, filter `o`, column `j` and row `i`: `top = (i - 1) * stride[1]`, `left = (j - 1) * stride[2]`
4. Add up `padded[top + p, left + q, c, b] * weight[p, q, c, o]` over `c`, `q` and `p`, into `y[i, j, o, b]`
5. Return `y`

EXAMPLE:
```julia
julia> x = reshape(Float32[1 2 3; 4 5 6; 7 8 9], 3, 3, 1, 1);
julia> conv2d(x, reshape(Float32[1 0; 0 1], 2, 2, 1, 1))[:, :, 1, 1]
2×2 Matrix{Float32}:
  6.0   8.0
 12.0  14.0
```

HINT: Write the loops in the order of the code above, `for b in 1:batch, o in 1:out_channels, j in 1:out_w, i in
1:out_h`: in one `for`, the last is innermost.
"""
function conv2d(x::AbstractArray, weight::AbstractArray; stride = 1, padding = 0)
	check_image_batch(x, "conv2d")
	ndims(weight) == 4 || throw(ArgumentError(
		"conv2d: the filters must be an array (K_h, K_w, C_in, C_out), got $(size(weight))"))
	stride, padding = spatial_pair(stride), spatial_pair(padding)
	all(>=(1), stride) || throw(ArgumentError("conv2d: the stride must be at least 1, not $(stride)"))
	kernel_h, kernel_w, in_channels, out_channels = size(weight)
	height, width, channels, batch = size(x)
	channels == in_channels || throw(DimensionMismatch(
		"conv2d: the input has $(channels) channels, the filters expect $(in_channels)\n" *
		"  💡 The third dimension of the input is its channels, the third of the filters their input channels\n" *
		"  🔧 Check the layer that made x, or the filters' C_in"))
	out_h = output_size(height, kernel_h, stride[1], padding[1])
	out_w = output_size(width, kernel_w, stride[2], padding[2])
	(out_h >= 1 && out_w >= 1) || throw(DimensionMismatch(
		"conv2d: a $(kernel_h) × $(kernel_w) kernel does not fit in a $(height) × $(width) image padded by $(padding)"))
	padded = pad_spatial(x, padding)
	y = zeros(Float32, out_h, out_w, out_channels, batch)
	for b in 1:batch, o in 1:out_channels, j in 1:out_w, i in 1:out_h
		top, left = (i - 1) * stride[1], (j - 1) * stride[2]
		total = 0.0f0
		for c in 1:in_channels, q in 1:kernel_w, p in 1:kernel_h
			total += padded[top + p, left + q, c, b] * weight[p, q, c, o]
		end
		y[i, j, o, b] = total
	end
	return y
end

"""
    rrule(::typeof(conv2d), x, weight; stride = 1, padding = 0)

The rule of `conv2d`: the convolution, and a pullback that gives the gradients with respect to the input and the
filters, accumulated over every window.
"""
function rrule(::typeof(conv2d), x, weight; stride = 1, padding = 0)
	y = conv2d(x, weight; stride, padding)
	function conv2d_pullback(Δ)
		s, p = spatial_pair(stride), spatial_pair(padding)
		kernel_h, kernel_w, in_channels, out_channels = size(weight)
		padded = pad_spatial(x, p)
		Δpadded = zeros(Float32, size(padded))
		Δweight = zeros(Float32, size(weight))
		out_h, out_w, _, batch = size(Δ)
		for b in 1:batch, o in 1:out_channels, j in 1:out_w, i in 1:out_h
			δ = Δ[i, j, o, b]
			top, left = (i - 1) * s[1], (j - 1) * s[2]
			for c in 1:in_channels, q in 1:kernel_w, r in 1:kernel_h
				Δweight[r, q, c, o] += padded[top + r, left + q, c, b] * δ
				Δpadded[top + r, left + q, c, b] += weight[r, q, c, o] * δ
			end
		end
		h, w = size(x, 1), size(x, 2)
		Δx = Δpadded[(p[1] + 1):(p[1] + h), (p[2] + 1):(p[2] + w), :, :]
		return Δx, Δweight
	end
	return y, conv2d_pullback
end

conv2d(x::Variable, weight::Variable; stride = 1, padding = 0) = record(conv2d, x, weight; stride, padding)
conv2d(x::Variable, weight::AbstractArray; stride = 1, padding = 0) = record(conv2d, x, weight; stride, padding)
conv2d(x::AbstractArray, weight::Variable; stride = 1, padding = 0) = record(conv2d, x, weight; stride, padding)

"""
    Conv2d(kernel, in => out, activation = identity; stride = 1, padding = 0, bias = true)

A convolutional layer: `activation(conv2d(x, W) .+ b)`, with `out` filters `W` of size `(kernel..., in, out)` and a
bias `b` for each, or none. `kernel`, `stride` and `padding` are integers or pairs `(height, width)`. Lux calls it
`Conv`.

```julia
layer = Conv2d((3, 3), 3 => 16, relu; padding = 1)
ps, st = setup(Xoshiro(1), layer)    # ps.weight, 3 × 3 × 3 × 16; ps.bias, 16
y, st = layer(x, ps, st)             # x of size (32, 32, 3, batch); y of size (32, 32, 16, batch)
```
"""
struct Conv2d{F} <: Layer
	kernel::NTuple{2, Int}
	in_channels::Int
	out_channels::Int
	activation::F
	stride::NTuple{2, Int}
	padding::NTuple{2, Int}
	use_bias::Bool
end

function Conv2d(kernel, mapping::Pair{<:Integer, <:Integer}, activation = identity;
		stride = 1, padding = 0, bias::Bool = true)
	kernel, stride, padding = spatial_pair(kernel), spatial_pair(stride), spatial_pair(padding)
	(all(>=(1), kernel) && all(>=(1), stride) && all(>=(0), padding)) || throw(ArgumentError(
		"Conv2d: the kernel and the stride must be at least 1 and the padding at least 0, " *
		"not $(kernel), $(stride) and $(padding)"))
	(first(mapping) >= 1 && last(mapping) >= 1) || throw(ArgumentError("Conv2d: at least one channel in and out"))
	return Conv2d(kernel, Int(first(mapping)), Int(last(mapping)), activation, stride, padding, bias)
end

function Base.show(io::IO, layer::Conv2d)
	print(io, "Conv2d(", layer.kernel, ", ", layer.in_channels, " => ", layer.out_channels)
	layer.activation === identity || print(io, ", ", nameof(layer.activation))
	options = String[]
	layer.stride == (1, 1) || push!(options, "stride = $(layer.stride)")
	layer.padding == (0, 0) || push!(options, "padding = $(layer.padding)")
	layer.use_bias || push!(options, "bias = false")
	isempty(options) || print(io, "; ", join(options, ", "))
	print(io, ")")
end

"""
    initial_parameters(rng, layer::Conv2d)

The filters of `layer`, of size `(K_h, K_w, C_in, C_out)`, drawn from a normal distribution of standard deviation
`sqrt(2 / (K_h * K_w * C_in))` (He's initialisation), and its bias, zeros, unless it has none.

TODO: Make the filters and the bias.

APPROACH:
1. `scale = sqrt(2.0f0 / (K_h * K_w * C_in))`
2. `weight = randn(rng, Float32, K_h, K_w, C_in, C_out) .* scale`
3. With a bias, return `(; weight, bias = zeros(Float32, C_out))`; without, `(; weight)`

EXAMPLE:
```julia
julia> ps = initial_parameters(Xoshiro(1), Conv2d((3, 3), 3 => 16));
julia> size(ps.weight), size(ps.bias)
((3, 3, 3, 16), (16,))
```
"""
function initial_parameters(rng::AbstractRNG, layer::Conv2d)
	kernel_h, kernel_w = layer.kernel
	scale = sqrt(2.0f0 / (kernel_h * kernel_w * layer.in_channels))
	weight = randn(rng, Float32, kernel_h, kernel_w, layer.in_channels, layer.out_channels) .* scale
	layer.use_bias || return (; weight)
	return (; weight, bias = zeros(Float32, layer.out_channels))
end

"""
    parameter_count(layer::Conv2d)

The number of parameters of `layer`: `K_h × K_w × C_in × C_out` weights, and `C_out` biases if it has a bias.

TODO: Count them from the layer's sizes, without making them.
"""
function parameter_count(layer::Conv2d)
	weights = prod(layer.kernel) * layer.in_channels * layer.out_channels
	return weights + (layer.use_bias ? layer.out_channels : 0)
end

"""
    (layer::Conv2d)(x, ps, st)

The forward pass: `activation(conv2d(x, W) .+ b)`, and the state, unchanged.

TODO: Convolve, add the bias, apply the activation.

APPROACH:
1. `y = conv2d(x, ps.weight; layer.stride, layer.padding)`
2. With a bias, `y = add(y, reshape_to(ps.bias, 1, 1, :))`: shaped `(1, 1, C_out)`, broadcasting adds each filter's
   bias to its whole map, at every position of every sample
3. Return `layer.activation(y), st`

HINT: `add` and `reshape_to`, not `.+` and `reshape`: Module 06 recorded those, so the bias gets its gradient.
"""
function (layer::Conv2d)(x, ps, st)
	check_image_batch(x, string(layer))
	size(x, 3) == layer.in_channels || throw(DimensionMismatch(
		"$(layer) expects $(layer.in_channels) channels, got $(size(x, 3))\n" *
		"  ❌ Input of size $(size(x))\n" *
		"  💡 Images are (height, width, channels, batch): the channels are the third dimension\n" *
		"  🔧 Check the layer before, or the in => out of this one"))
	y = conv2d(x, ps.weight; layer.stride, layer.padding)
	if layer.use_bias
		y = add(y, reshape_to(ps.bias, 1, 1, :))
	end
	return layer.activation(y), st
end

"""The output height and width of a pooling of `x`; throws for a window that does not fit."""
function pooled_size(name, x, window, stride, padding)
	(all(>=(1), window) && all(>=(1), stride) && all(>=(0), padding)) || throw(ArgumentError(
		"$(name): the window and the stride must be at least 1 and the padding at least 0, " *
		"not $(window), $(stride) and $(padding)"))
	out_h = output_size(size(x, 1), window[1], stride[1], padding[1])
	out_w = output_size(size(x, 2), window[2], stride[2], padding[2])
	(out_h >= 1 && out_w >= 1) || throw(DimensionMismatch(
		"$(name): a $(window[1]) × $(window[2]) window does not fit in a $(size(x, 1)) × $(size(x, 2)) image " *
		"padded by $(padding)"))
	return out_h, out_w
end

"""
    maxpool2d(x, window; stride = window, padding = 0)

The largest value of each window of each channel of a batch of images `x`, `(H, W, C, N)`: an array
`(H_out, W_out, C, N)`. `window`, `stride` and `padding` are integers or pairs; the padding, of `-Inf`, is at most
half the window. By default the windows do not overlap.

TODO: Pad with `-Inf32` and take the maximum of each window.

APPROACH:
1. `padded = pad_spatial(x, padding, -Inf32)`
2. `y = zeros(Float32, out_h, out_w, channels, batch)`
3. For each sample, channel, column and row, the window starts at `top = (i - 1) * stride[1]`,
   `left = (j - 1) * stride[2]`
4. Start from `largest = -Inf32`, take `max` with each `padded[top + p, left + q, c, b]`; store it

EXAMPLE:
```julia
julia> x = reshape(Float32[1 2 3 4; 5 6 7 8; 9 10 11 12; 13 14 15 16], 4, 4, 1, 1);
julia> maxpool2d(x, 2)[:, :, 1, 1]
2×2 Matrix{Float32}:
  6.0   8.0
 14.0  16.0
```
"""
function maxpool2d(x::AbstractArray, window; stride = window, padding = 0)
	check_image_batch(x, "maxpool2d")
	window, stride, padding = spatial_pair(window), spatial_pair(stride), spatial_pair(padding)
	all(padding .<= window .÷ 2) || throw(ArgumentError(
		"maxpool2d: the padding, $(padding), must be at most half the window, $(window)\n" *
		"  💡 A window of padding alone would hold nothing but -Inf"))
	out_h, out_w = pooled_size("maxpool2d", x, window, stride, padding)
	channels, batch = size(x, 3), size(x, 4)
	padded = pad_spatial(x, padding, -Inf32)
	y = zeros(Float32, out_h, out_w, channels, batch)
	for b in 1:batch, c in 1:channels, j in 1:out_w, i in 1:out_h
		top, left = (i - 1) * stride[1], (j - 1) * stride[2]
		largest = -Inf32
		for q in 1:window[2], p in 1:window[1]
			largest = max(largest, padded[top + p, left + q, c, b])
		end
		y[i, j, c, b] = largest
	end
	return y
end

"""
    rrule(::typeof(maxpool2d), x, window; stride = window, padding = 0)

The rule of `maxpool2d`: each output's gradient goes to the input value that won its window, found again by scanning
the window, the first of equal values; nothing for the window.
"""
function rrule(::typeof(maxpool2d), x, window; stride = window, padding = 0)
	y = maxpool2d(x, window; stride, padding)
	function maxpool2d_pullback(Δ)
		w, s, p = spatial_pair(window), spatial_pair(stride), spatial_pair(padding)
		height, width = size(x, 1), size(x, 2)
		Δx = zeros(Float32, size(x))
		out_h, out_w, channels, batch = size(Δ)
		for b in 1:batch, c in 1:channels, j in 1:out_w, i in 1:out_h
			top, left = (i - 1) * s[1] - p[1], (j - 1) * s[2] - p[2]   # in the input's own indices
			best, best_row, best_column = -Inf32, 0, 0
			for q in 1:w[2], r in 1:w[1]
				row, column = top + r, left + q
				(1 <= row <= height && 1 <= column <= width) || continue   # the padding never wins
				if best_row == 0 || x[row, column, c, b] > best
					best, best_row, best_column = x[row, column, c, b], row, column
				end
			end
			Δx[best_row, best_column, c, b] += Δ[i, j, c, b]
		end
		return Δx, nothing
	end
	return y, maxpool2d_pullback
end

maxpool2d(x::Variable, window; stride = window, padding = 0) = record(maxpool2d, x, window; stride, padding)

"""
    avgpool2d(x, window; stride = window, padding = 0)

The mean of each window of each channel of a batch of images `x`, `(H, W, C, N)`: an array `(H_out, W_out, C, N)`.
The padding is of zeros, and counts in the mean: each window's sum is divided by the window's whole area.

TODO: Pad with zeros and average each window.

APPROACH:
1. `padded = pad_spatial(x, padding)` and `area = window[1] * window[2]`
2. As `maxpool2d`, but add up the window's values, then divide by `area`

EXAMPLE:
```julia
julia> x = reshape(Float32[1 2 3 4; 5 6 7 8; 9 10 11 12; 13 14 15 16], 4, 4, 1, 1);
julia> avgpool2d(x, 2)[:, :, 1, 1]
2×2 Matrix{Float32}:
  3.5   5.5
 11.5  13.5
```
"""
function avgpool2d(x::AbstractArray, window; stride = window, padding = 0)
	check_image_batch(x, "avgpool2d")
	window, stride, padding = spatial_pair(window), spatial_pair(stride), spatial_pair(padding)
	out_h, out_w = pooled_size("avgpool2d", x, window, stride, padding)
	channels, batch = size(x, 3), size(x, 4)
	padded = pad_spatial(x, padding)
	area = window[1] * window[2]
	y = zeros(Float32, out_h, out_w, channels, batch)
	for b in 1:batch, c in 1:channels, j in 1:out_w, i in 1:out_h
		top, left = (i - 1) * stride[1], (j - 1) * stride[2]
		total = 0.0f0
		for q in 1:window[2], p in 1:window[1]
			total += padded[top + p, left + q, c, b]
		end
		y[i, j, c, b] = total / area
	end
	return y
end

"""
    rrule(::typeof(avgpool2d), x, window; stride = window, padding = 0)

The rule of `avgpool2d`: each output's gradient shared equally among the positions of its window, added up where
windows overlap; nothing for the window.
"""
function rrule(::typeof(avgpool2d), x, window; stride = window, padding = 0)
	y = avgpool2d(x, window; stride, padding)
	function avgpool2d_pullback(Δ)
		w, s, p = spatial_pair(window), spatial_pair(stride), spatial_pair(padding)
		height, width = size(x, 1), size(x, 2)
		out_h, out_w, channels, batch = size(Δ)
		Δpadded = zeros(Float32, height + 2p[1], width + 2p[2], channels, batch)
		area = w[1] * w[2]
		for b in 1:batch, c in 1:channels, j in 1:out_w, i in 1:out_h
			top, left = (i - 1) * s[1], (j - 1) * s[2]
			share = Δ[i, j, c, b] / area
			for q in 1:w[2], r in 1:w[1]
				Δpadded[top + r, left + q, c, b] += share
			end
		end
		return Δpadded[(p[1] + 1):(p[1] + height), (p[2] + 1):(p[2] + width), :, :], nothing
	end
	return y, avgpool2d_pullback
end

avgpool2d(x::Variable, window; stride = window, padding = 0) = record(avgpool2d, x, window; stride, padding)

"""
    MaxPool2d(window; stride = window, padding = 0)

A max-pooling layer: `maxpool2d` with its window, stride and padding. Lux calls it `MaxPool`.
"""
struct MaxPool2d <: Layer
	window::NTuple{2, Int}
	stride::NTuple{2, Int}
	padding::NTuple{2, Int}
	function MaxPool2d(window, stride, padding)
		window, stride, padding = spatial_pair(window), spatial_pair(stride), spatial_pair(padding)
		all(padding .<= window .÷ 2) || throw(ArgumentError(
			"MaxPool2d: the padding, $(padding), must be at most half the window, $(window)"))
		return new(window, stride, padding)
	end
end

MaxPool2d(window; stride = window, padding = 0) = MaxPool2d(window, stride, padding)

"""
    AvgPool2d(window; stride = window, padding = 0)

An average-pooling layer: `avgpool2d` with its window, stride and padding. Lux calls it `MeanPool`.
"""
struct AvgPool2d <: Layer
	window::NTuple{2, Int}
	stride::NTuple{2, Int}
	padding::NTuple{2, Int}
	AvgPool2d(window, stride, padding) = new(spatial_pair(window), spatial_pair(stride), spatial_pair(padding))
end

AvgPool2d(window; stride = window, padding = 0) = AvgPool2d(window, stride, padding)

(pool::MaxPool2d)(x, ps, st) = (maxpool2d(x, pool.window; pool.stride, pool.padding), st)
(pool::AvgPool2d)(x, ps, st) = (avgpool2d(x, pool.window; pool.stride, pool.padding), st)

for Pool in (:MaxPool2d, :AvgPool2d)
	@eval function Base.show(io::IO, pool::$Pool)
		print(io, $(string(Pool)), "(", pool.window)
		options = String[]
		pool.stride == pool.window || push!(options, "stride = $(pool.stride)")
		pool.padding == (0, 0) || push!(options, "padding = $(pool.padding)")
		isempty(options) || print(io, "; ", join(options, ", "))
		print(io, ")")
	end
end

"""
    channel_statistics(x)

The mean and the variance of each channel of a batch of images `x`, `(H, W, C, N)`, over its every position in every
image: two vectors of length `C`. The variance divides by the number of values, not one less.

TODO: Average over the dimensions 1, 2 and 4, all but the channels.

APPROACH:
1. `n = size(x, 1) * size(x, 2) * size(x, 4)`
2. `mean = vec(sum(x; dims = (1, 2, 4))) ./ n`
3. `variance`: the same of `abs2.(x .- reshape(mean, 1, 1, :))`
4. Return `mean, variance`

EXAMPLE:
```julia
julia> channel_statistics(reshape(Float32[1, 3, 10, 30], 1, 2, 2, 1))
(Float32[2.0, 20.0], Float32[1.0, 100.0])
```
"""
function channel_statistics(x::AbstractArray)
	check_image_batch(x, "channel_statistics")
	n = size(x, 1) * size(x, 2) * size(x, 4)
	mean = vec(sum(x; dims = (1, 2, 4))) ./ n
	variance = vec(sum(abs2.(x .- reshape(mean, 1, 1, :)); dims = (1, 2, 4))) ./ n
	return mean, variance
end

"""A vector of one value for each channel, shaped `(1, 1, C)` to broadcast over a batch of images."""
as_channels(v) = reshape(v, 1, 1, :)

"""
    batchnorm(x, scale, bias, mean, variance; epsilon = 1f-5, training = false)

Each channel `c` of a batch of images `x` normalised by `mean[c]` and `variance[c]`, then scaled by `scale[c]` and
shifted by `bias[c]`. `training = true` says that `mean` and `variance` are this batch's own, `channel_statistics(x)`:
its rule then passes the gradient through them too.
"""
function batchnorm(x::AbstractArray, scale::AbstractVector, bias::AbstractVector, mean::AbstractVector,
		variance::AbstractVector; epsilon = 1.0f-5, training::Bool = false)
	inverse_std = 1 ./ sqrt.(variance .+ epsilon)
	return as_channels(scale) .* (x .- as_channels(mean)) .* as_channels(inverse_std) .+ as_channels(bias)
end

function batchnorm(x, scale, bias, mean, variance; epsilon = 1.0f-5, training::Bool = false)
	any(argument -> argument isa Variable, (x, scale, bias)) || throw(ArgumentError(
		"batchnorm takes a batch of images, a scale and a bias, a vector each, and the statistics, vectors too"))
	return record(batchnorm, x, scale, bias, mean, variance; epsilon, training)
end

"""
    rrule(::typeof(batchnorm), x, scale, bias, mean, variance; epsilon = 1f-5, training = false)

The rule of `batchnorm`: gradients for `x`, `scale` and `bias`, none for the statistics, which are either the
batch's own (`training`), whose routes the gradient of `x` then includes, or fixed.
"""
function rrule(::typeof(batchnorm), x, scale, bias, mean, variance; epsilon = 1.0f-5, training::Bool = false)
	inverse_std = 1 ./ sqrt.(variance .+ epsilon)
	normalised = (x .- as_channels(mean)) .* as_channels(inverse_std)
	y = as_channels(scale) .* normalised .+ as_channels(bias)
	function batchnorm_pullback(Δ)
		dims = (1, 2, 4)
		Δbias = vec(sum(Δ; dims))
		Δscale = vec(sum(Δ .* normalised; dims))
		g = Δ .* as_channels(scale)
		Δx = if training
			n = size(x, 1) * size(x, 2) * size(x, 4)
			as_channels(inverse_std) ./ n .* (n .* g .- sum(g; dims) .- normalised .* sum(g .* normalised; dims))
		else
			g .* as_channels(inverse_std)
		end
		return Δx, Δscale, Δbias, nothing, nothing
	end
	return y, batchnorm_pullback
end

"""
    BatchNorm2d(channels; epsilon = 1f-5, momentum = 0.1f0)

Batch normalisation of the `channels` channels of a batch of images: while training, by the batch's statistics,
whose running averages go into the state; at inference, by those running averages. Lux calls it `BatchNorm`.

```julia
bn = BatchNorm2d(16)
ps, st = setup(Xoshiro(1), bn)        # ps.scale, ps.bias; st.running_mean, st.running_var, st.training
y, st = bn(x, ps, st)                 # training: normalised by the batch, st's running statistics updated
y, _ = bn(x, ps, testmode(st))        # inference: normalised by the running statistics
```
"""
struct BatchNorm2d <: Layer
	channels::Int
	epsilon::Float32
	momentum::Float32
	function BatchNorm2d(channels::Integer; epsilon::Real = 1.0f-5, momentum::Real = 0.1f0)
		channels >= 1 || throw(ArgumentError("BatchNorm2d: at least one channel, not $(channels)"))
		(epsilon > 0 && 0 <= momentum <= 1) || throw(ArgumentError(
			"BatchNorm2d: epsilon must be positive and momentum between 0 and 1, not $(epsilon) and $(momentum)"))
		return new(channels, epsilon, momentum)
	end
end

Base.show(io::IO, bn::BatchNorm2d) = print(io, "BatchNorm2d(", bn.channels, ")")

initial_parameters(::AbstractRNG, bn::BatchNorm2d) = (scale = ones(Float32, bn.channels), bias = zeros(Float32, bn.channels))

parameter_count(bn::BatchNorm2d) = 2bn.channels

"""
    initial_states(rng, bn::BatchNorm2d)

The state of a batch normalisation: `running_mean`, zeros, `running_var`, ones, a value for each channel, and
`training = true`.

TODO: Return the three in a named tuple.
"""
function initial_states(::AbstractRNG, bn::BatchNorm2d)
	return (running_mean = zeros(Float32, bn.channels), running_var = ones(Float32, bn.channels), training = true)
end

"""
    (bn::BatchNorm2d)(x, ps, st)

The forward pass: in training, normalised by the batch's statistics, with a new state whose running statistics have
moved towards them; in test mode, normalised by the running statistics, the state unchanged.

TODO: Write both modes.

APPROACH:
1. In test mode (`!st.training`), return `batchnorm(x, ps.scale, ps.bias, st.running_mean, st.running_var;
   bn.epsilon)` and `st`
2. In training, `mean, variance = channel_statistics(value(x))`: `value` unwraps a `Variable`, as the statistics'
   gradient is the rule's business
3. `running_mean = (1 - m) .* st.running_mean .+ m .* mean`, with `m = bn.momentum`
4. `running_var` likewise, of `variance .* (n / (n - 1))`, `n` the values of each channel, `H · W · N`
5. Return `batchnorm(x, ps.scale, ps.bias, mean, variance; bn.epsilon, training = true)` and
   `merge(st, (; running_mean, running_var))`

HINT: Keep the running statistics `Float32`: `Float32(n / (n - 1))`.
"""
function (bn::BatchNorm2d)(x, ps, st)
	check_image_batch(x, string(bn))
	size(x, 3) == bn.channels || throw(DimensionMismatch(
		"$(bn) expects $(bn.channels) channels, got $(size(x, 3))\n" *
		"  🔧 BatchNorm2d(channels) must match the channels of the layer before it"))
	n = size(x, 1) * size(x, 2) * size(x, 4)
	(st.training && n == 1) && throw(ArgumentError(
		"$(bn) cannot train on one value per channel, a 1 × 1 map of one image\n" *
		"  💡 Its variance is 0, and the running variance's N - 1 too\n" *
		"  🔧 Train on a batch of more than one image, or use testmode(st) for inference"))
	st.training || return batchnorm(x, ps.scale, ps.bias, st.running_mean, st.running_var; bn.epsilon), st
	mean, variance = channel_statistics(value(x))
	m = bn.momentum
	running_mean = (1 - m) .* st.running_mean .+ m .* mean
	running_var = (1 - m) .* st.running_var .+ m .* variance .* Float32(n / (n - 1))
	y = batchnorm(x, ps.scale, ps.bias, mean, variance; bn.epsilon, training = true)
	return y, merge(st, (; running_mean, running_var))
end

"""
    flatten(x)

`x` as a matrix whose columns are its samples, the last dimension: `(H, W, C, N)` becomes `(H·W·C, N)`, the input
of a `Linear` layer.
"""
flatten(x) = reshape_to(x, :, size(x, ndims(x)))

"""
    simple_cnn(classes = 10)

TinyTorch's `SimpleCNN`, for `32 × 32` colour images: two blocks of a `3 × 3` convolution with ReLU, padding 1, and a
`2 × 2` max pooling, of 16 then 32 filters, then `flatten` and a `Linear` layer to `classes` scores.

TODO: Build it as a `Sequential`.

APPROACH:
1. `Conv2d((3, 3), 3 => 16, relu; padding = 1)` and `MaxPool2d(2)`: `32 × 32` to `16 × 16`
2. `Conv2d((3, 3), 16 => 32, relu; padding = 1)` and `MaxPool2d(2)`: to `8 × 8`
3. `flatten`, then `Linear(32 * 8 * 8 => classes)`

EXAMPLE:
```julia
julia> model = simple_cnn(); ps, st = setup(Xoshiro(1), model);
julia> size(first(model(randn(Float32, 32, 32, 3, 2), ps, st)))
(10, 2)
```
"""
function simple_cnn(classes::Integer = 10)
	return Sequential(
		Conv2d((3, 3), 3 => 16, relu; padding = 1), MaxPool2d(2),
		Conv2d((3, 3), 16 => 32, relu; padding = 1), MaxPool2d(2),
		flatten, Linear(32 * 8 * 8 => classes))
end
