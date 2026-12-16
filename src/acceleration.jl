# Written by scripts/build_course.jl from course/17_acceleration.jl: edit that file, not this one.

using LinearAlgebra: mul!, BLAS

export matmul_reordered, tiled_matmul, blas_matmul, unfused_gelu, fused_gelu
export im2col, col2im, im2col_conv2d, Accelerated, accelerate

"""
    matmul_reordered(a, b)

The product of two Float32 matrices with the loops in memory order: `c[:, j] += a[:, k] * b[k, j]`, the innermost loop
down the columns, with `@inbounds` and `@simd`.
"""
function matmul_reordered(a::AbstractMatrix, b::AbstractMatrix)
	check_matmul_shapes(a, b)
	# TODO: The loops j, k, i, the innermost vectorised.
	#
	# APPROACH:
	# 1. `c = zeros(Float32, size(a, 1), size(b, 2))`
	# 2. `@inbounds for j in axes(b, 2), k in axes(a, 2)`: `bkj = b[k, j]`, then
	#    `@simd for i in axes(a, 1)`: `c[i, j] += a[i, k] * bkj`
	#
	# HINT: `@simd` goes on the innermost `for` alone: write it as a loop of its own inside the other two
	c = zeros(Float32, size(a, 1), size(b, 2))
	@inbounds for j in axes(b, 2), k in axes(a, 2)
		bkj = b[k, j]
		@simd for i in axes(a, 1)
			c[i, j] += a[i, k] * bkj
		end
	end
	return c
end

"""
    tiled_matmul(a, b; tile = 64)

`matmul_reordered` in blocks of `tile` rows, inner indices and columns, so that the blocks in use stay in the cache.
"""
function tiled_matmul(a::AbstractMatrix, b::AbstractMatrix; tile::Integer = 64)
	check_matmul_shapes(a, b)
	tile >= 1 || throw(ArgumentError("a tile of at least 1, not $(tile)"))
	# TODO: Three loops over the blocks, then the reordered loop inside each.
	#
	# APPROACH:
	# 1. `m, K, n = size(a, 1), size(a, 2), size(b, 2)`; `c = zeros(Float32, m, n)`
	# 2. `for jj in 1:tile:n, kk in 1:tile:K, ii in 1:tile:m`
	# 3. Inside: `matmul_reordered`'s loops over `jj:min(jj + tile - 1, n)`, `kk:...`, `ii:...`
	m, K, n = size(a, 1), size(a, 2), size(b, 2)
	c = zeros(Float32, m, n)
	for jj in 1:tile:n, kk in 1:tile:K, ii in 1:tile:m
		rows = ii:min(ii + tile - 1, m)
		@inbounds for j in jj:min(jj + tile - 1, n), k in kk:min(kk + tile - 1, K)
			bkj = b[k, j]
			@simd for i in rows
				c[i, j] += a[i, k] * bkj
			end
		end
	end
	return c
end

as_float32_array(x) = x isa Array{Float32} ? x : Array{Float32}(x)

"""
    blas_matmul(a, b)

The product by BLAS: two matrices, or two batches of matrices `(m, K, B)` and `(K, n, B)`, one product for each.
"""
function blas_matmul(a::AbstractArray, b::AbstractArray)
	check_matmul_shapes(a, b)
	(ndims(a) == ndims(b) && ndims(a) in (2, 3)) || throw(ArgumentError(
		"blas_matmul multiplies two matrices or two batches of matrices, not arrays of $(ndims(a)) and $(ndims(b)) " *
		"dimensions: Module 01's matmul does the rest"))
	a, b = as_float32_array(a), as_float32_array(b)
	# TODO: One mul! for two matrices, one for each pair of a batch.
	#
	# APPROACH:
	# 1. Two matrices: `mul!(Matrix{Float32}(undef, size(a, 1), size(b, 2)), a, b)`
	# 2. Batches: `c = Array{Float32}(undef, size(a, 1), size(b, 2), size(a, 3))`; for each `t`,
	#    `@views mul!(c[:, :, t], a[:, :, t], b[:, :, t])`
	#
	# HINT: `mul!(c, a, b)` writes `a * b` into `c` without allocating: BLAS's `sgemm` for Float32
	ndims(a) == 2 && return mul!(Matrix{Float32}(undef, size(a, 1), size(b, 2)), a, b)
	c = Array{Float32}(undef, size(a, 1), size(b, 2), size(a, 3))
	for t in axes(a, 3)
		@views mul!(c[:, :, t], a[:, :, t], b[:, :, t])
	end
	return c
end

"""
    rrule(::typeof(blas_matmul), a, b)

The rule of `blas_matmul`, by `blas_matmul`: `Ā = Ȳ Bᵀ` and `B̄ = Aᵀ Ȳ`, for each pair of a batch.
"""
function rrule(::typeof(blas_matmul), a, b)
	y = blas_matmul(a, b)
	swap(x) = ndims(x) == 2 ? permutedims(x) : permutedims(x, (2, 1, 3))
	blas_matmul_pullback(Δ) = (blas_matmul(Δ, swap(b)), blas_matmul(swap(a), Δ))
	return y, blas_matmul_pullback
end

blas_matmul(a::Variable, b::Variable) = record(blas_matmul, a, b)
blas_matmul(a::Variable, b::AbstractArray) = record(blas_matmul, a, b)
blas_matmul(a::AbstractArray, b::Variable) = record(blas_matmul, a, b)

const GELU_SCALE = Float32(sqrt(2 / π))

"""
    unfused_gelu(x)

The tanh GELU of GPT-2, one operation at a time: each step reads and writes an array.
"""
function unfused_gelu(x::AbstractArray)
	square = x .* x
	cube = square .* x
	scaled_cube = 0.044715f0 .* cube
	inner = x .+ scaled_cube
	argument = GELU_SCALE .* inner
	hyperbolic = tanh.(argument)
	one_plus = 1.0f0 .+ hyperbolic
	half = 0.5f0 .* x
	return half .* one_plus
end

"""
    fused_gelu(x)

The tanh GELU of GPT-2 in one pass: `0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³)))`, one loop and one array.
"""
function fused_gelu(x::AbstractArray)
	# TODO: The formula on one line, every operation dotted.
	#
	# HINT: `@.` dots every operation of the expression after it
	return @. 0.5f0 * x * (1.0f0 + tanh(GELU_SCALE * (x + 0.044715f0 * x^3)))
end

"""
    im2col(x, kernel; stride = 1, padding = 0) -> Matrix{Float32}

The windows of images `x` (H, W, C, N), one column each: `kh × kw × C` rows, `H_out × W_out × N` columns.
"""
function im2col(x::AbstractArray, kernel; stride = 1, padding = 0)
	check_image_batch(x, "im2col")
	(kh, kw), s, p = spatial_pair(kernel), spatial_pair(stride), spatial_pair(padding)
	H, W, C, N = size(x)
	oh, ow = output_size(H, kh, s[1], p[1]), output_size(W, kw, s[2], p[2])
	(oh >= 1 && ow >= 1) || throw(DimensionMismatch("a $(kh) × $(kw) kernel does not fit in a $(H) × $(W) image"))
	padded = pad_spatial(x, p)
	# TODO: One column for each window.
	#
	# APPROACH:
	# 1. `cols = Matrix{Float32}(undef, kh * kw * C, oh * ow * N)`
	# 2. For each `n`, `j`, `i`: the column `i + (j - 1) * oh + (n - 1) * oh * ow`, the corner
	#    `top, left = (i - 1) * s[1], (j - 1) * s[2]`; then for `c`, `q`, `r` (r innermost) the next row gets
	#    `padded[top + r, left + q, c, n]`
	cols = Matrix{Float32}(undef, kh * kw * C, oh * ow * N)
	@inbounds for n in 1:N, j in 1:ow, i in 1:oh
		column = i + (j - 1) * oh + (n - 1) * oh * ow
		top, left = (i - 1) * s[1], (j - 1) * s[2]
		row = 0
		for c in 1:C, q in 1:kw, r in 1:kh
			row += 1
			cols[row, column] = padded[top + r, left + q, c, n]
		end
	end
	return cols
end

"""
    col2im(cols, image_size, kernel; stride = 1, padding = 0)

The transpose of `im2col`: each entry of `cols` added to the pixel of the images of size `image_size` it came from.
"""
function col2im(cols::AbstractMatrix, image_size::NTuple{4, Int}, kernel; stride = 1, padding = 0)
	(kh, kw), s, p = spatial_pair(kernel), spatial_pair(stride), spatial_pair(padding)
	H, W, C, N = image_size
	oh, ow = output_size(H, kh, s[1], p[1]), output_size(W, kw, s[2], p[2])
	size(cols) == (kh * kw * C, oh * ow * N) || throw(DimensionMismatch(
		"columns of size $(size(cols)) for images $(image_size) and a $(kh) × $(kw) kernel: expected " *
		"$((kh * kw * C, oh * ow * N))"))
	# TODO: im2col's loops, adding where it copied; then cut the padding off.
	padded = zeros(Float32, H + 2p[1], W + 2p[2], C, N)
	@inbounds for n in 1:N, j in 1:ow, i in 1:oh
		column = i + (j - 1) * oh + (n - 1) * oh * ow
		top, left = (i - 1) * s[1], (j - 1) * s[2]
		row = 0
		for c in 1:C, q in 1:kw, r in 1:kh
			row += 1
			padded[top + r, left + q, c, n] += cols[row, column]
		end
	end
	return padded[(p[1] + 1):(p[1] + H), (p[2] + 1):(p[2] + W), :, :]
end

"""
    im2col_conv2d(x, weight; stride = 1, padding = 0)

Module 09's `conv2d` by one product: `weight` (kh, kw, C, C_out) reshaped to a matrix, times `im2col(x)`.
"""
function im2col_conv2d(x::AbstractArray, weight::AbstractArray; stride = 1, padding = 0)
	kh, kw, C, out_channels = size(weight)
	size(x, 3) == C || throw(DimensionMismatch("the input has $(size(x, 3)) channels, the filters expect $(C)"))
	s, p = spatial_pair(stride), spatial_pair(padding)
	# TODO: The columns, the product, and the output in the layout of conv2d.
	#
	# APPROACH:
	# 1. `cols = im2col(x, (kh, kw); stride, padding)`
	# 2. `y = blas_matmul(permutedims(reshape(weight, :, out_channels)), cols)`: (C_out, H_out W_out N)
	# 3. `permutedims(reshape(y, out_channels, H_out, W_out, N), (2, 3, 1, 4))`
	cols = im2col(x, (kh, kw); stride, padding)
	oh, ow = output_size(size(x, 1), kh, s[1], p[1]), output_size(size(x, 2), kw, s[2], p[2])
	y = blas_matmul(permutedims(reshape(as_float32_array(weight), :, out_channels)), cols)
	return permutedims(reshape(y, out_channels, oh, ow, size(x, 4)), (2, 3, 1, 4))
end

"""
    rrule(::typeof(im2col_conv2d), x, weight; stride = 1, padding = 0)

The rule of `im2col_conv2d`: the filters' gradient is one product with the columns, the input's is one product then
`col2im`.
"""
function rrule(::typeof(im2col_conv2d), x, weight; stride = 1, padding = 0)
	kh, kw, C, out_channels = size(weight)
	cols = im2col(x, (kh, kw); stride, padding)
	matrix = reshape(as_float32_array(weight), :, out_channels)
	s, p = spatial_pair(stride), spatial_pair(padding)
	oh, ow, N = output_size(size(x, 1), kh, s[1], p[1]), output_size(size(x, 2), kw, s[2], p[2]), size(x, 4)
	y = permutedims(reshape(blas_matmul(permutedims(matrix), cols), out_channels, oh, ow, N), (2, 3, 1, 4))
	function im2col_conv2d_pullback(Δ)
		Δmatrix = reshape(permutedims(Δ, (3, 1, 2, 4)), out_channels, :)
		Δweight = reshape(blas_matmul(cols, permutedims(Δmatrix)), size(weight))
		Δx = col2im(blas_matmul(matrix, Δmatrix), size(x), (kh, kw); stride, padding)
		return Δx, Δweight
	end
	return y, im2col_conv2d_pullback
end

im2col_conv2d(x::Variable, weight::Variable; stride = 1, padding = 0) =
	record(im2col_conv2d, x, weight; stride, padding)
im2col_conv2d(x::Variable, weight::AbstractArray; stride = 1, padding = 0) =
	record(im2col_conv2d, x, weight; stride, padding)
im2col_conv2d(x::AbstractArray, weight::Variable; stride = 1, padding = 0) =
	record(im2col_conv2d, x, weight; stride, padding)

"""
    Accelerated(layer)

A `Linear` or `Conv2d` layer run on BLAS: the same parameters, the product by `blas_matmul`, the convolution by
`im2col_conv2d`.
"""
struct Accelerated{L <: Union{Linear, Conv2d}} <: Layer
	layer::L
end

Base.show(io::IO, a::Accelerated) = print(io, "Accelerated(", a.layer, ")")
initial_parameters(rng::AbstractRNG, a::Accelerated) = initial_parameters(rng, a.layer)
parameter_count(a::Accelerated) = parameter_count(a.layer)
count_flops(a::Accelerated, input_size::Tuple) = count_flops(a.layer, input_size)

function (a::Accelerated{<:Linear})(x, ps, st)
	layer = a.layer
	(ndims(x) == 2 && size(x, 1) == layer.in_features) || throw(DimensionMismatch(
		"$(a) expects an input of size ($(layer.in_features), batch), got $(size(x))"))
	# TODO: Module 03's Linear, with blas_matmul for matmul.
	y = blas_matmul(ps.weight, x)
	if layer.use_bias
		y = add(y, ps.bias)
	end
	return layer.activation(y), st
end

function (a::Accelerated{<:Conv2d})(x, ps, st)
	layer = a.layer
	check_image_batch(x, string(a))
	size(x, 3) == layer.in_channels || throw(DimensionMismatch(
		"$(a) expects $(layer.in_channels) channels, got $(size(x, 3))"))
	# TODO: Module 09's Conv2d, with im2col_conv2d for conv2d.
	y = im2col_conv2d(x, ps.weight; layer.stride, layer.padding)
	if layer.use_bias
		y = add(y, reshape_to(ps.bias, 1, 1, :))
	end
	return layer.activation(y), st
end

"""
    accelerate(model)

`model` with every `Linear` and `Conv2d` layer `Accelerated`, inside a `Sequential` too; any other layer as it was.
"""
accelerate(layer::Union{Linear, Conv2d}) = Accelerated(layer)
accelerate(model::Sequential) = Sequential(map(accelerate, model.layers)...)
accelerate(other) = other
