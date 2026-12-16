# Module 17 of Spinther: Acceleration.
# The source of notebooks/17_acceleration.ipynb, src/acceleration.jl and test/modules/17_acceleration.jl, written from
# it by scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 17: Acceleration

Welcome to Module 17! Module 14 found your framework's products 200 times below the machine's peak, on the same
operations. You are about to close that gap: loops that read memory in its order, blocks that stay in cache, the
machine's own BLAS, operations fused so that their arrays are never written, and convolutions turned into one product.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 17: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: Module 01's `matmul`, Module 09's convolutions, Module 06's autograd, and Module 14's instruments.
**You'll Build**: `matmul_reordered`, `tiled_matmul` and `blas_matmul`, with its rule; `unfused_gelu` and
`fused_gelu`; `im2col`, `col2im` and `im2col_conv2d`, with its rule; and `accelerate`, which runs a network's `Linear`
and `Conv2d` layers on them, with the same parameters.
**You'll Enable**: Training and serving 10 to 100 times faster on the same machine; Module 19 benchmarks it.

**Connection Map**:
```
Profiling (14): where the time goes → Acceleration (17): the same operations, faster → Benchmarking (19)
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Explain why a correct, compiled loop runs far below the peak: the order of memory, vector instructions, caches
2. Build a product step by step, from Module 01's loop to tiles, and measure each step against BLAS
3. Fuse a chain of elementwise operations into one pass, and measure the bytes it saves
4. Lower a convolution to one matrix product by `im2col`, with its gradient by `col2im`
5. Accelerate a network without changing its parameters, and measure training on it
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/17_acceleration.ipynb`.
**Building Side:** The same code is in the package, in `src/acceleration.jl`.

```julia
using Spinther   # blas_matmul, fused_gelu, im2col_conv2d, accelerate, and Modules 01 to 16
```

**Why this matters:**
- **Learning:** the operations of a network are few and well known; their speed is where frameworks differ
- **Building:** `accelerate(model)` returns the model with each `Linear` and `Conv2d` wrapped as `Accelerated`, whose
  forward pass and gradient run on BLAS: the parameters are the same, as a model moved to a graphics card keeps its own
- **Comparison:** TinyTorch's NumPy calls BLAS from its first module, so its Module 17 is about interpreter overhead;
  Julia compiles your loops to machine code, so here the gap is the machine itself: memory order, vector width,
  caches and threads. Julia's dot syntax fuses elementwise operations by itself; PyTorch needs `torch.compile` for it
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: Modules 01 (Tensor), 06 (Autograd), 09 (Convolutions) and 14 (Profiling).

**External Dependencies**: Julia's standard libraries `Random` and `LinearAlgebra` (`mul!` and `BLAS`, the machine's
Basic Linear Algebra Subprograms, OpenBLAS by default).

**Spinther Dependencies**: `matmul`, `check_matmul_shapes`, `add`, `multiply` and `reshape_to` of Module 01,
`Variable` and `record` of Module 06, `Conv2d`, `conv2d`, `check_image_batch`, `spatial_pair`, `output_size`,
`pad_spatial` and `simple_cnn` of Module 09, `Linear`, `Sequential` and `setup` of Module 03, and `measure_latency`,
`measure_allocations` and `count_flops` of Module 14. All from the package.

**Dependency Flow**:
```
matmul (01) → matmul_reordered → tiled_matmul → blas_matmul ──────────┬──→ Accelerated{Linear}
conv2d (09) → im2col → im2col_conv2d (one blas_matmul) ←→ col2im ─────┴──→ Accelerated{Conv2d}
elementwise (01) → unfused_gelu → fused_gelu
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **7.3.2 The memory wall and kernel fusion** (p. 349): why elementwise operations wait for memory, and what fusing
  them saves.
- **11.3.1 Vector operations** (p. 614) and **11.3.2 Matrix operations** (p. 616): from scalar instructions to vector
  lanes and matrix units.
- **11.5.3 Memory hierarchy** (p. 633): registers, caches and main memory, and the cost of each.
- **11.7.5 Tiling** (p. 656) and **11.7.7 Kernel fusion on the accelerator** (p. 663): blocks sized to the cache, and
  operations that share one pass.
=#

# %% [markdown]
#=
Your code uses earlier modules' functions; it imports them from the package, so that this module works whether or not
you finished those.
=#

# %%
using Spinther: Layer, Linear, Conv2d, Sequential, setup, matmul, check_matmul_shapes, add, multiply, reshape_to
using Spinther: relu, gelu, check_image_batch, spatial_pair, output_size, pad_spatial, conv2d, simple_cnn
using Spinther: Variable, record, value_and_gradient, cross_entropy_loss, sum_along, Adam, update!
using Spinther: measure_latency, measure_allocations, parameter_arrays
import Spinther: rrule, initial_parameters, parameter_count, count_flops
using Random
using Random: AbstractRNG

# %% export
using LinearAlgebra: mul!, BLAS

export matmul_reordered, tiled_matmul, blas_matmul, unfused_gelu, fused_gelu
export im2col, col2im, im2col_conv2d, Accelerated, accelerate

# %% [markdown]
#=
## 💡 Introduction: The Same Operations, 200 Times Faster

Module 14 measured two products of the same $1024 \times 1024$ matrix by the same batch: your `matmul`, 0.39 GFLOP/s;
BLAS, 80.8 GFLOP/s. Julia compiles your loop to machine code, as BLAS's authors compiled theirs: the difference is not
the language. It is in how the work meets the hardware.

| Reason | Your loop | BLAS |
|:---|:---|:---|
| **Memory order** | reads `a[i, k]` along a row: Julia stores columns, so each read jumps $m$ numbers | reads each array along its columns |
| **Vector instructions** | one multiply-add at a time | 4 to 16 at once (NEON, AVX), with fused multiply-adds |
| **Caches** | rereads `b` from main memory for every row of `a` | works on blocks that stay in the cache, and reuses them |
| **Threads** | one core | all of them |

Each row of this table is a step of this module, measured.
=#

# %% [markdown]
#=
## 📐 Foundations

### Memory Order

Julia's arrays are column-major: `a[1, 1], a[2, 1], ..., a[m, 1], a[1, 2], ...` lie next to each other. A processor
fetches memory a cache line at a time, 64 bytes, 16 Float32: reading down a column uses all 16; reading along a row
uses one and fetches 15 for nothing. Module 01's loop puts `k` innermost, `s += a[i, k] * b[k, j]`: down `b`'s column,
along `a`'s row. Putting `i` innermost instead,
$$C_{:,j} \mathrel{+}= A_{:,k}\, B_{kj} \quad \text{for each } j, k$$
reads `a` and `c` down their columns, and the compiler can then do several `i` at once with vector instructions
(`@simd`), once it is told the indices are in bounds (`@inbounds`).

### Tiling

The reordered loop still runs through all of `a` for each column `j`: for $m = K = 1024$, 4 MB, more than a core's
cache. Tiling splits the three loops into blocks of $t$: the blocks of `a`, `b` and `c` in use, $3t^2 \times 4$ bytes,
stay in the cache while they are reused. $t = 64$ is 48 KB, near a core's first-level cache.

### Fusion

An elementwise operation reads each input once and writes each output once: 8 bytes for a few operations, below any
ridge point. A chain of them, computed one at a time, writes and reads an array at every step. The GELU of GPT-2,
$$\mathrm{GELU}(x) = \tfrac{1}{2}\, x \left(1 + \tanh\left(\sqrt{2/\pi}\,(x + 0.044715\, x^3)\right)\right)$$
takes nine steps; fused into one loop, it reads $x$ once and writes the result once. In Julia, a line of dotted
operations is one loop: `@. 0.5f0 * x * (1 + tanh(...))` is fused by the compiler.

### Convolution as a Product: im2col

A convolution applies the same filter to every window of the image. `im2col` copies each window into a column: for a
kernel $k_h \times k_w$ over $C$ channels, a column of $k_h k_w C$ numbers, and one column for each output position of
each image. The filters, reshaped to $(k_h k_w C,\; C_\text{out})$, then make the whole convolution one product:
$$Y = W_\text{mat}^\top\, \mathrm{cols} \qquad (C_\text{out},\; H_\text{out} W_\text{out} N)$$
The price is memory: each pixel is copied into up to $k_h k_w$ columns, 9 times for a $3 \times 3$ kernel. The
gradient with respect to the input, `col2im`, adds each column back into the windows it came from.
=#

# %% [markdown]
#=
## 🏗️ Implementation: Faster Products

`matmul_reordered` is 📐's loop with `i` innermost; `tiled_matmul` adds blocks; `blas_matmul` calls BLAS by
`LinearAlgebra.mul!`, for matrices and for batches of matrices, `(m, K, B)` by `(K, n, B)`. All three check their
shapes with Module 01's `check_matmul_shapes`.
=#

# %% export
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
	# BEGIN SOLUTION
	c = zeros(Float32, size(a, 1), size(b, 2))
	@inbounds for j in axes(b, 2), k in axes(a, 2)
		bkj = b[k, j]
		@simd for i in axes(a, 1)
			c[i, j] += a[i, k] * bkj
		end
	end
	return c
	# END SOLUTION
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
	# BEGIN SOLUTION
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
	# END SOLUTION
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
	# BEGIN SOLUTION
	ndims(a) == 2 && return mul!(Matrix{Float32}(undef, size(a, 1), size(b, 2)), a, b)
	c = Array{Float32}(undef, size(a, 1), size(b, 2), size(a, 3))
	for t in axes(a, 3)
		@views mul!(c[:, :, t], a[:, :, t], b[:, :, t])
	end
	return c
	# END SOLUTION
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

# %% [markdown]
#=
### 🧪 Unit Test: Faster Products

**What we're testing**: the three products against Module 01's `matmul` on shapes that do not divide by the tile,
batches, the rule of `blas_matmul` against Module 01's rule of `matmul`, and shapes that do not fit
**Why it matters**: a faster product that is wrong once in a thousand entries is wrong
**Expected**: the same products, to rounding
=#

# %% test
using Random: Xoshiro

function test_unit_products()
	println("🧪 Unit Test: Faster Products...")
	rng = Xoshiro(1)
	for (m, K, n) in ((1, 1, 1), (7, 13, 5), (70, 130, 65))
		a, b = randn(rng, Float32, m, K), randn(rng, Float32, K, n)
		expected = matmul(a, b)
		@assert matmul_reordered(a, b) ≈ expected && blas_matmul(a, b) ≈ expected
		for tile in (1, 3, 64)
			@assert tiled_matmul(a, b; tile) ≈ expected "tile $(tile), $(m) × $(K) × $(n)"
		end
	end
	a, b = randn(rng, Float32, 4, 6, 3), randn(rng, Float32, 6, 5, 3)
	@assert blas_matmul(a, b) ≈ matmul(a, b) "A batch"
	@assert blas_matmul(view(a, :, :, 1), b[:, :, 1]) ≈ matmul(a[:, :, 1], b[:, :, 1]) "A view, copied to Float32"
	println("  ✓ The products, by tiles and by BLAS, and a batch")
	x, w = randn(rng, Float32, 6, 4), randn(rng, Float32, 3, 6)
	(_, (gw, gx)) = value_and_gradient((w, x) -> sum_along(blas_matmul(w, x)), w, x)
	(_, (ew, ex)) = value_and_gradient((w, x) -> sum_along(matmul(w, x)), w, x)
	@assert gw ≈ ew && gx ≈ ex "The rule, against Module 01's"
	println("  ✓ The rule of blas_matmul")
	@assert try matmul_reordered(a[:, :, 1], a[:, :, 1]); false catch e; e isa DimensionMismatch end
	@assert try blas_matmul(a, b[:, :, 1]); false catch e; e isa Union{ArgumentError, DimensionMismatch} end
	@assert try tiled_matmul(a[:, :, 1], b[:, :, 1]; tile = 0); false catch e; e isa ArgumentError end
	println("✅ Faster products work correctly!")
end

test_unit_products()

# %% [markdown]
#=
## 🏗️ Implementation: Fusion

`unfused_gelu` computes 📐's GELU one step at a time, each step a broadcast of its own: nine arrays written, as an
interpreter that runs one operation at a time would. `fused_gelu` is the same formula on one line of dotted
operations: one loop, one array.
=#

# %% export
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
	# BEGIN SOLUTION
	return @. 0.5f0 * x * (1.0f0 + tanh(GELU_SCALE * (x + 0.044715f0 * x^3)))
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Fusion

**What we're testing**: the two GELUs against each other and against values computed by hand; the bytes each
allocates
**Why it matters**: fusion must change the bytes, never the numbers
**Expected**: the same values; the fused version allocates one array, the unfused nine
=#

# %% test
function test_unit_fusion()
	println("🧪 Unit Test: Fusion...")
	@assert fused_gelu(Float32[0]) == Float32[0]
	@assert isapprox(fused_gelu(Float32[1])[1], 0.8411920f0; atol = 1.0f-6) "0.5 (1 + tanh(0.7978846 × 1.044715))"
	@assert isapprox(fused_gelu(Float32[-3])[1], -0.0036374f0; atol = 1.0f-6)
	@assert isapprox(fused_gelu(Float32[2])[1], 1.9545977f0; atol = 1.0f-6)
	x = randn(Xoshiro(2), Float32, 1000, 100)
	@assert fused_gelu(x) ≈ unfused_gelu(x)
	println("  ✓ The same values")
	bytes = sizeof(x)
	@assert measure_allocations(() -> fused_gelu(x)) < 1.1bytes "One array"
	@assert measure_allocations(() -> unfused_gelu(x)) > 8.5bytes "Nine arrays"
	println("  ✓ One array against nine")
	println("✅ Fusion works correctly!")
end

test_unit_fusion()

# %% [markdown]
#=
## 🏗️ Implementation: Convolution by im2col

`im2col(x, kernel; stride, padding)` makes the matrix of windows: row `(r, q, c)`, with `r` fastest, as
`vec(weight[:, :, :, o])` orders a filter; column `(i, j, n)`, with `i` fastest. `col2im` adds each entry back to the
pixel it came from: the transpose of `im2col`, which is what the gradient needs. `im2col_conv2d` is the convolution of
Module 09 by one product.
=#

# %% export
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
	# BEGIN SOLUTION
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
	# END SOLUTION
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
	# BEGIN SOLUTION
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
	# END SOLUTION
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
	# BEGIN SOLUTION
	cols = im2col(x, (kh, kw); stride, padding)
	oh, ow = output_size(size(x, 1), kh, s[1], p[1]), output_size(size(x, 2), kw, s[2], p[2])
	y = blas_matmul(permutedims(reshape(as_float32_array(weight), :, out_channels)), cols)
	return permutedims(reshape(y, out_channels, oh, ow, size(x, 4)), (2, 3, 1, 4))
	# END SOLUTION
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

# %% [markdown]
#=
### 🧪 Unit Test: Convolution by im2col

**What we're testing**: the columns of a $3 \times 3$ image and a $2 \times 2$ kernel, worked out by hand; `col2im`
as the transpose of `im2col` (for any `x` and `C`, $\langle \mathrm{im2col}(x), C \rangle = \langle x,
\mathrm{col2im}(C) \rangle$); the convolution and its gradients against Module 09's, with strides and padding
**Why it matters**: one index out of order gives a convolution of the wrong pixels, of the right size
**Expected**: the columns `[1 2 4 5; 2 3 5 6; 4 5 7 8; 5 6 8 9]`; equal inner products; the same convolutions and
gradients
=#

# %% test
function test_unit_im2col()
	println("🧪 Unit Test: Convolution by im2col...")
	x = reshape(Float32.(1:9), 3, 3, 1, 1)
	@assert im2col(x, 2) == Float32[1 2 4 5; 2 3 5 6; 4 5 7 8; 5 6 8 9]
	@assert size(im2col(randn(Float32, 8, 8, 3, 2), 3; padding = 1)) == (27, 128)
	println("  ✓ The columns of a small image")
	rng = Xoshiro(3)
	for (stride, padding) in ((1, 0), (1, 1), (2, 1), ((2, 1), (0, 1)))
		x = randn(rng, Float32, 7, 6, 3, 2)
		cols = im2col(x, (3, 2); stride, padding)
		C = randn(rng, Float32, size(cols))
		@assert isapprox(sum(cols .* C), sum(x .* col2im(C, size(x), (3, 2); stride, padding)); rtol = 1.0e-4)
		w = randn(rng, Float32, 3, 2, 3, 4)
		@assert im2col_conv2d(x, w; stride, padding) ≈ conv2d(x, w; stride, padding)
		(_, (gx, gw)) = value_and_gradient((x, w) -> sum_along(im2col_conv2d(x, w; stride, padding)), x, w)
		(_, (ex, ew)) = value_and_gradient((x, w) -> sum_along(conv2d(x, w; stride, padding)), x, w)
		@assert gx ≈ ex && gw ≈ ew "Gradients, stride $(stride), padding $(padding)"
	end
	println("  ✓ col2im is im2col's transpose; convolutions and gradients as Module 09's")
	@assert try im2col_conv2d(randn(Float32, 5, 5, 2, 1), randn(Float32, 3, 3, 3, 1)); false catch e
		e isa DimensionMismatch end
	@assert try col2im(zeros(Float32, 4, 3), (3, 3, 1, 1), 2); false catch e; e isa DimensionMismatch end
	println("✅ Convolution by im2col works correctly!")
end

test_unit_im2col()

# %% [markdown]
#=
## 🏗️ Implementation: Accelerating a Network

`Accelerated(layer)` wraps a `Linear` or a `Conv2d`: the same layer, the same parameters, its product by
`blas_matmul` or its convolution by `im2col_conv2d`. `accelerate(model)` wraps every such layer of a `Sequential`, and
leaves the rest as they were. The parameters of the original serve the accelerated model unchanged.
=#

# %% export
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
	# BEGIN SOLUTION
	y = blas_matmul(ps.weight, x)
	if layer.use_bias
		y = add(y, ps.bias)
	end
	return layer.activation(y), st
	# END SOLUTION
end

function (a::Accelerated{<:Conv2d})(x, ps, st)
	layer = a.layer
	check_image_batch(x, string(a))
	size(x, 3) == layer.in_channels || throw(DimensionMismatch(
		"$(a) expects $(layer.in_channels) channels, got $(size(x, 3))"))
	# TODO: Module 09's Conv2d, with im2col_conv2d for conv2d.
	# BEGIN SOLUTION
	y = im2col_conv2d(x, ps.weight; layer.stride, layer.padding)
	if layer.use_bias
		y = add(y, reshape_to(ps.bias, 1, 1, :))
	end
	return layer.activation(y), st
	# END SOLUTION
end

"""
    accelerate(model)

`model` with every `Linear` and `Conv2d` layer `Accelerated`, inside a `Sequential` too; any other layer as it was.
"""
accelerate(layer::Union{Linear, Conv2d}) = Accelerated(layer)
accelerate(model::Sequential) = Sequential(map(accelerate, model.layers)...)
accelerate(other) = other

# %% [markdown]
#=
### 🧪 Unit Test: Accelerating a Network

**What we're testing**: a chain of `Linear` layers and Module 09's `simple_cnn`, accelerated: the same parameters,
the same outputs, the same gradients, and the same counts
**Why it matters**: an accelerated model must be the same model
**Expected**: equal to rounding
=#

# %% test
function test_unit_accelerate()
	println("🧪 Unit Test: Accelerating a Network...")
	rng = Xoshiro(4)
	cases = ((Sequential(Linear(10 => 16, relu), Linear(16 => 3)), randn(rng, Float32, 10, 5)),
		(simple_cnn(), randn(rng, Float32, 32, 32, 3, 2)))
	for (model, x) in cases
		fast = accelerate(model)
		@assert count(layer -> layer isa Accelerated, fast.layers) == count(l -> l isa Union{Linear, Conv2d}, model.layers)
		ps, st = setup(Xoshiro(5), model)
		@assert parameter_count(fast) == parameter_count(model)
		@assert first(fast(x, ps, st)) ≈ first(model(x, ps, st)) "The same outputs, with the same parameters"
		(_, (g,)) = value_and_gradient(p -> sum_along(first(fast(x, p, st))), ps)
		(_, (e,)) = value_and_gradient(p -> sum_along(first(model(x, p, st))), ps)
		@assert all(pair -> pair[1] ≈ pair[2], zip(parameter_arrays(g), parameter_arrays(e))) "Gradients"
	end
	println("  ✓ A chain of Linear layers and simple_cnn")
	@assert accelerate(relu) === relu
	@assert try Accelerated(Linear(3 => 2))(randn(Float32, 4, 1), first(setup(rng, Linear(3 => 2))), NamedTuple());
		false catch e; e isa DimensionMismatch end
	println("✅ Accelerating a network works correctly!")
end

test_unit_accelerate()

# %% [markdown]
#=
## 🔧 Integration: The Same Network, Trained Faster

The network of Modules 15 and 16: three `Linear` layers on 10 classes of points in 32 dimensions. The same 100 steps
of Adam, from the same parameters, on your layers and on accelerated ones: the time of each, and the losses they end
at.
=#

# %%
function make_clouds(rng, n; classes = 10, dimensions = 32, spread = 1.6f0)
	centres = randn(Xoshiro(100), Float32, dimensions, classes)
	labels = rand(rng, 1:classes, n)
	return centres[:, labels] .+ spread .* randn(rng, Float32, dimensions, n), labels
end

function train_timed(model, steps; batch = 64, seed = 102)
	ps, st = setup(Xoshiro(101), model)
	optimiser = setup(Adam(0.003f0), ps)
	rng = Xoshiro(seed)
	loss = 0.0f0
	start = time_ns()
	for _ in 1:steps
		x, labels = make_clouds(rng, batch)
		loss, (gradient,) = value_and_gradient(p -> cross_entropy_loss(first(model(x, p, st)), labels), ps)
		update!(optimiser, ps, gradient)
	end
	return (; seconds = (time_ns() - start) / 1e9, loss = Float32(loss[]))
end

function train_both()
	model = Sequential(Linear(32 => 128, relu), Linear(128 => 128, relu), Linear(128 => 10))
	train_timed(model, 2)
	train_timed(accelerate(model), 2)
	slow, fast = train_timed(model, 100), train_timed(accelerate(model), 100)
	println("Your layers:        ", round(slow.seconds; digits = 2), " s for 100 steps, final loss ", slow.loss)
	println("Accelerated layers: ", round(fast.seconds; digits = 2), " s for 100 steps, final loss ", fast.loss)
	println(round(slow.seconds / fast.seconds; digits = 1), " times faster")
end

train_both()

# %% [markdown]
#=
## 📊 Systems Analysis: Each Step, Measured

### From Loop to BLAS

Square products of sizes 64, 256 and 512 by each method: GFLOP/s, $2n^3$ operations over the fastest of several runs.
BLAS is measured on one thread and on all the threads it has.
=#

# %%
function analyze_products()
	threads = BLAS.get_num_threads()
	println("📊 From Loop to BLAS (GFLOP/s; BLAS has ", threads, " threads)")
	println(rpad("n", 6), lpad("Module 01", 11), lpad("Reordered", 11), lpad("Tiled", 9), lpad("BLAS, 1", 10),
		lpad("BLAS, all", 11))
	for n in (64, 256, 512)
		a, b = randn(Xoshiro(10), Float32, n, n), randn(Xoshiro(11), Float32, n, n)
		rate(f; iterations = 5) = 2n^3 / (measure_latency(f; warmup = 1, iterations).minimum / 1000) / 1e9
		loop = rate(() -> matmul(a, b); iterations = n >= 512 ? 2 : 5)
		reordered, tiled = rate(() -> matmul_reordered(a, b)), rate(() -> tiled_matmul(a, b))
		BLAS.set_num_threads(1)
		one_thread = rate(() -> blas_matmul(a, b); iterations = 20)
		BLAS.set_num_threads(threads)
		all_threads = rate(() -> blas_matmul(a, b); iterations = 20)
		println(rpad(n, 6), lpad(round(loop; digits = 2), 11), lpad(round(reordered; digits = 2), 11),
			lpad(round(tiled; digits = 2), 9), lpad(round(one_thread; digits = 1), 10),
			lpad(round(all_threads; digits = 1), 11))
	end
end

analyze_products()

# %% [markdown]
#=
**What the measurement shows**: Module 01's loop ran at 1.7 to 3.2 GFLOP/s. Reordered, the same operations with `i` innermost,
`@inbounds` and `@simd`, it ran at 13.6 to 16.8: 4 to 10 times faster, from the order of memory and vector
instructions alone. Tiles of 64 gained nothing (11.6 to 14.1): at these sizes the reordered loop's columns already
suit the caches, and a tile is only one of BLAS's devices. BLAS on one thread reached 46 to 56 GFLOP/s, three to four
times the reordered loop, with its packed blocks and an inner kernel written for the processor; on its 4 threads, 172
at $n = 256$ and 199 at 512, while at 64 the threads did not help (52.6 both): too little work to share. From Module
01 to BLAS at 512: 117 times.
=#

# %% [markdown]
#=
### Fusion: Bytes, and Operations

Two chains on 4 million numbers (16.8 MB): the tanh GELU, unfused and fused, beside Module 02's `gelu` (its sigmoid
form, by `map`: one pass); and a cheap chain, a scale, a shift and a ReLU, `max(γx + β, 0)`, as after a normalisation,
unfused (three arrays) and fused. The time, the bytes allocated, and the bandwidth against a plain copy, which reads
and writes each byte once and computes nothing.
=#

# %%
function analyze_fusion()
	println("📊 Fusion (4,194,304 numbers, 16.8 MB)")
	x = randn(Xoshiro(20), Float32, 2^22)
	target = similar(x)
	γ, β = 1.5f0, -0.2f0
	function unfused_affine_relu(x)
		scaled = γ .* x
		shifted = scaled .+ β
		return max.(shifted, 0.0f0)
	end
	fused_affine_relu(x) = @. max(γ * x + β, 0.0f0)
	println(rpad("Version", 30), lpad("Time (ms)", 11), lpad("Allocated (MB)", 16), lpad("GB/s", 8))
	for (name, f) in (("Module 02's gelu (map)", gelu), ("Tanh GELU, unfused", unfused_gelu),
			("Tanh GELU, fused", fused_gelu), ("Scale, shift, ReLU, unfused", unfused_affine_relu),
			("Scale, shift, ReLU, fused", fused_affine_relu), ("A copy, for comparison", y -> copyto!(target, y)))
		ms = measure_latency(() -> f(x); warmup = 2, iterations = 20).minimum
		println(rpad(name, 30), lpad(round(ms; digits = 2), 11),
			lpad(round(measure_allocations(() -> f(x)) / 1e6; digits = 1), 16),
			lpad(round(2sizeof(x) / (ms / 1000) / 1e9; digits = 1), 8))
	end
	println("(GB/s counts the 2 × 16.8 MB that one pass must read and write)")
	tanh_ms = measure_latency(() -> tanh.(x); warmup = 2, iterations = 20).minimum
	println("tanh alone, on the same numbers: ", round(tanh_ms; digits = 2), " ms")
end

analyze_fusion()

# %% [markdown]
#=
**What the measurement shows**: fusion cut the bytes of the tanh GELU from 151.0 MB to 16.8 MB, nine arrays to one, and not
its time: 49.6 ms unfused, 56.0 fused. `tanh` alone took 44.9 ms: the chain is bound by its arithmetic, a `tanh` being
tens of operations, and moving bytes was never its cost. Module 02's sigmoid form, an `exp` and a division, took
22.4 ms. The scale, shift and ReLU, three cheap operations a number, are bound by memory: fused, 0.65 ms and
51.4 GB/s, 89% of a plain copy's 57.9; unfused, 2.26 ms, 3.5 times slower, with three arrays allocated and filled.
=#

# %% [markdown]
#=
### Convolution: Loops Against One Product

The two convolutions of Module 09's `simple_cnn`, on a batch of 32 images: Module 09's `conv2d`, and `im2col_conv2d`,
with its two parts timed alone (the lowering, and the product on the columns); "faster" compares the whole of each.
The memory of the columns against the input's: the price of the lowering.
=#

# %%
function analyze_convolution()
	println("📊 Convolution (a batch of 32)")
	println(rpad("Layer", 22), lpad("conv2d (ms)", 13), lpad("im2col (ms)", 13), lpad("product (ms)", 14),
		lpad("Faster", 8), lpad("Columns ÷ input", 17))
	for (name, x, w) in (("3 → 16, 32 × 32", randn(Xoshiro(30), Float32, 32, 32, 3, 32), randn(Xoshiro(31), Float32, 3, 3, 3, 16)),
			("16 → 32, 16 × 16", randn(Xoshiro(32), Float32, 16, 16, 16, 32), randn(Xoshiro(33), Float32, 3, 3, 16, 32)))
		loops = measure_latency(() -> conv2d(x, w; padding = 1); warmup = 1, iterations = 3).minimum
		lowering = measure_latency(() -> im2col(x, 3; padding = 1); warmup = 1, iterations = 10).minimum
		whole = measure_latency(() -> im2col_conv2d(x, w; padding = 1); warmup = 1, iterations = 10).minimum
		cols = im2col(x, 3; padding = 1)
		filters = permutedims(reshape(w, :, size(w, 4)))
		product = measure_latency(() -> blas_matmul(filters, cols); warmup = 1, iterations = 10).minimum
		println(rpad(name, 22), lpad(round(loops; digits = 1), 13), lpad(round(lowering; digits = 2), 13),
			lpad(round(product; digits = 2), 14), lpad(string(round(loops / whole; digits = 1), "×"), 8),
			lpad(round(sizeof(cols) / sizeof(x); digits = 1), 17))
	end
end

analyze_convolution()

# %% [markdown]
#=
**What the measurement shows**: the first convolution took 26.9 ms in Module 09's loops and 1.8 ms by im2col (15.2 times
faster); the second, 66.1 ms and 1.7 ms (38.4 times). Lowered, the cost moved: the product on the columns took 0.25 and
0.37 ms, the lowering itself 1.48 and 1.51 ms, so copying the windows cost 4 to 6 times the arithmetic. The columns
took 9 times the input's memory, a copy of each pixel for each position of the $3 \times 3$ kernel. Production
libraries lower inside the product (implicit GEMM), and never write the columns.
=#

# %% [markdown]
#=
### Training, Accelerated

A training step (forward and backward) of the `Linear` network on 256 points and of `simple_cnn` on 32 images, on
your layers and accelerated: the median time, and where the accelerated step's time now goes.
=#

# %%
function analyze_training_step()
	println("📊 A Training Step")
	println(rpad("Network", 30), lpad("Yours (ms)", 12), lpad("Accelerated (ms)", 18), lpad("Faster", 8))
	classifier = Sequential(Linear(32 => 128, relu), Linear(128 => 128, relu), Linear(128 => 10))
	x, labels = make_clouds(Xoshiro(40), 256)
	images, classes = randn(Xoshiro(41), Float32, 32, 32, 3, 32), rand(Xoshiro(42), 1:10, 32)
	for (name, model, input, target, iterations) in (("Linear network, 256 points", classifier, x, labels, 10),
			("simple_cnn, 32 images", simple_cnn(), images, classes, 3))
		ps, st = setup(Xoshiro(43), model)
		step(m) = () -> value_and_gradient(p -> cross_entropy_loss(first(m(input, p, st)), target), ps)
		yours = measure_latency(step(model); warmup = 1, iterations).median
		fast = measure_latency(step(accelerate(model)); warmup = 1, iterations = 10).median
		println(rpad(name, 30), lpad(round(yours; digits = 1), 12), lpad(round(fast; digits = 1), 18),
			lpad(string(round(yours / fast; digits = 1), "×"), 8))
	end
	cnn = accelerate(simple_cnn())
	ps, st = setup(Xoshiro(44), cnn)
	y = first(cnn.layers[1](images, ps.layer_1, st.layer_1))
	convolution = measure_latency(() -> im2col_conv2d(images, ps.layer_1.weight; padding = 1); warmup = 1, iterations = 10).median
	bias = measure_latency(() -> add(y, reshape_to(ps.layer_1.bias, 1, 1, :)); warmup = 1, iterations = 10).median
	activation = measure_latency(() -> relu(y); warmup = 1, iterations = 10).median
	println("The accelerated first convolution's forward pass: ", round(convolution; digits = 2), " ms for the ",
		"convolution, ", round(bias; digits = 2), " ms for Module 01's add of the bias, ", round(activation; digits = 2),
		" ms for the ReLU")
end

analyze_training_step()

# %% [markdown]
#=
**What the measurement shows**: a training step of the `Linear` network on 256 points went from 15.1 to 0.9 ms (16.6 times
faster); of `simple_cnn` on 32 images, from 354.7 to 32.1 ms (11.0 times). In the accelerated network the first
convolution's forward pass took 1.59 ms, and adding its bias by Module 01's `add` took 1.72 ms: more than the
convolution. Module 01's elementwise loop, which finds the source of each element by its index to broadcast, is now
the slow part: Amdahl's law again. The integration's 100 steps took 0.37 s against 0.05 s, and ended at losses
0.30308366 and 0.30308363: the same training, to the seventh digit.
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again; then a network of both kinds, accelerated and trained for a few steps alongside its original
from the same parameters: the two must stay together, step after step.
=#

# %% test
function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_products()
	test_unit_fusion()
	test_unit_im2col()
	test_unit_accelerate()
	println("Running integration scenarios...")
	model = Sequential(Conv2d((3, 3), 2 => 4, relu; padding = 1), x -> reshape_to(x, :, size(x, 4)), Linear(4 * 6 * 6 => 3))
	fast = accelerate(model)
	ps, st = setup(Xoshiro(50), model)
	twin = deepcopy(ps)
	x, labels = randn(Xoshiro(51), Float32, 6, 6, 2, 8), rand(Xoshiro(52), 1:3, 8)
	slow_optimiser, fast_optimiser = setup(Adam(0.01f0), ps), setup(Adam(0.01f0), twin)
	for _ in 1:5
		slow_loss, (g,) = value_and_gradient(p -> cross_entropy_loss(first(model(x, p, st)), labels), ps)
		fast_loss, (h,) = value_and_gradient(p -> cross_entropy_loss(first(fast(x, p, st)), labels), twin)
		@assert isapprox(slow_loss[], fast_loss[]; rtol = 1.0e-4)
		update!(slow_optimiser, ps, g)
		update!(fast_optimiser, twin, h)
	end
	@assert all(pair -> isapprox(pair[1], pair[2]; rtol = 1.0e-3),
		zip(parameter_arrays(ps), parameter_arrays(twin)))
	println("  ✓ A convolutional network and its accelerated twin, trained together, stayed together")
	println("🎉 ALL TESTS PASSED! Module 17 is complete.")
end

test_module()

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: Why the Loop Was Slow

**Question**: your reordered loop changed no operation of Module 01's, only their order. Why did that alone make it
several times faster?

**Consider**:
- A cache line holds 16 Float32: reading along a row of a column-major array uses one of them
- With `i` innermost and the bounds checks gone, the compiler issues vector multiply-adds over several `i` at once
- 📊's table: compare the reordered column with the first

### Question 2: Tiling, in Julia and in BLAS

**Question**: your tiled loop barely beat the reordered one, or lost to it, while BLAS ran far ahead. What does BLAS
do that a tile of 64 does not?

**Consider**:
- Several levels of blocks, for the registers, the first-level and the second-level caches
- Packing: the blocks copied into contiguous buffers in the order the inner kernel reads them
- An inner kernel written for the processor, which keeps a block of `c` in registers for the whole loop over `k`

### Question 3: When Fusion Saves Time

**Question**: in 📊, fusing the tanh GELU cut its bytes ninefold and not its time, while fusing the scale, shift and
ReLU cut both. Why?

**Consider**:
- A `tanh` costs tens of operations: the GELU does far more arithmetic than its 8 bytes a number need, and is bound
  by its operations, not by memory; 📊 timed `tanh` alone
- The scale, shift and ReLU do three operations for 8 bytes: well below the ridge, bound by memory, so its time is its
  bytes
- Module 14's roofline decides which: fusion helps the operations on the left of the ridge

### Question 4: im2col's Price

**Question**: im2col copies each pixel up to 9 times. When is that worth it, and when not?

**Consider**:
- The copy is moved bytes; the product it enables runs near the peak
- Large images and few channels make the columns large against the work; a $1 \times 1$ convolution is already a product
- Production libraries convolve without materialising the columns (implicit GEMM), or by FFT or Winograd for some
  kernel sizes

After these, consider: what surprised you most? Which part of the step is now the slowest?
=#

# %% [markdown]
#=
## ⭐ Aha Moment: The Same Mathematics, Faster

**What you built:** products in memory order, in tiles and by BLAS; fused elementwise operations; convolution as one
product; and `accelerate`, which runs a network on them.

**Why it matters:** the accelerated network computes what yours does, with the same parameters, and trains many
times faster.
=#

# %%
function demo_acceleration()
	println("🎯 AHA MOMENT: The Same Mathematics, Faster")
	a, b = randn(Xoshiro(60), Float32, 512, 512), randn(Xoshiro(61), Float32, 512, 512)
	yours = measure_latency(() -> matmul(a, b); warmup = 1, iterations = 2).minimum
	blas = measure_latency(() -> blas_matmul(a, b); warmup = 1, iterations = 20).minimum
	println("A 512 × 512 product: your matmul ", round(yours; digits = 1), " ms, BLAS ", round(blas; digits = 2), " ms: ",
		round(Int, yours / blas), " times faster, the largest difference ",
		maximum(abs, matmul(a, b) - blas_matmul(a, b)))
	model = Sequential(Linear(32 => 128, relu), Linear(128 => 128, relu), Linear(128 => 10))
	slow, fast = train_timed(model, 100), train_timed(accelerate(model), 100)
	println("100 training steps: ", round(slow.seconds; digits = 2), " s against ", round(fast.seconds; digits = 2),
		" s; final losses ", slow.loss, " and ", fast.loss)
	println("✨ Same parameters, same answers, a fraction of the time!")
end

demo_acceleration()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Acceleration

Congratulations! You have closed most of the gap between your framework and the machine.

### Key Accomplishments
- `matmul_reordered` and `tiled_matmul`: memory order, vector instructions and blocks
- `blas_matmul`, with its rule, for matrices and batches
- `unfused_gelu` and `fused_gelu`: the same formula, nine arrays against one
- `im2col`, `col2im` and `im2col_conv2d`, with its rule
- `Accelerated` and `accelerate`: a network on BLAS, with the same parameters
- All tests pass (`test_module()`), up to a network trained beside its accelerated twin

### Systems Insights Discovered
- **Products**: reordering Module 01's loop gave 4 to 10 times; tiles of 64 nothing more; BLAS 117 times at 512, on 4 threads
- **Fusion**: a chain bound by memory ran 3.5 times faster fused, at 89% of a copy's bandwidth; the tanh GELU, bound by tanh, did not
- **Convolution**: im2col made the convolutions 15 and 38 times faster, at 9 times the input's memory; the lowering then cost more than the product
- **Training**: training steps 11 and 17 times faster, the same losses to the seventh digit; Module 01's add of a bias then took longer than the convolution

### Ready for Next Steps
Your framework's products now run near the machine's peak.

**Next**: Module 18 removes work instead of speeding it up: a language model that generates a token recomputes all
the tokens before it, and a cache of their keys and values ends that.
=#
