# Module 15 of Spinther: Quantisation.
# The source of notebooks/15_quantisation.ipynb, src/quantisation.jl and test/modules/15_quantisation.jl, written from
# it by scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 15: Quantisation

Welcome to Module 15! Module 14 measured where a model's bytes go. You are about to make them fewer: each weight stored
in one byte where it took four, the numbers of a 32-bit float rounded onto 256 integer levels, and the arithmetic of a
layer done on those integers.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 15: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: Layers and `Sequential` (Module 03), training (Modules 06 to 08), and the instruments of Module 14:
`parameter_bytes`, `measure_latency`, `count_flops`.
**You'll Build**: `quantisation_parameters`, `quantise_int8` and `dequantise` with one range for a tensor or one for
each row, `integer_matmul` on 8-bit codes, the layer `QuantisedLinear`, `input_ranges` for calibration, and
`quantise_model`.
**You'll Enable**: Models four times smaller in memory, measured; Module 16 removes weights where this module shortens
them, and Module 19 compares the two.

**Connection Map**:
```
Profiling (14) → Quantisation (15) → Compression (16)
measure bytes    fewer bits a weight   fewer weights
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Map a range of real numbers onto the 256 codes of an `Int8` by a scale and a zero point, and back
2. Measure the error of rounding: its bound, its signal-to-noise ratio, and how outliers stretch it
3. Choose one range for a whole tensor or one for each row, and measure what each costs
4. Multiply 8-bit codes in integer arithmetic, and calibrate the range of a layer's inputs on sample data
5. Quantise a trained network, and measure its bytes, its accuracy and its speed against the original
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/15_quantisation.ipynb`.
**Building Side:** The same code is in the package, in `src/quantisation.jl`.

```julia
using Spinther   # quantise_int8, dequantise, QuantisedLinear, quantise_model, and Modules 01 to 14
```

**Why this matters:**
- **Learning:** quantisation is the most used of the compressions: almost every model served on a telephone, and many
  served in data centres, run with 8-bit or 4-bit weights
- **Building:** a quantised layer is a `Layer` like any other: `Sequential` runs it, and Module 14's `parameter_bytes`
  and `measure_latency` measure it
- **Comparison:** TinyTorch's tensors hold only 32-bit floats, so its codes are simulated in them, and its saving is
  computed. Julia has `Int8` arrays: here the codes are stored in one byte each, the saving is what `sizeof` reports,
  and the layer can multiply the codes as integers. PyTorch's `torch.ao.quantization` gives the same pieces for
  deployment
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: Modules 03 (Layers), 06 to 07 (Autograd, Optimisers) and 14 (Profiling).

**External Dependencies**: Julia's standard library `Random`.

**Spinther Dependencies**: `Layer`, `Linear`, `Sequential`, `setup`, `apply`, `parameter_count` and the walk of
parameters behind `parameter_arrays` of Module 03, `matmul` of Module 01, `relu` of Module 02, `value_and_gradient`,
`cross_entropy_loss`, `Adam` and `update!` to train the network this module quantises, and `parameter_bytes`,
`measure_latency` and `count_flops` of Module 14. All from the package.

**Dependency Flow**:
```
a Float32 array → quantisation_parameters → quantise_int8 → QuantisedArray (Int8 codes, scale, zero point)
a Linear layer + its parameters ──────────────────────────→ QuantisedLinear ──→ integer_matmul
a Sequential + calibration batches → input_ranges ────────→ quantise_model
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **10.3 Numerical Precision: Changing How Values Are Stored** (p. 560) and **10.3.1 Numerical formats** (p. 561): the
  formats from 32-bit floats to 4-bit integers, and what each keeps of a number.
- **10.3.2 Precision and energy** (p. 564): what a byte moved costs against an operation.
- **10.3.3 Quantisation methods** (p. 566): post-training quantisation, its calibration (Algorithm 10.1, p. 569), the
  affine map with its scale and zero point (Napkin Math 10.1, p. 571), and ranges for each channel (p. 572).
- **10.3.4 Extreme quantisation** (p. 577) and **10.3.5 When fewer bits run faster** (p. 578): binary and ternary
  weights, and why fewer bits save time only on hardware that computes in them.
=#

# %% [markdown]
#=
Your code uses earlier modules' functions; it imports them from the package, so that this module works whether or not
you finished those.
=#

# %%
using Spinther: Layer, Linear, Sequential, setup, apply, parameter_arrays, matmul, relu
using Spinther: value_and_gradient, cross_entropy_loss, Adam, update!
using Spinther: parameter_bytes, measure_latency
import Spinther: parameter_count, count_flops, collect_arrays!
using Random

# %% export
export quantisation_parameters, quantise_codes, QuantisedArray, quantise_int8, dequantise, relative_error, sqnr
export integer_matmul, QuantisedLinear, quantise, input_ranges, quantise_model

# %% [markdown]
#=
## 💡 Introduction: Why Quantise?

A model of 7 billion parameters in 32-bit floats takes 28 GB: more than most graphics cards, and every token generated
reads all of it. Module 14's roofline gave the reason it matters: a layer run on one input at a time is bound by
memory, so its time is the time to read its weights. Fewer bytes a weight are fewer bytes read.

| Format | Bytes | Levels | 7 billion parameters |
|:---|:---|:---|:---|
| Float32 | 4 | about $4 \times 10^9$ | 28 GB |
| Float16, BFloat16 | 2 | about 65,000 | 14 GB |
| Int8 | 1 | 256 | 7 GB |
| Int4 | 0.5 | 16 | 3.5 GB |

Trained weights rarely need the precision of a float: a weight of 0.0731 and one of 0.0729 do the same work. Rounding
them to one of 256 levels is the bet, and this module measures when it pays.
=#

# %% [markdown]
#=
## 📐 Foundations: The Affine Map

### Scale and Zero Point

A range of real numbers $[\alpha, \beta]$ is mapped onto the codes of an `Int8`, $[-128, 127]$:
$$q = \mathrm{clamp}\left(\mathrm{round}\left(\frac{x}{s}\right) + z,\; -128,\; 127\right) \qquad \hat{x} = s\,(q - z)$$
The **scale** $s$ is the step between two neighbouring levels; the **zero point** $z$ is the code that stands for 0:
$$s = \frac{\beta - \alpha}{255} \qquad z = \mathrm{round}\left(-128 - \frac{\alpha}{s}\right)$$
The range is first widened to hold 0, $\alpha \le 0 \le \beta$, so that 0 has a code of its own and comes back as
exactly 0: padding, a ReLU's zeros and a pruned weight stay zeros. Without it, the outputs of a ReLU, all at or above
0, would put $z$ outside the codes.

| Kind | Scale | Zero point | Used for |
|:---|:---|:---|:---|
| **Asymmetric** (affine) | $(\beta - \alpha) / 255$ | as above | activations after a ReLU, all one sign |
| **Symmetric** | $\max(\lvert\alpha\rvert, \lvert\beta\rvert) / 127$ | 0 | weights, centred at 0; no zero point to subtract |

### The Error of Rounding

Each value moves at most half a step: $|x - \hat{x}| \le s/2$, unless it was outside the range and was clamped. If the
errors are spread evenly over $[-s/2, s/2]$, their mean square is $s^2/12$, and the signal-to-quantisation-noise ratio of
a signal spread evenly over its range is
$$\mathrm{SQNR} = 10 \log_{10} \frac{\text{mean of } x^2}{\text{mean of } (x - \hat{x})^2} \approx 6.02\,b \text{ dB}$$
for $b$ bits: each bit halves the step and gains 6 dB. (The textbooks' $6.02b + 1.76$ is for a sine wave.) Trained
weights are not spread evenly: they bunch near 0, with a few far out, and the few set the range. 📊 measures both.

### One Range for a Tensor, or One for Each Row

A `Linear` layer's weight is $(out, in)$: each row makes one output. With one range for the tensor, one row of large
weights widens the step for all the others. With one range for each row (each output channel), each row gets the step
its own weights need, at a cost of one scale and one zero point a row: 8 bytes for a row of `in` codes.

### Multiplying Codes

With $\hat{W}_{ik} = s_w (q_{ik} - z_w)$ and $\hat{x}_{kj} = s_x (p_{kj} - z_x)$:
$$\sum_k \hat{W}_{ik}\,\hat{x}_{kj} = s_w\, s_x \sum_k (q_{ik} - z_w)(p_{kj} - z_x)$$
The sum is of integers, accumulated in `Int32` (each product is at most $255^2$, so $2^{31} / 255^2 \approx 33{,}000$
terms fit); one multiplication by $s_w s_x$ at the end gives the real result. Hardware with 8-bit multiply-adds does the
sum several times faster than in floats; the weights stay codes all the way.
=#

# %% [markdown]
#=
## 🏗️ Implementation: Scale, Zero Point, Codes

`quantisation_parameters(low, high)` gives the scale and zero point of a range; `quantise_codes` rounds and clamps an
array with them. A range of only zeros has nothing to scale: its scale is 1, its zero point 0.
=#

# %% export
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
	# BEGIN SOLUTION
	low, high = min(low, 0), max(high, 0)
	low == high && return (1.0f0, Int32(0))
	symmetric && return (Float32(max(-low, high) / 127), Int32(0))
	scale = (high - low) / 255
	return (Float32(scale), Int32(clamp(round(Int, -128 - low / scale), -128, 127)))
	# END SOLUTION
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
	# BEGIN SOLUTION
	return Int8.(clamp.(round.(Int32, x ./ scale) .+ zero_point, -128, 127))
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Scale and Zero Point

**What we're testing**: the asymmetric and symmetric parameters of a range, a range of one sign, a range of zeros, a
range with a NaN; codes that clamp, and 0 that lands on the zero point
**Why it matters**: every code of the module is made with these two numbers
**Expected**: $[-1, 2]$ gives a scale of 3/255 and a zero point of -43; $[0.5, 2]$ is widened to $[0, 2]$, zero point
-128
=#

# %% test
using Random: Xoshiro

function test_unit_quantisation_parameters()
	println("🧪 Unit Test: Scale and Zero Point...")
	@assert quantisation_parameters(-1, 2) == (Float32(3 / 255), Int32(-43))
	@assert quantisation_parameters(-1, 2; symmetric = true) == (Float32(2 / 127), Int32(0))
	@assert quantisation_parameters(0.5, 2) == (Float32(2 / 255), Int32(-128)) "Widened to [0, 2]"
	@assert quantisation_parameters(-3, -1) == (Float32(3 / 255), Int32(127)) "Widened to [-3, 0]"
	@assert quantisation_parameters(0, 0) == (1.0f0, Int32(0))
	@assert try quantisation_parameters(NaN, 1); false catch e; e isa ArgumentError end
	println("  ✓ Parameters of a range")
	scale, zero_point = quantisation_parameters(-1, 2)
	codes = quantise_codes(Float32[-1, 0, 2, 5, -9], scale, zero_point)
	@assert codes == Int8[-128, -43, 127, 127, -128] "0 on the zero point; 5 and -9 clamped"
	@assert eltype(codes) == Int8
	@assert quantise_codes(Float32[1 1; 2 2], Float32[1, 2], Int32[0, 0]) == Int8[1 1; 1 1] "A scale for each row"
	println("  ✓ Codes")
	println("✅ Scale and zero point work correctly!")
end

test_unit_quantisation_parameters()

# %% [markdown]
#=
## 🏗️ Implementation: Quantised Arrays

A `QuantisedArray` holds the codes, an `Int8` array of the same size as the floats, with its scales and zero points:
one of each for the whole array, or one for each row. `quantise_int8` makes it; `dequantise` gives back floats,
$s(q - z)$. The scales and zero points are vectors in both cases, of length 1 or of the number of rows, so that the
same broadcast serves both.
=#

# %% export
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
	# BEGIN SOLUTION
	ranges = per_row ? [extrema(view(x, i, :)) for i in axes(x, 1)] : [extrema(x)]
	parameters = [quantisation_parameters(low, high; symmetric) for (low, high) in ranges]
	scale, zero_point = first.(parameters), last.(parameters)
	return QuantisedArray(quantise_codes(x, scale, zero_point), scale, zero_point)
	# END SOLUTION
end

"""
    dequantise(q::QuantisedArray)

The Float32 values the codes stand for: `scale × (code - zero_point)`.
"""
function dequantise(q::QuantisedArray)
	# TODO: One broadcast.
	# BEGIN SOLUTION
	return (q.codes .- q.zero_point) .* q.scale
	# END SOLUTION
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

# %% [markdown]
#=
### 🧪 Unit Test: Quantised Arrays

**What we're testing**: the codes of a small matrix, the bound of half a step, an exact zero, the bytes, a range for
each row against one for the matrix, and the errors that the type refuses
**Why it matters**: these arrays are the weights of every quantised layer
**Expected**: codes from -128 to 127; an error at most half a step; 0 back as 0; one byte a code
=#

# %% test
function test_unit_quantise_int8()
	println("🧪 Unit Test: Quantised Arrays...")
	x = Float32[-1 0 2; 0.5 1.5 -0.5]
	q = quantise_int8(x)
	@assert q.codes isa Matrix{Int8} && extrema(q.codes) == (-128, 127)
	@assert q.scale == [Float32(3 / 255)] && q.zero_point == Int32[-43]
	x̂ = dequantise(q)
	@assert x̂ isa Matrix{Float32} && maximum(abs, x - x̂) <= q.scale[1] / 2 + 1.0f-6 "Within half a step"
	@assert x̂[1, 2] == 0 "0 comes back as 0"
	@assert sizeof(q.codes) == 6 && sizeof(x) == 24 "One byte a code, against four"
	println("  ✓ One range for the matrix")
	rows = Float32[0.01 -0.02 0.03; 10 -20 30]
	tensor, row = quantise_int8(rows), quantise_int8(rows; per_row = true)
	@assert length(row.scale) == 2 && length(tensor.scale) == 1
	@assert relative_error(rows[1, :], dequantise(row)[1, :]) < 0.02 "The small row keeps its precision"
	@assert relative_error(rows[1, :], dequantise(tensor)[1, :]) > 0.5 "One range: the small row rounds to almost nothing"
	@assert sqnr(rows, dequantise(row)) > sqnr(rows, dequantise(tensor))
	println("  ✓ A range for each row")
	symmetric = quantise_int8(x; symmetric = true)
	@assert symmetric.zero_point == Int32[0] && maximum(abs, symmetric.codes) == 127
	@assert try quantise_int8(zeros(Float32, 2, 2, 2); per_row = true); false catch e; e isa ArgumentError end
	@assert try QuantisedArray(zeros(Int8, 3, 2), Float32[1, 1], Int32[0, 0]); false catch e; e isa DimensionMismatch end
	@assert relative_error(Float32[3, 4], Float32[3, 4]) == 0 && isinf(sqnr(Float32[3, 4], Float32[3, 4]))
	println("  ✓ Symmetric codes, and the errors refused")
	println("✅ Quantised arrays work correctly!")
end

test_unit_quantise_int8()

# %% [markdown]
#=
## 🏗️ Implementation: Multiplying Codes

`integer_matmul(A, a_zero, B, b_zero)` computes $\sum_k (A_{ik} - z_a)(B_{kj} - z_b)$ for codes `A` $(m, K)$ and `B`
$(K, n)$, in `Int32`. `a_zero` has one zero point or one for each row of `A`, as a `QuantisedArray`'s; `b_zero` is
one number. It is Module 01's loop, on integers.
=#

# %% export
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
	# BEGIN SOLUTION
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
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Multiplying Codes

**What we're testing**: the integer product against the same product in floats, with one zero point and with one for
each row, codes at the ends of the range, and shapes that do not fit
**Why it matters**: a sign or an overflow lost here is a wrong output for every input
**Expected**: exactly the float product, which integers of this size represent exactly
=#

# %% test
function test_unit_integer_matmul()
	println("🧪 Unit Test: Multiplying Codes...")
	rng = Xoshiro(1)
	A, B = rand(rng, Int8, 5, 40), rand(rng, Int8, 40, 3)
	for a_zero in (Int32[7], Int32[-3, 0, 12, -128, 127])
		expected = (Float64.(A) .- a_zero) * (Float64.(B) .- 5)
		@assert integer_matmul(A, a_zero, B, 5) == round.(Int32, expected)
	end
	@assert integer_matmul(fill(Int8(-128), 1, 2), Int32[127], fill(Int8(127), 2, 1), -128) == fill(Int32(-2 * 255^2), 1, 1)
	@assert eltype(integer_matmul(A, Int32[0], B, 0)) == Int32
	@assert try integer_matmul(A, Int32[0], A, 0); false catch e; e isa DimensionMismatch end
	@assert try integer_matmul(A, Int32[0, 0], B, 0); false catch e; e isa DimensionMismatch end
	println("✅ Multiplying codes works correctly!")
end

test_unit_integer_matmul()

# %% [markdown]
#=
## 🏗️ Implementation: QuantisedLinear

A `QuantisedLinear` is a `Linear` layer whose weight is a `QuantisedArray`. `quantise(layer, ps)` makes it, with its
parameters `(; weight, bias, input)`:

- **weight**: the codes of the weight, one range for the matrix or one for each row;
- **bias**: kept in Float32. It has `out` numbers against `in × out` weights, and is added once; deployed models keep
  it in `Int32` at the scale $s_w s_x$, the same saving;
- **input**: the scale and zero point of the layer's inputs, from calibration, or `nothing`.

Its forward pass has two modes. Without an input range, the weight is dequantised and multiplied in floats: the
weights are stored in 8 bits, and the arithmetic stays in floats (W8A32, as language models are most often served).
With one, the input is turned into codes with its calibrated range, the product is `integer_matmul`, and its result is
scaled back by $s_w s_x$ (W8A8). Inputs outside the calibrated range are clamped.
=#

# %% export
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
	# BEGIN SOLUTION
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
	# END SOLUTION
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
	# BEGIN SOLUTION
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
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: QuantisedLinear

**What we're testing**: the outputs of both modes against the Float32 layer, the bytes of the parameters counted by
Module 14's `parameter_bytes`, the parameter count, and an input of the wrong size
**Why it matters**: this layer replaces `Linear` in a trained network
**Expected**: outputs within 1% (weights alone) and 3% (weights and inputs) of the original; 2,192 bytes against 8,320
=#

# %% test
function test_unit_quantised_linear()
	println("🧪 Unit Test: QuantisedLinear...")
	layer = Linear(64 => 32, relu)
	ps, st = setup(Xoshiro(2), layer)
	x = randn(Xoshiro(3), Float32, 64, 16)
	y, _ = layer(x, ps, st)
	qlayer, qps = quantise(layer, ps)
	@assert qlayer isa QuantisedLinear && qps.input === nothing && qps.weight.codes isa Matrix{Int8}
	ŷ, _ = qlayer(x, qps, st)
	@assert size(ŷ) == size(y) && relative_error(y, ŷ) < 0.01 "Weights alone: $(relative_error(y, ŷ))"
	println("  ✓ Weights in Int8, arithmetic in Float32")
	clayer, cps = quantise(layer, ps; input_range = extrema(x))
	c, _ = clayer(x, cps, st)
	@assert relative_error(y, c) < 0.03 "Weights and inputs: $(relative_error(y, c))"
	println("  ✓ Weights and inputs in Int8, an integer product")
	@assert parameter_bytes(ps) == 4 * (64 * 32 + 32) == 8320
	@assert parameter_bytes(qps) == 64 * 32 + 4 + 4 + 4 * 32 == 2184 "Codes, one scale, one zero point, the bias"
	@assert parameter_bytes(cps) == 2184 + 8 == 2192 "And the input's scale and zero point"
	@assert parameter_count(qlayer) == parameter_count(layer)
	@assert try qlayer(randn(Float32, 63, 2), qps, st); false catch e; e isa DimensionMismatch end
	println("  ✓ Bytes, parameters, and a wrong input")
	println("✅ QuantisedLinear works correctly!")
end

test_unit_quantised_linear()

# %% [markdown]
#=
## 🏗️ Implementation: Calibration and a Whole Model

To quantise a layer's inputs, its range must be known before the inputs arrive. **Calibration** runs the Float32 model
on a few representative batches and records, for each `Linear` layer, the smallest and largest value of its input
(the textbook's Algorithm 10.1, with the observer of minimum and maximum). `input_ranges` taps the inputs inside a
`Sequential`; `quantise_model` replaces each `Linear` by its `QuantisedLinear`, with its range or without.
=#

# %% export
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
	# BEGIN SOLUTION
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
	# END SOLUTION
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
	# BEGIN SOLUTION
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
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Calibration and a Whole Model

**What we're testing**: the ranges of the inputs of each `Linear` layer of a chain over two batches, `nothing` for a
function, and the quantised chain in both modes
**Why it matters**: these two functions are what a deployment pipeline runs on a trained network
**Expected**: the first layer's range is that of the batches together; after a ReLU, the low end is 0
=#

# %% test
function test_unit_quantise_model()
	println("🧪 Unit Test: Calibration and a Whole Model...")
	model = Sequential(Linear(16 => 32), relu, Linear(32 => 4))
	ps, st = setup(Xoshiro(4), model)
	batches = [randn(Xoshiro(5), Float32, 16, 8), 3 .* randn(Xoshiro(6), Float32, 16, 8)]
	ranges = input_ranges(model, ps, st, batches)
	@assert ranges[1] == extrema(reduce(hcat, batches)) && ranges[2] === nothing
	@assert ranges[3][1] == 0 && ranges[3][2] > 0 "After a ReLU"
	println("  ✓ The ranges of the inputs")
	x = randn(Xoshiro(7), Float32, 16, 20)
	y, _ = model(x, ps, st)
	for calibration in (nothing, batches), per_row in (false, true)
		qmodel, qps = quantise_model(model, ps, st; per_row, calibration)
		@assert qmodel.layers[1] isa QuantisedLinear && qmodel.layers[2] === relu && qmodel.layers[3] isa QuantisedLinear
		@assert (qps.layer_1.input === nothing) == (calibration === nothing)
		@assert length(qps.layer_1.weight.scale) == (per_row ? 32 : 1)
		ŷ, _ = qmodel(x, qps, st)
		@assert relative_error(y, ŷ) < 0.05 "$(calibration === nothing ? "W8" : "W8A8"), per_row = $(per_row)"
	end
	println("  ✓ A chain quantised, by weights alone and with inputs, by tensor and by row")
	println("✅ Calibration and a whole model work correctly!")
end

test_unit_quantise_model()

# %% [markdown]
#=
## 🔧 Integration: Quantising a Trained Network

A network trained here: 10 classes of points in 32 dimensions, each class a cloud around its own centre. The helpers
make the data and train a `Sequential` of three `Linear` layers for 300 steps of Adam; the analyses below quantise it.
=#

# %%
function make_clouds(rng, n; classes = 10, dimensions = 32, spread = 1.6f0)
	centres = randn(Xoshiro(100), Float32, dimensions, classes)
	labels = rand(rng, 1:classes, n)
	return centres[:, labels] .+ spread .* randn(rng, Float32, dimensions, n), labels
end

accuracy(logits, labels) = count(j -> argmax(view(logits, :, j)) == labels[j], eachindex(labels)) / length(labels)

function train_classifier(; steps = 300)
	model = Sequential(Linear(32 => 128, relu), Linear(128 => 128, relu), Linear(128 => 10))
	ps, st = setup(Xoshiro(101), model)
	optimiser = setup(Adam(0.003f0), ps)
	rng = Xoshiro(102)
	for _ in 1:steps
		x, labels = make_clouds(rng, 64)
		_, (gradient,) = value_and_gradient(p -> cross_entropy_loss(first(model(x, p, st)), labels), ps)
		update!(optimiser, ps, gradient)
	end
	return model, ps, st
end

classifier, classifier_ps, classifier_st = train_classifier()
test_x, test_labels = make_clouds(Xoshiro(103), 2000)
calibration_batches = [first(make_clouds(Xoshiro(104 + i), 64)) for i in 1:4]

function quantise_trained_network()
	logits, _ = classifier(test_x, classifier_ps, classifier_st)
	println("Float32: accuracy ", round(100accuracy(logits, test_labels); digits = 2), "%, ",
		parameter_bytes(classifier_ps), " bytes")
	for (name, calibration) in (("Int8 weights", nothing), ("Int8 weights and inputs", calibration_batches))
		qmodel, qps = quantise_model(classifier, classifier_ps, classifier_st; calibration)
		ŷ, _ = qmodel(test_x, qps, classifier_st)
		println(rpad(name, 24), ": accuracy ", round(100accuracy(ŷ, test_labels); digits = 2), "%, ",
			parameter_bytes(qps), " bytes, the logits ", round(100relative_error(logits, ŷ); digits = 2), "% away")
	end
end

quantise_trained_network()

# %% [markdown]
#=
## 📊 Systems Analysis: What Quantisation Costs and Saves

### Bits Against Error

The error of a quantiser of $b$ bits (asymmetric, $2^b$ levels, written here for any $b$) on two matrices of the same
size: one of numbers spread evenly, one of numbers from a normal distribution, as trained weights roughly are; and the
weights of the trained network's middle layer. The rule $6.02b$ dB is for the first.
=#

# %%
function round_to_bits(x, bits; per_row = false)
	levels = 2^bits - 1
	ranges = per_row ? [extrema(view(x, i, :)) for i in axes(x, 1)] : [extrema(x)]
	low = [min(r[1], 0.0f0) for r in ranges]
	high = [max(r[2], 0.0f0) for r in ranges]
	scale = max.(high .- low, eps(Float32)) ./ levels
	zero_point = round.(-low ./ scale)
	return (clamp.(round.(x ./ scale) .+ zero_point, 0, levels) .- zero_point) .* scale
end

function analyze_bits()
	println("📊 Bits Against Error (SQNR in dB)")
	uniform = 2 .* rand(Xoshiro(110), Float32, 256, 256) .- 1
	normal = randn(Xoshiro(111), Float32, 256, 256)
	trained = classifier_ps.layer_2.weight
	println(rpad("Bits", 6), lpad("6.02 b", 9), lpad("Uniform", 10), lpad("Normal", 9), lpad("Trained", 10),
		lpad("Trained, by row", 17))
	for bits in (2, 3, 4, 6, 8, 12)
		println(rpad(bits, 6), lpad(round(6.02bits; digits = 1), 9),
			lpad(round(sqnr(uniform, round_to_bits(uniform, bits)); digits = 1), 10),
			lpad(round(sqnr(normal, round_to_bits(normal, bits)); digits = 1), 9),
			lpad(round(sqnr(trained, round_to_bits(trained, bits)); digits = 1), 10),
			lpad(round(sqnr(trained, round_to_bits(trained, bits; per_row = true)); digits = 1), 17))
	end
end

analyze_bits()

# %% [markdown]
#=
**What the measurement shows**: numbers spread evenly followed the rule: 48.1 dB at 8 bits against 48.2, and within 0.6 dB of it
from 3 bits up. Numbers from a normal distribution lost 7.8 dB at every width: 40.4 dB at 8 bits. Their range, set by
the few far from the mean, is wide for the many near it, which use a fraction of the levels. The trained layer's weights
behaved as the normal numbers did (41.2 dB at 8 bits), and a range for each row won back 3.3 dB (44.5), the same at
every width: a gain of bits paid for by 8 bytes a row. Each bit added 6 dB in every column: 4 bits are 24 dB worse than
8, whatever the distribution.
=#

# %% [markdown]
#=
### Outliers

A few large values set the range for all. A matrix of $64 \times 256$ weights of the scale of trained ones, then the
same with 1, 8 and 64 weights made 30 times larger: the error of the other weights, with one range for the matrix and
with one for each row, and how many of the 256 codes the bulk of the weights still uses.
=#

# %%
function analyze_outliers()
	println("📊 Outliers (64 × 256 weights, σ = 0.05)")
	println(rpad("Outliers", 10), lpad("One range", 12), lpad("By row", 9), lpad("Codes used by the rest", 24))
	base = 0.05f0 .* randn(Xoshiro(120), Float32, 64, 256)
	for outliers in (0, 1, 8, 64)
		W = copy(base)
		places = randperm(Xoshiro(121), length(W))[1:outliers]
		W[places] .*= 30
		rest = setdiff(1:length(W), places)
		tensor, row = quantise_int8(W), quantise_int8(W; per_row = true)
		println(rpad(outliers, 10),
			lpad(string(round(100relative_error(W[rest], dequantise(tensor)[rest]); digits = 2), "%"), 12),
			lpad(string(round(100relative_error(W[rest], dequantise(row)[rest]); digits = 2), "%"), 9),
			lpad(length(unique(tensor.codes[rest])), 24))
	end
end

analyze_outliers()

# %% [markdown]
#=
**What the measurement shows**: without outliers, the two kinds of range erred by 0.88% and 0.65%, and the weights used 229 of
the 256 codes. One weight 30 times larger, out of 16,384, nearly tripled the error of all the others with one range
(2.44%) and left them 89 codes; with 64 outliers the rest used 15 codes, and erred by 16.5%. A range for each row
confined each outlier to its row: 0.70% with one, 3.72% with 64. This is the case of the language
models, whose activations have a few channels of very large values: the textbook's figure of their outlier tail
(p. 570) is why they are quantised by row, by group, or with their outliers kept apart.
=#

# %% [markdown]
#=
### Accuracy, Bytes and Time of the Trained Network

The trained network in each form: its accuracy on 2,000 test points, its bytes by `parameter_bytes`, and the median
time of a batch of 256 by `measure_latency`. 4 bits is simulated: the weights rounded to 16 levels and kept in floats,
so its bytes are those it would take packed two to a byte.
=#

# %%
function analyze_network_forms()
	println("📊 The Trained Network in Each Form")
	println(rpad("Form", 30), lpad("Accuracy", 10), lpad("Bytes", 9), lpad("Time (ms)", 11))
	x = test_x[:, 1:256]
	time_of(model, ps) = measure_latency(() -> model(x, ps, classifier_st); warmup = 2, iterations = 15).median
	show_row(name, model, ps, bytes) = println(rpad(name, 30),
		lpad(string(round(100accuracy(first(model(test_x, ps, classifier_st)), test_labels); digits = 2), "%"), 10),
		lpad(bytes, 9), lpad(round(time_of(model, ps); digits = 2), 11))
	show_row("Float32", classifier, classifier_ps, parameter_bytes(classifier_ps))
	for (name, per_row, calibration) in (("Int8 weights", false, nothing), ("Int8 weights, by row", true, nothing),
			("Int8 weights and inputs", false, calibration_batches),
			("Int8 weights and inputs, by row", true, calibration_batches))
		qmodel, qps = quantise_model(classifier, classifier_ps, classifier_st; per_row, calibration)
		show_row(name, qmodel, qps, parameter_bytes(qps))
	end
	for (name, per_row) in (("4 bits (simulated)", false), ("4 bits by row (simulated)", true))
		ps4 = map(p -> (; weight = round_to_bits(p.weight, 4; per_row), bias = p.bias), classifier_ps)
		weights = sum(p -> length(p.weight), classifier_ps)
		rows = per_row ? sum(p -> size(p.weight, 1), classifier_ps) : 3
		show_row(name, classifier, ps4, weights ÷ 2 + 8rows + 4 * sum(p -> length(p.bias), classifier_ps))
	end
end

analyze_network_forms()

# %% [markdown]
#=
**What the measurement shows**: the trained network kept its accuracy of 91.75% within 0.05 points in every 8-bit form, and
lost 0.45 at 4 bits. Its bytes fell from 88,104 to 22,848 with one range a layer: 3.86 times, not 4, because the 1,064
bytes of the biases stay in Float32. A range for each row added 2,128 bytes of scales and zero points, 8 for each of the
266 rows, and brought the ratio to 3.53: at this size, that is 10% of the codes; for a layer of 4,096 inputs a row, it
would be 0.2%. The time did not change: 4.46 ms in Float32, 4.48 with Int8 weights (dequantised at each call, then the
same product), 4.11 to 4.22 with the integer product, within the noise Module 14 measured. On this framework, as on
any machine without fast 8-bit arithmetic, quantisation saves memory and not time.
=#

# %% [markdown]
#=
### Calibration Data

The ranges of the inputs come from the calibration batches. With too few points the range is too narrow, and the
inputs outside it are clamped; one extreme batch widens it, and coarsens the step for all. The trained network,
calibrated on 1, 8, 64 and 256 points, and on 256 with one point 20 times too large.
=#

# %%
function analyze_calibration()
	println("📊 Calibration Data")
	println(rpad("Calibration", 34), lpad("Accuracy", 10), lpad("Logits away", 13), lpad("First range", 20))
	logits, _ = classifier(test_x, classifier_ps, classifier_st)
	pool = first(make_clouds(Xoshiro(130), 256))
	spoiled = copy(pool)
	spoiled[:, 1] .*= 20
	for (name, batch) in (("1 point", pool[:, 1:1]), ("8 points", pool[:, 1:8]), ("64 points", pool[:, 1:64]),
			("256 points", pool), ("256 points, one 20 times too large", spoiled))
		qmodel, qps = quantise_model(classifier, classifier_ps, classifier_st; calibration = [batch])
		ŷ, _ = qmodel(test_x, qps, classifier_st)
		low, high = input_ranges(classifier, classifier_ps, classifier_st, [batch])[1]
		println(rpad(name, 34), lpad(string(round(100accuracy(ŷ, test_labels); digits = 2), "%"), 10),
			lpad(string(round(100relative_error(logits, ŷ); digits = 2), "%"), 13),
			lpad(string("[", round(low; digits = 1), ", ", round(high; digits = 1), "]"), 20))
	end
end

analyze_calibration()

# %% [markdown]
#=
**What the measurement shows**: one calibration point gave a range of [-4.7, 4.9] and logits 10.5% away from the
original's: inputs outside it were clamped. 8, 64 and 256 points widened the range to [-6.7, 6.4] and brought the
logits to 0.98% away. One point 20 times too large stretched the range to [-94, 98], coarsened the step 15 times, and
put the logits 7.8% away. The accuracy moved less, from 91.75% to 91.2% at worst: this network's classes are well
apart, and a small shift of the logits rarely changes the largest; a model whose decisions are close would show it
more.
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again; then a whole chain: a network of three `Linear` layers quantised four ways, each kept within a
few per cent of the original's outputs and within a small fraction of its bytes, and profiled by Module 14's
`parameter_bytes`, which now counts codes.
=#

# %% test
function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_quantisation_parameters()
	test_unit_quantise_int8()
	test_unit_integer_matmul()
	test_unit_quantised_linear()
	test_unit_quantise_model()
	println("Running integration scenarios...")
	model = Sequential(Linear(128 => 256, relu), Linear(256 => 128, relu), Linear(128 => 10))
	ps, st = setup(Xoshiro(140), model)
	x = randn(Xoshiro(141), Float32, 128, 64)
	y, _ = model(x, ps, st)
	calibration = [randn(Xoshiro(142 + i), Float32, 128, 32) for i in 1:4]
	for per_row in (false, true), calibrated in (false, true)
		qmodel, qps = quantise_model(model, ps, st; per_row, calibration = calibrated ? calibration : nothing)
		ŷ, _ = qmodel(x, qps, st)
		@assert relative_error(y, ŷ) < 0.05
		@assert parameter_bytes(qps) < 0.3 * parameter_bytes(ps)
	end
	println("  ✓ A network of three layers, four ways, within 5% and under 30% of the bytes")
	@assert try quantise_int8(Float32[]); false catch e; e isa ArgumentError end
	@assert try quantise_int8(Float32[1, NaN]); false catch e; e isa ArgumentError end
	println("  ✓ Empty and non-finite arrays refused")
	println("🎉 ALL TESTS PASSED! Module 15 is complete.")
end

test_module()

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: Bytes and Bandwidth

**Question**: a model of 124 million parameters (GPT-2 small, Module 13's 124.5 million tied). How many bytes in Float32
and in Int8? If generating a token reads every weight once, at 100 GB/s, how many tokens a second, at most, in each?

**Consider**:
- 498 MB and 124 MB (and the scales: one for each row adds 8 bytes for every 768 or more codes, about 1%)
- 498 MB at 100 GB/s is 5 ms a token, 200 tokens a second; Int8, 800, if the arithmetic keeps up
- Module 14: at one token at a time, the layer is bound by memory, so the bytes are the time

### Question 2: The Error of a Step

**Question**: weights spread evenly over $[-0.1, 0.1]$. What is the scale, the largest error, and the SQNR?

**Consider**:
- $s = 0.2 / 255 = 7.84 \times 10^{-4}$; the largest error $s/2 = 3.92 \times 10^{-4}$
- Signal power $0.2^2/12$, noise $s^2/12$: $10\log_{10}(255^2) = 48.1$ dB, as 📊's uniform matrix measured
- Trained weights are not uniform: 📊's normal and trained columns sat below the rule

### Question 3: Why Your Quantised Layer Was Not Faster

**Question**: 📊 timed the quantised network. Why was the weights-only form not faster than Float32, and when would
quantisation save time?

**Consider**:
- Weights only: each call dequantises the weights, then runs the same Float32 product: work added, none removed
- Your integer product is a loop as your float product is; the gain is in hardware's 8-bit multiply-adds (the
  textbook's 10.3.5: the H100's integer path is rated twice its 16-bit path) and in fewer bytes read when bound by memory
- Module 17 makes the products fast; then the bytes and the instructions are what is left

### Question 4: Calibration

**Question**: what does too little calibration data do, and what does one extreme sample do?

**Consider**:
- Too narrow a range clamps the inputs outside it: the largest activations, often the important ones, are cut
- One extreme value stretches the step for all the rest; percentile observers (the 99.99th, in the textbook's
  figure) leave the extremes out
- 📊's calibration table measured both

### Question 5: Which Layers to Keep in Float

**Question**: a deployment keeps the first and last layers in Float32 and quantises the rest. Why those two?

**Consider**:
- The last layer's outputs are the logits: a shift there moves the decision directly
- The first layer sees the raw input, whose range may differ most from the calibration data
- They are often small: keeping them costs few bytes

After these, consider: what surprised you most? Which trade-offs did you meet: one range or one per row, weights only
or inputs too?
=#

# %% [markdown]
#=
## ⭐ Aha Moment: Quantisation Shrinks Models

**What you built:** an 8-bit quantiser, a layer that multiplies codes in integers, and the calibration that sets its
input ranges.

**Why it matters:** the trained network, stored in a quarter of the bytes, decides almost every point as it did.
=#

# %%
function demo_quantisation()
	println("🎯 AHA MOMENT: Quantisation Shrinks Models")
	logits, _ = classifier(test_x, classifier_ps, classifier_st)
	qmodel, qps = quantise_model(classifier, classifier_ps, classifier_st; per_row = true, calibration = calibration_batches)
	ŷ, _ = qmodel(test_x, qps, classifier_st)
	same = count(j -> argmax(view(logits, :, j)) == argmax(view(ŷ, :, j)), axes(logits, 2))
	println("Float32: ", parameter_bytes(classifier_ps), " bytes, accuracy ", round(100accuracy(logits, test_labels);
		digits = 2), "%")
	println("Int8:    ", parameter_bytes(qps), " bytes, accuracy ", round(100accuracy(ŷ, test_labels); digits = 2), "%")
	println(round(parameter_bytes(classifier_ps) / parameter_bytes(qps); digits = 2), " times smaller; ", same, " of ",
		length(test_labels), " points given the same class")
	println("✨ Four bytes a weight became one, and the network barely noticed!")
end

demo_quantisation()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Quantisation

Congratulations! You have stored a network in 8-bit integers and run it on them.

### Key Accomplishments
- `quantisation_parameters` and `quantise_codes`: the scale and zero point of the affine map, asymmetric or symmetric
- `QuantisedArray`, `quantise_int8` and `dequantise`, with one range for a tensor or one for each row, in real `Int8`
- `integer_matmul`: the product of codes, accumulated in `Int32`
- `QuantisedLinear`, by weights alone or with calibrated inputs; `input_ranges` and `quantise_model`
- All tests pass (`test_module()`), up to a network quantised four ways

### Systems Insights Discovered
- **Bits and error**: each bit is 6 dB; trained weights sat 7 dB below the rule for even numbers, and a range for each row won back 3.3
- **Outliers**: one weight in 16,384 made 30 times larger tripled the error of the rest with one range; by row, it stayed in its row
- **The trained network**: 8 bits kept the accuracy within 0.05 points in 3.5 to 3.9 times fewer bytes, and saved no time on this framework
- **Calibration**: one point clamped the inputs (logits 10.5% away), 256 points brought them within 1%, and one extreme point undid it (7.8%)

### Ready for Next Steps
You can now store a model in a quarter of its bytes, and measure what that costs.

**Next**: Module 16 removes weights altogether, by pruning, and compares the two compressions.
=#
