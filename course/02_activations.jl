# Module 02 of Spinther: Activations.
# The source of notebooks/02_activations.ipynb, src/activations.jl and test/modules/02_activations.jl, written from it
# by scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 02: Activations

Welcome to Module 02! You are about to write the five functions that make a network more than a matrix product:
sigmoid, ReLU, tanh, GELU and softmax.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 02: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: Tensors, with broadcasting, matrix products, reshapes and reductions (Module 01).
**You'll Build**: Sigmoid, ReLU, tanh, GELU and softmax, each safe from overflow.
**You'll Enable**: The layers of Module 03, which apply an activation after each matrix product.

**Connection Map**:
```
Tensors (Module 01) → Activations → Layers (Module 03)
(data)                (non-linearity) (networks)
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Write five activation functions, and know which is used where
2. Write them so that they neither overflow nor lose small values in `Float32`
3. Write softmax from your own reductions of Module 01
4. Measure what each activation costs, and why ReLU is the cheapest
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/02_activations.ipynb`.
**Building Side:** The same functions are in the package, in `src/activations.jl`.

```julia
using Spinther   # sigmoid, relu, tanh_activation, gelu, softmax, and Module 01
```

**Why this matters:**
- **Learning:** the five activations side by side, with what each costs
- **Building:** Module 03's layers take any of them as an argument
- **Comparison:** each can be checked against Julia's own, where Julia has it, as `tanh`
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: Module 01 (Tensor).

**External Dependencies**: None: `exp` of a number is the only function of Julia's library these activations use.

**Spinther Dependencies**: `tensor`, `subtract`, `divide`, `matmul`, `max_along` and `sum_along` of Module 01, from the package,
so that this module works whether or not you finished Module 01.

**Dependency Flow**:
```
Module 01 (Tensor) → Module 02 (Activations) → Module 03 (Layers)
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **5.3.2.2 Nonlinear activation functions** (p. 192): why a network needs them, then sigmoid, tanh, ReLU and
  softmax, with sigmoid's saturation, the dying ReLU and what each costs to compute.

In *Speech and Language Processing* (Jurafsky and Martin), draft of 2026-08-19,
[web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/):

- **6.1 Units** (p. 152): sigmoid, tanh and ReLU, and why ReLU's derivative does not vanish for large inputs.
- **4.7 Multinomial logistic regression** (p. 108): softmax, which turns scores into probabilities.
=#

# %%
using Spinther: tensor, subtract, divide, matmul, max_along, sum_along

# %% export
export sigmoid, relu, tanh_activation, gelu, softmax

# %% [markdown]
#=
## 💡 Introduction: What Makes Neural Networks Intelligent?

**Without activations**, layers of matrix products collapse into one:

$$\mathbf{h}_1 = \mathbf{W}_1 \mathbf{x}, \quad \mathbf{h}_2 = \mathbf{W}_2 \mathbf{h}_1, \quad
\hat{\mathbf{y}} = \mathbf{W}_3 \mathbf{h}_2 \quad\Longrightarrow\quad
\hat{\mathbf{y}} = (\mathbf{W}_3 \mathbf{W}_2 \mathbf{W}_1)\, \mathbf{x}$$

Three layers or three hundred, the network can only draw straight lines: it is one matrix.

**With activations** between the layers, it cannot collapse:

$$\mathbf{h}_1 = \sigma(\mathbf{W}_1 \mathbf{x}), \quad \mathbf{h}_2 = \sigma(\mathbf{W}_2 \mathbf{h}_1), \quad
\hat{\mathbf{y}} = \mathbf{W}_3 \mathbf{h}_2$$

Each activation bends the space a little, and enough of them, between enough layers, can approximate any continuous
function (the universal approximation theorem).

## 📐 Foundations: Five Activation Functions

| Activation | Formula | Range | Where it is used |
|:---|:---|:---|:---|
| **Sigmoid** | $\sigma(x) = \frac{1}{1 + e^{-x}}$ | $(0, 1)$ | outputs of binary classifiers, the gates of LSTMs and GRUs |
| **ReLU** | $\max(0, x)$ | $[0, \infty)$ | hidden layers, by default: the cheapest, and sparse |
| **Tanh** | $\tanh(x) = 2\sigma(2x) - 1$ | $(-1, 1)$ | hidden states centred on zero, recurrent networks |
| **GELU** | $x\,\Phi(x) \approx x\,\sigma(1.702\,x)$ | $[\approx -0.164, \infty)$ | transformers: GPT, BERT |
| **Softmax** | $\frac{e^{z_i - \max z}}{\sum_j e^{z_j - \max z}}$ | $[0, 1]$, summing to 1 | the output of a classifier over many classes, attention |
=#

# %% [markdown]
#=
## 🏗️ Implementation: Building Activation Functions

### Implementation Pattern

In Julia an activation is a **function of one number**. To apply it to a tensor, Julia's way is to apply it to each
element, `map(relu, x)` or `relu.(x)`, and the compiler turns that into one loop with the function inside it: no
array of intermediate results, no call per element. Julia's machine-learning libraries, Flux and Lux, take their
activations that way, as plain functions, and so will Spinther's layers in Module 03.

So for each activation you write the method for a number; the method for a tensor is given beside it, one line, by
**multiple dispatch**: Julia picks the method by the type of the argument.

```julia
relu(x::Real) = ...                       # you write this
relu(x::AbstractArray) = map(relu, x)     # given: the same function, on each element
```

An activation has no weights to train: it is a function and nothing else. (TinyTorch gives each activation a class
whose `parameters()` returns an empty list; in Julia's style, which Lux follows, the parameters are not kept in the
function at all, as Module 03 shows.)

Softmax is the exception: each of its outputs depends on a whole column. You write it for a tensor, with the
reductions of Module 01.
=#

# %% [markdown]
#=
### Sigmoid: The Probability Gatekeeper

Sigmoid maps any number to $(0, 1)$, a probability:

$$\sigma(x) = \frac{1}{1 + e^{-x}} = \frac{e^{x}}{1 + e^{x}}$$

| Property | |
|:---|:---|
| **Range** | $(0, 1)$, with $\sigma(0) = 0.5$ |
| **Derivative** | $\sigma'(x) = \sigma(x)\,(1 - \sigma(x))$, at most $0.25$, at $x = 0$ |
| **Symmetry** | $\sigma(-x) = 1 - \sigma(x)$ |

$$\begin{bmatrix} -3 & -1 & 0 & 1 & 3 \end{bmatrix} \xrightarrow{\sigma}
\begin{bmatrix} 0.0474 & 0.2689 & 0.5000 & 0.7311 & 0.9526 \end{bmatrix}$$

**Two formulas, one safe.** A `Float32` holds numbers up to about $3.4 \times 10^{38}$, and $e^{89}$ is already more:
`exp(89f0)` is `Inf32`. Julia does not stop at an overflow; it carries `Inf` on, so the question is what each formula
makes of it:

- $\frac{e^x}{1 + e^x}$ at $x = 100$ is $\frac{\infty}{\infty}$: `NaN`, which then spreads through every later sum.
- $\frac{1}{1 + e^{-x}}$ at $x = -100$ is $\frac{1}{1 + \infty} = 0$, exactly. The true value, $3.7 \times 10^{-44}$,
  is small but a `Float32` can hold it; a loss that takes its logarithm, as Module 04's does, gets $-\infty$ in place
  of $-100$.

The safe way uses each formula where its exponential is at most 1, $z = e^{-|x|}$: $\frac{1}{1 + z}$ for $x \ge 0$,
$\frac{z}{1 + z}$ for $x < 0$. No overflow, and the small values are kept.
=#

# %% export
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
	# BEGIN SOLUTION
	z = exp(-abs(x))
	return x >= 0 ? one(z) / (one(z) + z) : z / (one(z) + z)
	# END SOLUTION
end

sigmoid(x::AbstractArray) = map(sigmoid, x)

# %% [markdown]
#=
### 🧪 Unit Test: Sigmoid

**What we're testing**: values, the range, symmetry, and inputs far from zero
**Why it matters**: probabilities of 0 or 1 exactly, or `NaN`, break every loss computed from them
**Expected**: $\sigma(0) = 0.5$; no `NaN` at $\pm 1000$; $\sigma(-100) > 0$, where the usual formula gives 0
=#

# %% test
function test_unit_sigmoid()
	println("🧪 Unit Test: Sigmoid...")
	@assert sigmoid(0.0f0) == 0.5f0
	x = Float32[-3, -1, 0, 1, 3]
	@assert sigmoid(x) ≈ Float32[0.0474259, 0.2689414, 0.5, 0.7310586, 0.9525741]
	@assert eltype(sigmoid(x)) == Float32 && size(sigmoid(tensor([1 2; 3 4]))) == (2, 2)
	@assert all(0 .< sigmoid(Float32[-10, -1, 0, 1, 10]) .< 1)
	@assert sigmoid(-x) ≈ 1 .- sigmoid(x)
	extremes = sigmoid(Float32[-1000, 1000])
	@assert !any(isnan, extremes) "sigmoid must not give NaN far from zero"
	@assert extremes[1] == 0 && extremes[2] == 1
	@assert sigmoid(-100.0f0) > 0 "sigmoid(-100) is 3.7e-44, which a Float32 holds: keep the exponent of exp at most 0"
	println("✅ Sigmoid works correctly!")
end

test_unit_sigmoid()

# %% [markdown]
#=
### ReLU: The Sparsity Creator

ReLU, the rectified linear unit, keeps positive numbers and sets negative ones to zero:

$$\text{ReLU}(x) = \max(0, x)$$

| Property | |
|:---|:---|
| **Range** | $[0, \infty)$ |
| **Derivative** | 1 for $x > 0$, 0 for $x < 0$ |
| **Cost** | one comparison: no exponential |

$$\begin{bmatrix} -2 & -1 & 0 & 1 & 2 \end{bmatrix} \xrightarrow{\text{ReLU}} \begin{bmatrix} 0 & 0 & 0 & 1 & 2 \end{bmatrix}$$

**Why ReLU matters**: it is the cheapest activation, a comparison where the others compute an exponential, which the
Systems Analysis section measures; and it sets about half of the values of a layer to zero, a sparse representation.
=#

# %% export
"""
    relu(x)

`max(0, x)`: of a number, or of each element of a tensor.

TODO: Return `x` when it is positive, 0 otherwise.

HINT: `zero(x)` is 0 in the type of `x`.
"""
function relu(x::Real)
	# BEGIN SOLUTION
	return x > 0 ? x : zero(x)
	# END SOLUTION
end

relu(x::AbstractArray) = map(relu, x)

# %% [markdown]
#=
### 🧪 Unit Test: ReLU

**What we're testing**: negatives to zero, positives unchanged, and the sparsity of the result
**Why it matters**: the default activation of hidden layers
**Expected**: Julia's `max.(0, x)`
=#

# %% test
function test_unit_relu()
	println("🧪 Unit Test: ReLU...")
	@assert relu(Float32[-2, -1, 0, 1, 2]) == Float32[0, 0, 0, 1, 2]
	@assert relu(-3.5f0) === 0.0f0 && relu(2.5f0) === 2.5f0
	x = tensor(reshape(-5:6, 3, 4))
	@assert relu(x) == max.(0, x) && size(relu(x)) == (3, 4)
	@assert count(iszero, relu(Float32[-1, 1, -2, 2])) == 2
	println("✅ ReLU works correctly!")
end

test_unit_relu()

# %% [markdown]
#=
### Tanh: The Zero-Centred Alternative

Tanh, the hyperbolic tangent, is sigmoid stretched to $(-1, 1)$ and centred on zero:

$$\tanh(x) = \frac{e^{x} - e^{-x}}{e^{x} + e^{-x}} = 2\,\sigma(2x) - 1$$

| Property | |
|:---|:---|
| **Range** | $(-1, 1)$, with $\tanh(0) = 0$ |
| **Derivative** | $1 - \tanh^2(x)$, at most 1, at $x = 0$ |
| **Symmetry** | odd: $\tanh(-x) = -\tanh(x)$ |

$$\begin{bmatrix} -2 & 0 & 2 \end{bmatrix} \xrightarrow{\tanh} \begin{bmatrix} -0.9640 & 0 & 0.9640 \end{bmatrix}$$

**Why Tanh matters**: sigmoid's outputs are all positive, so the gradients of the weights after it all have one sign
and training zig-zags; tanh's are centred on zero.

Julia has `tanh` already, for every type of number. You write yours, `tanh_activation`, from your sigmoid, and the
test compares the two. The first formula above overflows: $e^{x}$ at $x = 100$ is `Inf32`, and $\frac{\infty}{\infty}$
is `NaN`; $2\sigma(2x) - 1$ inherits the safety of your sigmoid.
=#

# %% export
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
	# BEGIN SOLUTION
	return 2 * sigmoid(2x) - one(x)
	# END SOLUTION
end

tanh_activation(x::AbstractArray) = map(tanh_activation, x)

# %% [markdown]
#=
### 🧪 Unit Test: Tanh

**What we're testing**: yours against Julia's `tanh`, the range, the symmetry, inputs far from zero
**Why it matters**: recurrent networks and gates use tanh at every step
**Expected**: Julia's `tanh`, to the rounding of `Float32`; $\pm 1$ at $\pm 1000$, no `NaN`
=#

# %% test
function test_unit_tanh()
	println("🧪 Unit Test: Tanh...")
	@assert tanh_activation(0.0f0) == 0
	x = Float32.(range(-6, 6; length = 49))
	@assert maximum(abs.(tanh_activation(x) .- tanh.(x))) < 1.0f-6
	@assert tanh_activation(Float32[-2, 0, 2]) ≈ Float32[-0.9640276, 0, 0.9640276]
	@assert tanh_activation(-x) ≈ -tanh_activation(x)
	@assert tanh_activation(Float32[-1000, 1000]) == Float32[-1, 1]
	@assert eltype(tanh_activation(x)) == Float32
	println("✅ Tanh works correctly!")
end

test_unit_tanh()

# %% [markdown]
#=
### GELU: The Smooth Modern Choice

GELU, the Gaussian error linear unit (Hendrycks and Gimpel, 2016), weights each number by the probability that a
standard normal variable is below it, $\Phi(x)$:

$$\text{GELU}(x) = x\,\Phi(x) = \frac{x}{2}\left[1 + \text{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right]$$

`erf` is not in Julia's Base (it is in SpecialFunctions.jl), and it is slow; two approximations are used instead:

$$\text{GELU}(x) \approx x\,\sigma(1.702\,x) \quad\text{(Spinther, as TinyTorch)}, \qquad
\text{GELU}(x) \approx \frac{x}{2}\left(1 + \tanh\!\left(\sqrt{2/\pi}\,(x + 0.044715\,x^3)\right)\right)
\quad\text{(GPT-2, BERT)}$$

| Property | |
|:---|:---|
| **Range** | $[\approx -0.1636, \infty)$, its minimum at $x \approx -0.751$ |
| **Smoothness** | differentiable everywhere, where ReLU has a corner at 0 |

$$\begin{bmatrix} -1 & 0 & 1 \end{bmatrix} \xrightarrow{\text{GELU}} \begin{bmatrix} -0.1542 & 0 & 0.8458 \end{bmatrix}$$

**Why GELU matters**: its gradient is never exactly zero, so no unit of a transformer dies as a ReLU unit can.

One corner: at $x = -\infty$, $x\,\sigma(1.702x)$ is $-\infty \cdot 0$, which is `NaN`; the limit is 0.
=#

# %% export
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
	# BEGIN SOLUTION
	x == -Inf && return zero(x)
	return x * sigmoid(oftype(x, 1.702) * x)
	# END SOLUTION
end

gelu(x::AbstractArray) = map(gelu, x)

# %% [markdown]
#=
### 🧪 Unit Test: GELU

**What we're testing**: the values above, the minimum, the limits, the type
**Why it matters**: the activation of every transformer of Modules 12 and 13
**Expected**: $[-0.1542, 0, 0.8458]$; a minimum near $-0.164$; $\text{GELU}(x) \approx x$ for large $x$; 0 at $-\infty$
=#

# %% test
function test_unit_gelu()
	println("🧪 Unit Test: GELU...")
	@assert isapprox(gelu(Float32[-1, 0, 1]), Float32[-0.15420423, 0, 0.84579575]; atol = 1.0f-6)
	grid = Float32.(range(-4, 4; length = 8001))
	values = gelu(grid)
	@assert isapprox(minimum(values), -0.16364f0; atol = 1.0f-4) && isapprox(grid[argmin(values)], -0.751f0; atol = 1.0f-2)
	@assert gelu(10.0f0) ≈ 10.0f0 && abs(gelu(-10.0f0)) < 1.0f-6
	@assert gelu(-Inf32) == 0 && gelu(Inf32) == Inf32
	@assert eltype(gelu(grid)) == Float32
	println("✅ GELU works correctly!")
end

test_unit_gelu()

# %% [markdown]
#=
### Softmax: The Probability Distributor

Softmax turns a column of scores, the *logits* $\mathbf{z}$, into probabilities that sum to 1, the largest score the
largest probability:

$$\text{softmax}(\mathbf{z})_i = \frac{e^{z_i - \max \mathbf{z}}}{\sum_j e^{z_j - \max \mathbf{z}}}$$

**Why subtract the maximum?** It changes nothing, since the factor $e^{-\max \mathbf{z}}$ cancels, and it makes every
exponent at most 0, so no exponential overflows: $e^{1000}$ is `Inf32`, but $e^{1000 - 1001}$ is $0.37$.

$$\mathbf{z} = \begin{bmatrix} 1 \\ 2 \\ 3 \\ 4 \end{bmatrix} \xrightarrow{z - 4} \begin{bmatrix} -3 \\ -2 \\ -1 \\ 0
\end{bmatrix} \xrightarrow{\exp} \begin{bmatrix} 0.0498 \\ 0.1353 \\ 0.3679 \\ 1 \end{bmatrix}
\xrightarrow{\div\, 1.5530} \begin{bmatrix} 0.0321 \\ 0.0871 \\ 0.2369 \\ 0.6439 \end{bmatrix}$$

**Along which dimension?** Each sample is a column, the batch last, so the classes of a sample are down its column:
softmax works along dimension 1 by default, as Julia's NNlib does (TinyTorch's default is the last dimension, where
its classes are).

**Masks.** Module 12 hides positions from attention by setting their scores to $-\infty$: $e^{-\infty} = 0$, so they
get no probability. A column that is all $-\infty$ has a maximum of $-\infty$, and $-\infty - (-\infty)$ is `NaN`:
treat its maximum as 0, and its sum of 0 as 1, so that the column comes out as zeros.

Write it with your functions of Module 01: `max_along`, `subtract`, `sum_along` and `divide`, which broadcast the
maximum and the sum of each column back over it, and `map(exp, ...)` for the exponentials.
=#

# %% export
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
	# BEGIN SOLUTION
	m = map(v -> v == -Inf32 ? 0.0f0 : v, max_along(x; dims))
	e = map(exp, subtract(x, m))
	s = map(v -> iszero(v) ? 1.0f0 : v, sum_along(e; dims))
	return divide(e, s)
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Softmax

**What we're testing**: the values, sums of 1, invariance to a shift, large logits, masks, the dimension
**Why it matters**: every classifier's output and every attention weight is a softmax
**Expected**: the values above; each column sums to 1; no `NaN` at logits of 1000; masked positions 0; an all-masked
column of zeros
=#

# %% test
function test_unit_softmax()
	println("🧪 Unit Test: Softmax...")
	@assert softmax(Float32[1, 2, 3, 4]) ≈ Float32[0.0320586, 0.0871443, 0.2368828, 0.6439143]
	logits = Float32[1 -2 0.5; 2 0 0.5; 3 2 0.5]
	p = softmax(logits)
	reference = exp.(Float64.(logits)) ./ sum(exp.(Float64.(logits)); dims = 1)
	@assert size(p) == (3, 3) && p ≈ Float32.(reference)
	@assert all(abs.(sum(p; dims = 1) .- 1) .< 1.0f-6)
	@assert softmax(logits .+ 100) ≈ p "softmax must not change when a constant is added"
	big = softmax(Float32[1000, 1001, 1002])
	@assert !any(isnan, big) && big ≈ softmax(Float32[0, 1, 2])
	masked = softmax(Float32[1 -Inf; -Inf -Inf; 3 -Inf])
	@assert masked[2, 1] == 0 && masked[1, 1] + masked[3, 1] ≈ 1 && masked[:, 2] == Float32[0, 0, 0]
	@assert softmax(logits; dims = 2) ≈ permutedims(softmax(permutedims(logits)))
	@assert eltype(p) == Float32
	println("✅ Softmax works correctly!")
end

test_unit_softmax()

# %% [markdown]
#=
## 🔧 Integration: Bringing It Together

The five activations on one input, side by side: four work on each element alone; softmax on the whole column.
=#

# %%
function compare_activations()
	x = tensor([-2, -1, 0, 1, 2])
	row(label, values) = println(rpad(label, 9), join((lpad(string(round(v; digits = 4)), 9) for v in values)))
	println("All five activations on the same input")
	row("input", x)
	for (name, activation) in (("Sigmoid", sigmoid), ("ReLU", relu), ("Tanh", tanh_activation), ("GELU", gelu), ("Softmax", softmax))
		row(name, activation(x))
	end
	println("Softmax sums to ", round(sum_along(softmax(x)); digits = 4), "; each of the other four depends on one element only.")
end

compare_activations()

# %% [markdown]
#=
### Understanding the Output Patterns

- **Sigmoid** squashes everything into $(0, 1)$: probabilities
- **ReLU** sets the negatives to zero and keeps the positives: sparse
- **Tanh** is sigmoid centred on zero, in $(-1, 1)$
- **GELU** is a smooth ReLU, slightly negative left of zero
- **Softmax** makes the whole column a probability distribution
=#

# %% [markdown]
#=
## 📊 Systems Analysis: Activation Computation Costs

What does each activation cost? A million `Float32`, the size of a large hidden layer, each activation applied ten
times, the best time kept.
=#

# %%
using Random

function analyze_activation_performance(n = 1_000_000)
	println("📊 Analyzing Activation Computation Costs...")
	x = randn(Xoshiro(7), Float32, n)
	activations = (("ReLU", relu), ("Sigmoid", sigmoid), ("Tanh", tanh_activation), ("GELU", gelu), ("Julia's tanh", tanh))
	foreach(((_, f),) -> map(f, x), activations)   # compiled before they are timed
	times = [minimum(@elapsed(map(f, x)) for _ in 1:10) for (_, f) in activations]
	relu_time = times[1]
	for ((name, _), t) in zip(activations, times)
		println(rpad(name, 14), lpad(string(round(t * 1000; digits = 2)), 8), " ms   ", round(t / relu_time; digits = 1), "× ReLU")
	end
	return times
end

analyze_activation_performance()

# %% [markdown]
#=
**What the measurement shows.** ReLU is a comparison; sigmoid, tanh and GELU each compute an exponential, several
times as long. Compare your tanh with Julia's: Julia's is accurate to the last bit, for every type of number, and
that care takes time; yours, two operations on your sigmoid, is accurate to about $10^{-6}$, enough for a network, and
may well be the faster. Over the billions of activations of a forward pass of a large network, that factor is what
makes ReLU the default of hidden layers, and GELU a choice made for better training, paid for in time.
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again, then the activations in a small network.
=#

# %% test
function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_sigmoid()
	test_unit_relu()
	test_unit_tanh()
	test_unit_gelu()
	test_unit_softmax()
	println("Running integration scenarios...")
	# Two layers with ReLU between them, then softmax over three classes, for a batch of four samples
	W1 = tensor([0.5 -0.2; -0.3 0.8; 0.1 0.4; -0.6 -0.1])
	W2 = tensor([0.2 -0.5 0.3 0.1; -0.4 0.6 0.2 -0.3; 0.7 0.1 -0.2 0.5])
	X = tensor([1 -1 0.5 2; 0 2 -1.5 1])
	hidden = relu(matmul(W1, X))
	probabilities = softmax(matmul(W2, hidden))
	@assert size(probabilities) == (3, 4) && all(probabilities .>= 0)
	@assert all(abs.(sum(probabilities; dims = 1) .- 1) .< 1.0f-6)
	@assert probabilities ≈ Float32.(begin
		z = Float64.(W2) * max.(0, Float64.(W1) * Float64.(X))
		exp.(z) ./ sum(exp.(z); dims = 1)
	end)
	# Without the activation, two layers are one: W2 (W1 X) = (W2 W1) X
	@assert matmul(W2, matmul(W1, X)) ≈ matmul(matmul(W2, W1), X)
	@assert !(matmul(W2, relu(matmul(W1, X))) ≈ matmul(matmul(W2, W1), X))
	println("🎉 ALL TESTS PASSED! Module 02 is complete.")
end

test_module()

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: Computational Cost Comparison

Why is ReLU cheaper than sigmoid or GELU?

**Consider**:
- Which operations does each need, per element?
- A hidden layer of a million units: how many exponentials does each activation compute?
- Your measurement: how many times ReLU did each take?

### Question 2: Numerical Stability

Why does your softmax subtract the maximum before the exponentials?

**Consider**:
- What is `exp(1000f0)`? And `exp(1000f0) / (exp(1000f0) + exp(1001f0))`?
- Does subtracting one constant from every logit change the result?

**Insight**: $\frac{e^{z_i - c}}{\sum_j e^{z_j - c}} = \frac{e^{z_i}}{\sum_j e^{z_j}}$: the constant cancels.

### Question 3: Sparsity and Efficiency

ReLU sets about half of its outputs to zero. A dense matrix product does the same work whether they are zero or not.
What would have to be true of the hardware, the code and the layout of the data for that sparsity to save time?

**Consider**:
- A sparse format stores the position of each value beside it: below which share of non-zeros does it save memory?
- A dense product multiplies by zero at full speed: what would the code have to know beforehand to skip the work?
- The accelerators that skip zeros need a fixed pattern (two non-zeros in every four); where are ReLU's zeros?

### Question 4: Activation Selection for Different Stages

Why different activations for hidden layers and for the output?

**Match each to its use, and say why**: ReLU or GELU for hidden layers; sigmoid for a binary output; softmax for an
output over many classes.

### Question 5: The "Dying ReLU" Problem

A ReLU unit whose input is negative for every sample outputs zero for all of them, and its gradient is zero too: it
never learns again. What can cause it, and what avoids it?

**Consider**: a large learning rate, a bias pushed far negative; LeakyReLU, $\max(0.01x, x)$; GELU, whose gradient is
never exactly zero.

### Bonus Question: Memory Analysis

A hidden layer of 4096 units, a batch of 32, in `Float32`: how many bytes for the output of ReLU? How many arrays of
intermediate results does your softmax make, and how many does ReLU make? What does `Float16` save?

**Insight**: an activation's output is as large as its input; softmax, as you wrote it, makes several arrays of that
size on the way.
=#

# %% [markdown]
#=
## ⭐ Aha Moment: Activations Add Intelligence

**What you built:** the five functions that make depth worth having.

**Why it matters:** without them, a network of any depth is one matrix product, as the integration test showed with
`W2 (W1 X) = (W2 W1) X`. ReLU's rule, set the negatives to zero, is enough to break that, and to let networks learn
faces and languages.
=#

# %%
function demo_activations()
	println("🎯 AHA MOMENT: Activations Add Intelligence")
	x = tensor([-2, -1, 0, 1, 2])
	println("Input:   ", x)
	println("ReLU:    ", relu(x), "   the negatives become 0")
	println("Sigmoid: ", round.(sigmoid(x); digits = 2), "   squashed into (0, 1)")
	println("Softmax: ", round.(softmax(x); digits = 3), "   sums to ", round(sum_along(softmax(x)); digits = 3))
	println("✨ Activations add the non-linearity that makes depth worth having.")
end

demo_activations()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Activations

Congratulations! You have written the non-linearity of every network to come.

### Key Accomplishments
- Five activations, sigmoid, ReLU, tanh, GELU and softmax, each a function of a number applied to each element, or,
  softmax, of a whole column
- Each safe in `Float32`: no `NaN` from an overflow, and no small value rounded to zero
- Softmax written with your reductions of Module 01, along the classes, the first dimension
- All tests pass (`test_module()`)

### Systems Insights Discovered
- ReLU is a comparison, the others an exponential: several times faster
- Julia carries an overflow on as `Inf`: whether that is harmless depends on the formula, `1 / (1 + Inf)` is 0 but
  `Inf / Inf` is `NaN`
- Subtracting the maximum makes softmax safe and changes nothing
- ReLU's zeros are sparse, but a dense product does not get faster for them

### Ready for Next Steps
Your activations are also those of the package: Module 03's layers take any of them as an argument.

**Next**: Module 03 builds layers, a matrix product, a bias and an activation, and stacks them into networks.
=#
