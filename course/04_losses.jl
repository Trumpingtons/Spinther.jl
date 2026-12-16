# Module 04 of Spinther: Losses.
# The source of notebooks/04_losses.ipynb, src/losses.jl and test/modules/04_losses.jl, written from it by
# scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 04: Losses

Welcome to Module 04! You are about to write the functions that measure how wrong a network's predictions are: the one
number that every step of training will try to make smaller.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 04: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: Tensors (Module 01), activations (Module 02) and layers (Module 03).
**You'll Build**: Log-softmax, and three losses: the mean squared error, the cross-entropy and the binary
cross-entropy.
**You'll Enable**: Training: Module 06's automatic differentiation computes the gradient of a loss, and Module 07's
optimisers follow it.

**Connection Map**:
```
Layers (Module 03) → Losses → Autograd (Module 06)
(predictions ŷ)      (error L(ŷ, y)) (gradients ∇L)
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Write the mean squared error, for regression
2. Write the cross-entropy, for classification over many classes, from a log-softmax that neither overflows nor
   underflows
3. Write the binary cross-entropy, for yes-or-no decisions, and know what its clamp costs in `Float32`
4. Measure the memory a loss takes, and what fusing its steps into one loop saves
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/04_losses.ipynb`.
**Building Side:** The same functions are in the package, in `src/losses.jl`.

```julia
using Spinther   # log_softmax, mse_loss, cross_entropy_loss, binary_cross_entropy_loss, and Modules 01 to 03
```

**Why this matters:**
- **Learning:** the three losses of nearly every network, and the numerical care each needs
- **Building:** Module 08's training loop calls them after the forward pass of Module 03's layers
- **Comparison:** they are the losses of Julia's libraries: Flux's `mse`, `logitcrossentropy` and `binarycrossentropy`,
  Lux's `MSELoss`, `CrossEntropyLoss` and `BinaryCrossEntropyLoss`
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: Module 01 (Tensor). A loss needs only predictions and targets; Modules 02 and 03 make the
predictions, and this module's integration test uses them.

**External Dependencies**: None: `exp` and `log` of a number are the only functions of Julia's library the losses use.

**Spinther Dependencies**: `tensor`, `subtract`, `sum_along`, `mean_along` and `max_along` of Module 01; `softmax`,
`sigmoid` and `relu` of Module 02; `Linear`, `Sequential`, `setup` and `testmode` of Module 03; all from the package,
so that this module works whether or not you finished those.

**Dependency Flow**:
```
Module 01 (Tensor) → Module 04 (Losses) → Module 06 (Autograd) → Module 08 (Training)
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **5.4.3 Loss functions** (p. 208): the loss as the mean over a batch, cross-entropy in 5.4.3.2 (p. 209), and in
  5.4.3.3 (p. 210) how a naive cross-entropy fails in floating point, with the log-sum-exp shift and the clamp
  that this module writes.

In *Speech and Language Processing* (Jurafsky and Martin), draft of 2026-08-19,
[web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/):

- **4.5 The cross-entropy loss function** (p. 101): binary cross-entropy, derived from the likelihood.
- **4.8 Learning in Multinomial Logistic Regression** (p. 111): cross-entropy over many classes.
=#

# %%
using Spinther: tensor, subtract, sum_along, mean_along, max_along, softmax, sigmoid, relu
using Spinther: Linear, Sequential, setup, testmode
using Random

# %% export
export log_softmax, mse_loss, cross_entropy_loss, binary_cross_entropy_loss, BCE_EPSILON

"""The clamp of the binary cross-entropy: predictions are kept in `[BCE_EPSILON, 1 - BCE_EPSILON]`."""
const BCE_EPSILON = 1.0f-7

# %% [markdown]
#=
## 💡 Introduction: What Are Loss Functions?

A loss measures the distance between what a model predicts and what happened. It is the only thing training sees:
without it, a model has no way to know whether a change of its weights made it better.

**The mean squared error**: how far are my numbers?
- For regression: prices, temperatures, positions
- The mean of the squared differences: large errors weigh much more than small ones

| Error $e = \hat{y} - y$ | $-2$ | $-1$ | $-0.5$ | $0$ | $0.5$ | $1$ | $2$ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Loss $e^2$** | $4$ | $1$ | $0.25$ | $0$ | $0.25$ | $1$ | $4$ |
| **Gradient $2e$** | $-4$ | $-2$ | $-1$ | $0$ | $1$ | $2$ | $4$ |

**The cross-entropy**: how much probability did I give to the right class?
- For classification over $C$ classes: digits, words, kinds of image
- Minus the logarithm of the probability of the right class: a confident mistake costs without limit

| Probability of the right class $p$ | $0.99$ | $0.9$ | $0.5$ | $0.1$ | $0.01$ | $10^{-4}$ | $\to 0$ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Loss $-\ln p$** | $0.010$ | $0.105$ | $0.693$ | $2.303$ | $4.605$ | $9.210$ | $\to \infty$ |

**The binary cross-entropy**: how wrong am I about yes or no?
- For two classes, with one probability: spam or not, ill or healthy
- The cross-entropy of that probability and its complement

| Prediction $\hat{y}$ | Target $y = 1$ | Target $y = 0$ |
|:---|:---|:---|
| $\hat{y} \to 1$ | $\mathcal{L} \to 0$ | $\mathcal{L} \to \infty$: a false alarm |
| $\hat{y} = 0.5$ | $\ln 2 \approx 0.693$ | $\ln 2 \approx 0.693$ |
| $\hat{y} \to 0$ | $\mathcal{L} \to \infty$: a miss | $\mathcal{L} \to 0$ |

## 📐 Foundations: Mathematical Background

### Mean Squared Error

$$\mathcal{L}_{\text{MSE}}(\hat{\mathbf{y}}, \mathbf{y}) = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2$$

Squaring makes every error count positively, weighs an error of 10 a hundred times one of 1, and gives a gradient,
$\frac{2}{N}(\hat{\mathbf{y}} - \mathbf{y})$, proportional to the error. It is the likelihood of the targets under
Gaussian noise, so minimising it is maximum likelihood when the noise is Gaussian.

### Cross-Entropy

The network gives a column of $C$ scores, the logits $\mathbf{z}$, for each sample; the target is the class $t$, an
integer from 1 to $C$:

$$\mathcal{L}_{\text{CE}}(\mathbf{z}, t) = -\ln \frac{e^{z_t}}{\sum_{j=1}^{C} e^{z_j}} = -z_t + \ln \sum_{j=1}^{C} e^{z_j}$$

**Classes start at 1.** Julia's arrays do, and so do Spinther's classes: the first class is 1, the class of the digit
0 is 1. TinyTorch and PyTorch number them from 0; a label taken from them needs 1 added.

**The log-sum-exp trick.** $e^{z_j}$ overflows a `Float32` when $z_j > 88.7$. With $c = \max_k z_k$:

$$\ln \sum_j e^{z_j} = c + \ln \sum_j e^{z_j - c}, \qquad
\text{log\_softmax}(\mathbf{z})_i = (z_i - c) - \ln \sum_j e^{z_j - c}$$

Every exponent $z_j - c$ is at most 0, so no exponential overflows, and the largest is $e^0 = 1$, so the sum is at
least 1 and its logarithm never $-\infty$.

### Binary Cross-Entropy

With a probability $\hat{y} \in [0, 1]$ and a target $y \in \{0, 1\}$:

$$\mathcal{L}_{\text{BCE}}(\hat{y}, y) = -\big[y \ln \hat{y} + (1 - y) \ln (1 - \hat{y})\big]$$

One formula for both cases: when $y = 1$ only the first term counts, when $y = 0$ only the second.
=#

# %% [markdown]
#=
## 🏗️ Implementation: Building Loss Functions

In Julia's style each loss is a **function**, `loss(predictions, targets)`, which returns one `Float32`, the mean over
the batch. (TinyTorch gives each loss a class with a `forward` method; Flux's losses are functions, as Spinther's are,
and Lux's are callable structs. Module 06 adds the gradient of each function beside it.)

### Log-Softmax: The Numerically Stable Foundation

Module 02's softmax is already safe from overflow. Why another function? Because the cross-entropy needs the
*logarithm* of a probability, and the logarithm of a softmax loses what a `Float32` cannot hold:

| | $\ln(\text{softmax}(\mathbf{z}))$ | $\text{log\_softmax}(\mathbf{z})$ |
|:---|:---|:---|
| $\mathbf{z} = [100, 200, 300]$, naive softmax | $e^{300} = \infty$, $\frac{\infty}{\infty}$ = `NaN` | $[-200, -100, 0]$ |
| $\mathbf{z} = [100, 200, 300]$, Module 02's softmax | $[e^{-200}, e^{-100}, 1] = [0, 0, 1]$, $\ln 0 = -\infty$ | $[-200, -100, 0]$ |

$e^{-200} \approx 10^{-87}$ is below the smallest `Float32`, about $10^{-45}$, and becomes 0. Log-softmax never forms
it: it subtracts logarithms instead of dividing exponentials, and $-200$ is an ordinary number.
=#

# %% export
"""
    log_softmax(x; dims = 1)

The logarithm of the softmax of `x` along `dims` (each column, by default), computed without overflow or underflow:
`x - max - log(sum(exp(x - max)))`.

TODO: Compute log-softmax with the reductions of Module 01.

APPROACH:
1. `m = max_along(x; dims)`
2. `shifted = subtract(x, m)`: every element at most 0
3. `log_sum = map(log, sum_along(map(exp, shifted); dims))`
4. Return `subtract(shifted, log_sum)`

EXAMPLE:
```julia
julia> log_softmax(Float32[100, 200, 300])
3-element Vector{Float32}:
 -200.0
 -100.0
    0.0
```
"""
function log_softmax(x::AbstractArray; dims = 1)
	# BEGIN SOLUTION
	m = max_along(x; dims)
	shifted = subtract(x, m)
	log_sum = map(log, sum_along(map(exp, shifted); dims))
	return subtract(shifted, log_sum)
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Log-Softmax

**What we're testing**: the values, that their exponentials sum to 1, large logits, small probabilities, the dimension
**Why it matters**: the cross-entropy is built on it, and so is every language model's loss
**Expected**: Julia's own computation in `Float64`; $[-200, -100, 0]$ where $\ln(\text{softmax})$ gives $-\infty$
=#

# %% test
using Random: Xoshiro

function test_unit_log_softmax()
	println("🧪 Unit Test: Log-Softmax...")
	x = Float32[1 0.1; 2 0.2; 3 0.9]
	result = log_softmax(x)
	reference = Float64.(x) .- log.(sum(exp.(Float64.(x)); dims = 1))
	@assert size(result) == (3, 2) && eltype(result) == Float32 && result ≈ Float32.(reference)
	@assert all(abs.(sum(exp.(result); dims = 1) .- 1) .< 1.0f-6) "The exponentials of each column sum to 1"
	large = log_softmax(Float32[100, 101, 102])
	@assert all(isfinite, large) && large ≈ log_softmax(Float32[0, 1, 2])
	@assert log_softmax(Float32[100, 200, 300]) == Float32[-200, -100, 0] "log(softmax) gives -Inf here: log_softmax must not"
	@assert log_softmax(x; dims = 2) ≈ permutedims(log_softmax(permutedims(x)))
	println("✅ Log-softmax works correctly!")
end

test_unit_log_softmax()

# %% [markdown]
#=
### Mean Squared Error: Measuring Continuous Predictions

For regression: a price, a temperature, a position. With a target of 100:

| Prediction $\hat{y}$ | $80$ | $90$ | $95$ | $100$ | $105$ | $110$ | $120$ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Error $e$** | $-20$ | $-10$ | $-5$ | $0$ | $5$ | $10$ | $20$ |
| **Loss $e^2$** | $400$ | $100$ | $25$ | $0$ | $25$ | $100$ | $400$ |

| Loss | $\mathcal{L}(e)$ | $e = \pm 1$ | $e = \pm 5$ | $e = \pm 10$ | Outliers |
|:---|:---|:---:|:---:|:---:|:---|
| **Mean squared error** | $e^2$ | $1$ | $25$ | $100$ | dominate the loss |
| **Mean absolute error** | $\lvert e \rvert$ | $1$ | $5$ | $10$ | count as much as any error |
| **Huber, $\delta = 1$** | $\frac{1}{2}e^2$ if $\lvert e \rvert \le 1$, else $\lvert e \rvert - \frac{1}{2}$ | $0.5$ | $4.5$ | $9.5$ | between the two |

**One size, checked.** The predictions and the targets must have the same size: broadcasting would otherwise compare
each prediction with every target. In Julia the trap is a row: a layer's output of one feature has size $(1, B)$, the
targets a vector of size $(B,)$, a column, and $(1, B) - (B,)$ broadcasts to $B \times B$, a matrix of every
difference, with no error. The check is given: write the loss.
=#

# %% export
"""
    mse_loss(predictions, targets)

The mean squared error of `predictions` against `targets`, which must have one size: a `Float32`.

TODO: Compute the mean of the squared differences.

APPROACH:
1. `subtract(predictions, targets)`
2. Square each difference: `map(abs2, ...)`
3. `mean_along` of the squares, over every element

EXAMPLE:
```julia
julia> mse_loss(Float32[1, 2, 3], Float32[1.5, 2.5, 2.8])
0.18f0
```
"""
function mse_loss(predictions::AbstractArray, targets::AbstractArray)
	size(predictions) == size(targets) || throw(DimensionMismatch(
		"mse_loss needs predictions and targets of one size\n" *
		"  ❌ Sizes $(size(predictions)) and $(size(targets))\n" *
		"  💡 Broadcasting would compare each prediction with every target, a (1, B) row with a (B,) column\n" *
		"  🔧 Make them one size: vec(predictions) turns a 1 × B output into a vector"))
	isempty(predictions) && throw(ArgumentError("mse_loss needs at least one prediction: the mean of nothing is NaN"))
	# BEGIN SOLUTION
	return mean_along(map(abs2, subtract(predictions, targets)))
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Mean Squared Error

**What we're testing**: no error, a known case, a random case against Julia's own, sizes that differ, no predictions
**Why it matters**: the loss of every regression
**Expected**: 0; $\frac{0.25 + 0.25 + 0.04}{3} = 0.18$; an error for a row against a column
=#

# %% test
function test_unit_mse_loss()
	println("🧪 Unit Test: Mean Squared Error...")
	@assert mse_loss(Float32[1, 2, 3], Float32[1, 2, 3]) == 0
	loss = mse_loss(Float32[1, 2, 3], Float32[1.5, 2.5, 2.8])
	@assert loss isa Float32 && loss ≈ 0.18f0
	a, b = randn(Xoshiro(1), Float32, 4, 5), randn(Xoshiro(2), Float32, 4, 5)
	@assert mse_loss(a, b) ≈ sum((a .- b) .^ 2) / 20 && mse_loss(a, b) >= 0
	refused(p, t, kind) = try
		mse_loss(p, t)
		false
	catch error
		error isa kind
	end
	@assert refused(Float32[1 2 3], Float32[1, 2, 3], DimensionMismatch) "A row against a column must be refused"
	@assert refused(Float32[], Float32[], ArgumentError)
	println("✅ Mean squared error works correctly!")
end

test_unit_mse_loss()

# %% [markdown]
#=
### Cross-Entropy: Measuring Classification Confidence

For classes that exclude each other: a digit, a word, a kind of animal. Three classes, cat (1), dog (2) and bird (3),
and the right class is cat:

| Case | Logits $\mathbf{z}$ | Softmax $\mathbf{p}$ | Loss $-\ln p_1$ |
|:---|:---|:---|:---:|
| **Right and confident** | $[5.0, 1.0, 0.1]$ | $[0.975, 0.018, 0.007]$ | $0.025$ |
| **Right but unsure** | $[1.1, 1.0, 0.9]$ | $[0.367, 0.332, 0.301]$ | $1.002$ |
| **Wrong and confident** | $[0.1, 5.0, 1.0]$ | $[0.007, 0.975, 0.018]$ | $4.925$ |

Each loss is computed from the exact softmax, not from the rounded column: rounding $p_1 = 0.0072596$ to $0.007$
first would give $4.962$. Round to show, never before computing.

**Its gradient**, which Module 06 computes, is remarkably simple: $\frac{\partial \mathcal{L}}{\partial z_i} =
p_i - \mathbf{1}[i = t]$. The right class is pushed up by $1 - p_t$, each other class down by its probability; a
confident mistake gets a push near 1, and the push never vanishes as the softmax saturates.

**Targets are integers.** The targets of a batch are a vector of class numbers, one for each column of logits:
`Vector{Int}`. TinyTorch must check that its targets are whole numbers, since its tensors hold only floats; in Julia
the type says it, and a target of 0.5 is refused before your code runs. That a class is between 1 and $C$ still needs
a check, given, since Julia's bounds check would only say that an index is out of range.

**Gathering.** The loss needs one log-probability from each column, `log_probs[targets[b], b]`: a gather, which reads
$B$ numbers. The other way, multiplying the log-probabilities by one-hot targets, a $C \times B$ matrix of zeros and
ones, reads and allocates $C \times B$: for a vocabulary of 50,000 words, 50,000 times more.
=#

# %% export
"""
    cross_entropy_loss(logits, targets)

The mean cross-entropy of `logits`, a `C × B` matrix of scores, one column a sample, against `targets`, a vector of `B`
classes, each from 1 to `C`: a `Float32`. For one sample, a vector of `C` logits and one class.

Takes logits, not probabilities: it computes their log-softmax itself.

TODO: Compute the cross-entropy with your `log_softmax`.

APPROACH:
1. `log_probs = log_softmax(logits; dims = 1)`
2. Add up `log_probs[targets[b], b]` for each sample `b`
3. Return minus their mean

EXAMPLE:
```julia
julia> cross_entropy_loss(Float32[1 1; 1 1; 1 1], [1, 2])   # three classes, all alike: log(3)
1.0986123f0
```
"""
function cross_entropy_loss(logits::AbstractMatrix, targets::AbstractVector{<:Integer})
	n_classes, batch = size(logits)
	(n_classes > 0 && batch > 0) || throw(ArgumentError("cross_entropy_loss needs at least one class and one sample"))
	length(targets) == batch || throw(DimensionMismatch(
		"cross_entropy_loss needs one target for each column of logits\n" *
		"  ❌ $(batch) columns, $(length(targets)) targets\n" *
		"  💡 Logits are (classes, batch): each sample is a column\n" *
		"  🔧 Check which dimension is the batch"))
	outside = unique(filter(t -> !(1 <= t <= n_classes), targets))
	isempty(outside) || throw(ArgumentError(
		"cross_entropy_loss: classes $(outside) are not between 1 and $(n_classes)\n" *
		"  ❌ $(n_classes) classes are numbered 1 to $(n_classes)\n" *
		"  💡 Julia counts from 1: a class 0 comes from a framework that counts from 0\n" *
		"  🔧 Add 1 to every target taken from such a framework"))
	# BEGIN SOLUTION
	log_probs = log_softmax(logits; dims = 1)
	total = 0.0f0
	for b in 1:batch
		total += log_probs[targets[b], b]
	end
	return -total / batch
	# END SOLUTION
end

cross_entropy_loss(logits::AbstractVector, target::Integer) = cross_entropy_loss(reshape(logits, :, 1), [target])

# %% [markdown]
#=
### 🧪 Unit Test: Cross-Entropy

**What we're testing**: confident and right, all classes alike, confident and wrong, the three cases above, large
logits, one sample, targets that are not classes
**Why it matters**: the loss of every classifier and of every language model
**Expected**: near 0; $\ln 3$; large; $0.025$, $1.002$, $4.925$; finite at logits of 100; an error for class 0
=#

# %% test
function test_unit_cross_entropy_loss()
	println("🧪 Unit Test: Cross-Entropy...")
	confident = Float32[10 -10; -10 10; -10 -10]
	@assert cross_entropy_loss(confident, [1, 2]) < 0.01
	@assert cross_entropy_loss(ones(Float32, 3, 2), [1, 2]) ≈ log(3.0f0)
	@assert cross_entropy_loss(Float32[10 -10; -10 -10; -10 10], [2, 2]) > 5
	cases = Float32[5 1.1 0.1; 1 1 5; 0.1 0.9 1]
	@assert isapprox([cross_entropy_loss(cases[:, k], 1) for k in 1:3], Float32[0.0254, 1.0019, 4.9254]; atol = 1.0f-3)
	@assert cross_entropy_loss(cases, [1, 1, 1]) ≈ sum(cross_entropy_loss(cases[:, k], 1) for k in 1:3) / 3
	large = cross_entropy_loss(Float32[100, 50, 25], 1)
	@assert isfinite(large) && large < 1.0f-6
	refused(targets, kind) = try
		cross_entropy_loss(ones(Float32, 3, 2), targets)
		false
	catch error
		error isa kind
	end
	@assert refused([0, 1], ArgumentError) "Class 0 does not exist: classes start at 1"
	@assert refused([1, 4], ArgumentError) && refused([1], DimensionMismatch)
	@assert refused([0.5, 1.0], MethodError) "A class is an integer"
	println("✅ Cross-entropy works correctly!")
end

test_unit_cross_entropy_loss()

# %% [markdown]
#=
### Binary Cross-Entropy: Measuring Yes-or-No Decisions

For two classes and one probability, the output of a sigmoid: spam, fraud, illness. With $y = 1$ for spam:

| Case | $\hat{y}$ | $y$ | Loss |
|:---|:---:|:---:|:---:|
| **Spam, found** | $0.99$ | $1$ | $-\ln 0.99 \approx 0.010$ |
| **Unsure** | $0.51$ | $0$ | $-\ln 0.49 \approx 0.713$ |
| **A false alarm** | $0.95$ | $0$ | $-\ln 0.05 \approx 2.996$ |

| | Binary cross-entropy | Cross-entropy |
|:---|:---|:---|
| **Output** | one probability $\hat{y}$, from a sigmoid | $C$ logits, a column |
| **Classes** | independent yes-or-no trials | exclusive, one of $C$ |
| **Takes** | probabilities in $[0, 1]$ | logits, any numbers |

### The Clamp, and What `Float32` Makes of It

$\ln 0 = -\infty$, so the prediction is first clamped to $[\varepsilon, 1 - \varepsilon]$, with
$\varepsilon = 10^{-7}$:

| $\hat{y}$ | Loss for $y = 1$ | Loss for $y = 0$ |
|:---:|:---:|:---:|
| $1$ | $\approx 10^{-7}$ | $-\ln(1.192 \times 10^{-7}) \approx 15.942$ |
| $0.5$ | $0.693$ | $0.693$ |
| $0$ | $-\ln 10^{-7} \approx 16.118$ | $\approx 10^{-7}$ |

The first and last rows look like mirrors, and are not. Near 1, `Float32` numbers are $6 \times 10^{-8}$ apart, so
$1 - 10^{-7}$ is stored as $0.9999999$, and $1 - 0.9999999$ comes back as $1.192 \times 10^{-7}$: the largest loss is
15.942 against $y = 0$ and 16.118 against $y = 1$. The clamp bounds the loss both ways, which is its purpose; the bound
is set by the format, not by the $\varepsilon$ written down.

The checks are given: the sizes, and predictions and targets in $[0, 1]$. Write the loss.
=#

# %% export
"""
    binary_cross_entropy_loss(predictions, targets)

The mean binary cross-entropy of `predictions`, probabilities in `[0, 1]`, against `targets` in `[0, 1]` of the same
size: a `Float32`. Predictions are clamped to `[BCE_EPSILON, 1 - BCE_EPSILON]`, so the loss is never infinite.

TODO: Compute the binary cross-entropy, clamped.

APPROACH:
1. Clamp each prediction: `clamp(p, BCE_EPSILON, 1 - BCE_EPSILON)`
2. For each pair `(p, y)`, `-(y * log(p) + (1 - y) * log(1 - p))`: `map` takes two arrays
3. `mean_along` of the losses

EXAMPLE:
```julia
julia> binary_cross_entropy_loss(Float32[0.5, 0.5], Float32[1, 0])   # log(2)
0.6931472f0
```
"""
function binary_cross_entropy_loss(predictions::AbstractArray, targets::AbstractArray)
	size(predictions) == size(targets) || throw(DimensionMismatch(
		"binary_cross_entropy_loss needs predictions and targets of one size\n" *
		"  ❌ Sizes $(size(predictions)) and $(size(targets))\n" *
		"  💡 A layer of one output gives a 1 × B row; the targets are often a vector\n" *
		"  🔧 vec(predictions) turns the row into a vector"))
	isempty(predictions) && throw(ArgumentError("binary_cross_entropy_loss needs at least one prediction"))
	for (name, values) in (("predictions", predictions), ("targets", targets))
		all(v -> 0 <= v <= 1, values) || throw(ArgumentError(
			"binary_cross_entropy_loss: $(name) must be in [0, 1]\n" *
			"  ❌ Values from $(minimum(values)) to $(maximum(values))\n" *
			"  💡 It takes probabilities, the output of a sigmoid, not logits\n" *
			"  🔧 Apply sigmoid to the layer's output first"))
	end
	# BEGIN SOLUTION
	clamped = map(p -> clamp(p, BCE_EPSILON, 1 - BCE_EPSILON), predictions)
	losses = map((p, y) -> -(y * log(p) + (1 - y) * log(1 - p)), clamped, targets)
	return mean_along(losses)
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Binary Cross-Entropy

**What we're testing**: right, wrong and unsure predictions, the clamp at 0 and 1, sizes, values outside $[0, 1]$
**Why it matters**: the loss of every yes-or-no classifier
**Expected**: near 0; large; $\ln 2$; 15.942 and 16.118 at the bounds, never `Inf`; errors for a row against a column
and for a probability of 1.2
=#

# %% test
function test_unit_binary_cross_entropy_loss()
	println("🧪 Unit Test: Binary Cross-Entropy...")
	targets = Float32[1, 0, 1, 0]
	@assert binary_cross_entropy_loss(Float32[0.9999, 0.0001, 0.9999, 0.0001], targets) < 0.01
	@assert binary_cross_entropy_loss(Float32[0.0001, 0.9999, 0.0001, 0.9999], targets) > 5
	@assert binary_cross_entropy_loss(fill(0.5f0, 4), targets) ≈ log(2.0f0)
	spam = binary_cross_entropy_loss(Float32[0.9, 0.1, 0.7, 0.3], targets)
	@assert spam ≈ -(2log(0.9f0) + 2log(0.7f0)) / 4
	@assert isapprox(binary_cross_entropy_loss(Float32[1], Float32[0]), 15.942f0; atol = 1.0f-3) "1 - 1e-7 is 0.9999999 in Float32"
	@assert isapprox(binary_cross_entropy_loss(Float32[0], Float32[1]), 16.118f0; atol = 1.0f-3)
	@assert isfinite(binary_cross_entropy_loss(Float32[0, 1, 0, 1], Float32[0, 1, 1, 0]))
	refused(p, t, kind) = try
		binary_cross_entropy_loss(p, t)
		false
	catch error
		error isa kind
	end
	@assert refused(Float32[0.2 0.8], Float32[0, 1], DimensionMismatch)
	@assert refused(Float32[1.2], Float32[1], ArgumentError) "A probability is at most 1"
	@assert refused(Float32[0.5], Float32[-1], ArgumentError)
	println("✅ Binary cross-entropy works correctly!")
end

test_unit_binary_cross_entropy_loss()

# %% [markdown]
#=
## 🔧 Integration: Bringing It Together

| Problem | Output of the network | Loss | Example |
|:---|:---|:---|:---|
| **Regression** | any number, no activation | `mse_loss` | prices, temperatures |
| **Two classes** | a probability, from `sigmoid` | `binary_cross_entropy_loss` | spam, fraud, diagnosis |
| **$C$ classes** | $C$ logits, no activation | `cross_entropy_loss` | digits, words, images |

### Pitfall: The Cross-Entropy Takes Logits

`cross_entropy_loss` computes the log-softmax itself, so it must be given **logits**. Given probabilities, the output
of a softmax already applied, it raises no error and returns a wrong number: it applies a second softmax. In Julia the
mistake is one argument, `Linear(128 => 10, softmax)` as the last layer, and it is PyTorch's most common mistake too,
whose `CrossEntropyLoss` has the same contract.

Take the right and confident case above: its logits $[5.0, 1.0, 0.1]$ give 0.025. Its probabilities
$[0.975, 0.018, 0.007]$ give 0.568, more than twenty times as much, since a second softmax flattens them to
$[0.567, 0.218, 0.215]$: probabilities are between 0 and 1, so no gap between two of them can exceed 1, nor the ratio
of their exponentials $e \approx 2.72$. Training still runs and the loss still falls, then stops early, with no error
to say why. Two checks find it: a confident, right example must give a loss near 0, not near $\ln C$; and the model
must end in a layer with no activation. `binary_cross_entropy_loss` is the other way round: it takes probabilities,
which is why it checks that they are in $[0, 1]$, and `cross_entropy_loss` does not.
=#

# %%
logits = Float32[5, 1, 0.1]
println("From logits:        ", round(cross_entropy_loss(logits, 1); digits = 4))
println("From probabilities: ", round(cross_entropy_loss(softmax(logits), 1); digits = 4), "   ← softmax applied twice")

# %% [markdown]
#=
### How Each Loss Grows With the Error

For a target of 1 and a prediction $p$ that falls from 1: the squared error grows to at most 1; the cross-entropy
without limit, as $p$ goes to 0. The cross-entropy's push on a confident mistake is what trains classifiers fast.
=#

# %%
function analyze_loss_sensitivity()
	println("📊 Analysis: How Each Loss Grows With the Error (target 1)...")
	println("prediction     squared error     cross-entropy")
	for p in Float32[0.99, 0.9, 0.5, 0.1, 0.01, 0.0001]
		println(lpad(p, 10), lpad(round(mse_loss([p], [1.0f0]); digits = 4), 18),
			lpad(round(binary_cross_entropy_loss([p], [1.0f0]); digits = 3), 18))
	end
end

analyze_loss_sensitivity()

# %% [markdown]
#=
## 📊 Systems Analysis: Understanding Loss Function Performance

| Loss | Steps | Time | Memory of its steps |
|:---|:---|:---:|:---:|
| `mse_loss` | subtract, square, mean | $O(B)$ | $O(B)$ |
| `cross_entropy_loss` | maximum, subtract, exponential, sum, logarithm, gather | $O(BC)$ | $O(BC)$ |
| `binary_cross_entropy_loss` | clamp, logarithms, mean | $O(B)$ | $O(B)$ |

For one regression output the squared error reads $B$ numbers; a language model's cross-entropy, over a vocabulary of
$C = 32{,}000$ words, reads $32{,}000\,B$.

First, numerical stability: log-softmax against the logarithm of Module 02's softmax, which is safe from overflow but
not from underflow.
=#

# %%
function analyze_numerical_stability()
	println("📊 Analysis: Numerical Stability...")
	println("logits                 smallest of log(softmax)   smallest of log_softmax")
	for z in (Float32[1, 2, 3], Float32[10, 20, 30], Float32[100, 200, 300], Float32[500, 600, 700])
		println(rpad(string(Int.(z)), 22), lpad(minimum(log.(softmax(z))), 20), lpad(minimum(log_softmax(z)), 26))
	end
end

analyze_numerical_stability()

# %% [markdown]
#=
**What the measurement shows.** From logits 100 apart, the logarithm of the softmax is $-\infty$, and a loss of
$\infty$, as soon as the probability of the right class is below $10^{-45}$; log-softmax gives $-200$ or $-100$, the
exact answer. Module 02's softmax did not overflow; the logarithm taken after it is what fails.

Then memory. Your `cross_entropy_loss` makes, step by step, whole $C \times B$ arrays: the shifted logits, their
exponentials, the log-probabilities. Julia measures what a call allocates, `@allocated`, so the estimate can be
checked. Against it, the same loss written as one loop over each column, *fused*: the maximum, the sum of
exponentials and the right class's logit, read from the logits, with no array made at all. That is what the fused
kernels of PyTorch and of compilers such as Triton do on a GPU.
=#

# %%
"""The cross-entropy in one pass over each column: no array is made."""
function fused_cross_entropy(logits::AbstractMatrix, targets::AbstractVector{<:Integer})
	total = 0.0f0
	for b in axes(logits, 2)
		m = -Inf32
		for c in axes(logits, 1)
			m = max(m, logits[c, b])
		end
		s = 0.0f0
		for c in axes(logits, 1)
			s += exp(logits[c, b] - m)
		end
		total += logits[targets[b], b] - m - log(s)
	end
	return -total / size(logits, 2)
end

function analyze_loss_memory()
	println("📊 Analysis: Memory and Time of the Cross-Entropy...")
	println("classes   batch     logits    yours: allocated     time    fused: allocated     time")
	for (classes, batch) in ((10, 64), (1000, 256), (32_000, 64))
		logits = randn(Xoshiro(1), Float32, classes, batch)
		targets = rand(Xoshiro(2), 1:classes, batch)
		@assert cross_entropy_loss(logits, targets) ≈ fused_cross_entropy(logits, targets)
		allocated_yours = @allocated cross_entropy_loss(logits, targets)
		allocated_fused = @allocated fused_cross_entropy(logits, targets)
		time_yours = minimum(@elapsed(cross_entropy_loss(logits, targets)) for _ in 1:5)
		time_fused = minimum(@elapsed(fused_cross_entropy(logits, targets)) for _ in 1:5)
		mb(bytes) = lpad(string(round(bytes / 1_000_000; digits = 2)), 9) * " MB"
		ms(t) = lpad(string(round(t * 1000; digits = 2)), 8) * " ms"
		println(lpad(classes, 7), lpad(batch, 8), mb(classes * batch * 4), mb(allocated_yours), "   ", ms(time_yours),
			mb(allocated_fused), "   ", ms(time_fused))
	end
end

analyze_loss_memory()

# %% [markdown]
#=
**What the measurement shows.** Your cross-entropy allocates about three times the logits: the shifted logits, their
exponentials and the log-probabilities, each $C \times B$. The fused loop allocates nothing, and is faster, though not
many times: most of the time goes to the $C \times B$ exponentials, which both compute. What fusing saves is memory, and
the traffic to it: on a GPU, where an array written to memory and read back costs more than the arithmetic, that is
most of the time. Both compute the same number.

At the scale of a language model the arrays are what decides:

| | MNIST | ImageNet | a large language model |
|:---|:---:|:---:|:---:|
| **Classes $C$** | $10$ | $1{,}000$ | $32{,}000$ to $128{,}000$ |
| **Batch $B$** | $64$ | $256$ | $2{,}048$ to $8{,}192$ |
| **Logits, $4BC$ bytes** | $2.6$ KB | $1.0$ MB | $262$ MB to $4.19$ GB |
| **Three arrays as large** | $7.7$ KB | $3.1$ MB | $786$ MB to $12.6$ GB |

The language model's column gives the two corners: the small batch with the small vocabulary,
$2{,}048 \times 32{,}000 \times 4$ bytes, and the large with the large, $8{,}192 \times 128{,}000 \times 4$. Each
dimension grows 4 times, the logits 16 times. What production systems do about it:

| Technique | How | What it saves |
|:---|:---|:---|
| **Fused kernels** | logits, softmax and loss in one pass, as above | the intermediate arrays |
| **Hierarchical softmax** | the classes as the leaves of a tree: $\log_2 C$ binary decisions | time: 16 decisions for 50,000 classes |
| **Sampled softmax** | the right class and $K \ll C$ others | time and memory while training |
| **Label smoothing** | targets $(1 - \alpha)\,\mathbf{y} + \frac{\alpha}{C}$ | not memory: logits that grow without limit |
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again, then each loss on the output of a network of Module 03.
=#

# %% test
function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_log_softmax()
	test_unit_mse_loss()
	test_unit_cross_entropy_loss()
	test_unit_binary_cross_entropy_loss()
	println("Running integration scenarios...")
	x = randn(Xoshiro(31), Float32, 4, 6)
	# Classification: three classes, the last layer with no activation
	classifier = Sequential(Linear(4 => 8, relu), Linear(8 => 3))
	ps, st = setup(Xoshiro(32), classifier)
	logits, _ = classifier(x, ps, testmode(st))
	labels = [1, 2, 3, 1, 2, 3]
	z = Float64.(logits)
	reference = -sum(z[labels[b], b] - log(sum(exp.(z[:, b]))) for b in 1:6) / 6
	@assert cross_entropy_loss(logits, labels) ≈ reference
	# Two classes: one output, a sigmoid, a 1 × B row made a vector
	detector = Linear(4 => 1, sigmoid)
	ps_detector, st_detector = setup(Xoshiro(33), detector)
	probabilities, _ = detector(x, ps_detector, st_detector)
	answers = Float32[1, 0, 1, 1, 0, 0]
	p = Float64.(vec(probabilities))
	@assert binary_cross_entropy_loss(vec(probabilities), answers) ≈ -sum(@. answers * log(p) + (1 - answers) * log(1 - p)) / 6
	# Regression: one output, no activation
	regressor = Linear(4 => 1)
	ps_regressor, st_regressor = setup(Xoshiro(34), regressor)
	values, _ = regressor(x, ps_regressor, st_regressor)
	@assert mse_loss(vec(values), zeros(Float32, 6)) ≈ sum(abs2, values) / 6
	# Extreme logits
	@assert isfinite(cross_entropy_loss(Float32[100, -100, 0], 1))
	println("🎉 ALL TESTS PASSED! Module 04 is complete.")
end

test_module()

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: Memory for a Large Vocabulary

A language model with a vocabulary of 50,000 words, a batch of 128, a GPU of 16 GB.

**Compute**:
- The bytes of the logits, in `Float32`; and with your three arrays as large
- Which share of the 16 GB that is: is the loss what to make smaller here?
- The same at $C = 128{,}000$ and $B = 8{,}192$: when do the loss's arrays crowd out the model?

**Consider**: fused kernels, sampled softmax, a smaller floating-point format, computing again instead of storing.

### Question 2: A Slow Loss

A profile of one training step: forward pass 80 ms, loss 120 ms, backward pass 150 ms, with 1000 classes.

**Consider**:
- Is a loss slower than the network's forward pass to be expected? What in it is $O(BC)$?
- What would you measure next, and which technique of the table above would you try first?

### Question 3: A Loss That Becomes Infinite

```
Epoch 1: loss = 2.3
Epoch 2: loss = 1.8
Epoch 3: loss = Inf
```

The logits reach values such as $[150, -80, 200]$. The loss is computed as `-log(softmax(z)[t])`.

**Consider**:
- Which class's probability underflows, and to what?
- Would Module 02's softmax, safe from overflow, avoid it? What does?

### Question 4: A Loss at Inference

A spam filter must answer within 10 ms: the model takes 3 ms, and the code computes the binary cross-entropy of its
output against a threshold, 8 ms more, to get a "confidence".

**Consider**:
- What does a loss need that inference does not have?
- What is the confidence, already, without any loss?

### Question 5: Classes of Very Different Sizes

A cancer detector: 95% of the samples healthy, 5% ill. A model that always answers "healthy" is 95% accurate.

**Compute**, from the formula you wrote, for a batch of 100 with $\hat{y} = 0.05$ for every sample:
1. The mean loss, and the share of it that comes from the 5 ill samples
2. A weight $w$ before the term $y \ln \hat{y}$ such that the 5 ill samples weigh as much as the 95 healthy ones: what
   is $w$ the ratio of?
3. With that weight, the constant prediction that minimises the loss: does always answering "healthy" still pay?

**Insight**: that weight is the `pos_weight` of PyTorch's binary cross-entropy; accuracy says little when the classes
are so unequal, where precision, recall and their F1 say more.

### Question 6: The Batch and the Loss

With a batch of 32 a GPU of 24 GB holds 8 GB; you take a batch of 128.

**Consider**:
- Will it hold 32 GB? Which part of the 8 GB grows with the batch, and which does not?
- What happens to the time of the loss, to its value, and to how noisy it is from one batch to the next?
- How could you get the gradient of a batch of 128 with the memory of a batch of 32? (Its name is gradient
  accumulation.)
=#

# %% [markdown]
#=
## ⭐ Aha Moment: Loss Guides Learning

**What you built:** functions that say, in one number, how wrong a prediction is.

**Why it matters:** without a loss there is no learning. It is the coach that tells the network whether it did well:
the lower, the better, and every step of training tries to lower it. Module 06 computes its gradient, the direction
in which each weight should move to lower it.
=#

# %%
function demo_losses()
	println("🎯 AHA MOMENT: Loss Guides Learning")
	target = Float32[1, 0, 0]
	for (name, prediction) in (("Perfect", Float32[1, 0, 0]), ("Close", Float32[0.9, 0.1, 0.1]), ("Wrong", Float32[0, 1, 1]))
		println(rpad(name, 8), " prediction → loss ", round(mse_loss(prediction, target); digits = 4))
	end
	println("✨ The lower the loss, the better the prediction: training makes it lower.")
end

demo_losses()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Losses

Congratulations! You have built the measure that all learning steers by.

### Key Accomplishments
- Log-softmax, safe from overflow and from underflow
- Three losses: the mean squared error, the cross-entropy from logits, with classes from 1, and the binary
  cross-entropy from probabilities, clamped
- Each checks its inputs, since the wrong size or the wrong kind of input gives a wrong number with no error
- All tests pass (`test_module()`)

### Systems Insights Discovered
- **The logarithm of a softmax underflows**: log-softmax subtracts logarithms instead, and is exact
- **The cross-entropy's memory grows as $B \times C$**: the vocabulary of a language model makes it the largest array
  of the step
- **Fusing the steps of a loss** into one loop removes its arrays and saves time; production kernels do this
- **`Float32` sets the bound of the clamp**, not $\varepsilon$: 15.942 one way, 16.118 the other

### Ready for Next Steps
Your losses turn predictions into the one number a training loop makes smaller.

**Next**: Module 05 brings the data: datasets, and loaders that cut them into batches.
=#
