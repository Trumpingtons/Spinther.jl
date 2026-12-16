# Module 06 of Spinther: Autograd.
# The source of notebooks/06_autograd.ipynb, src/autograd.jl and test/modules/06_autograd.jl, written from it by
# scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 06: Autograd

Welcome to Module 06! You are about to build the engine that makes networks learn: automatic differentiation, the
gradient of a loss with respect to every weight, from one walk back through the computation.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 06: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: Tensors (Module 01), activations (Module 02), layers (Module 03), losses (Module 04) and the data
loader (Module 05).
**You'll Build**: A rule for each function, which says how a gradient passes back through it; a `Variable` that
records the computation as it runs; and `backward!` and `gradient`, which walk that record back from the loss.
**You'll Enable**: Learning: Module 07's optimisers step each weight against its gradient, and Module 08 trains.

**Connection Map**:
```
DataLoader (Module 05) → Autograd → Optimizers (Module 07) → Training (Module 08)
                         (gradients)
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Understand reverse-mode differentiation: one walk back gives the gradient of every weight
2. Write the rule of each function of Modules 01, 02 and 04: its result and its pullback
3. Record the computation as it runs, with a `Variable` that remembers the rule that made it
4. Walk the record in topological order with `backward!`, and take `gradient(loss, ps)` of a network
5. Check every gradient against finite differences, and measure what the record costs in memory and in time
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/06_autograd.ipynb`.
**Building Side:** The same code is in the package, in `src/autograd.jl`.

```julia
using Spinther   # Variable, rrule, backward!, gradient, value_and_gradient, and Modules 01 to 05
```

**Why this matters:**
- **Learning:** the whole of automatic differentiation in one module: the rules, the record and the walk
- **Building:** Module 08's training step is `loss, grads = value_and_gradient(loss_of, ps)`, with your engine
- **Comparison:** each rule is written as Julia's own differentiation libraries write theirs: `rrule(f, args...)`
  returns the result and its pullback, the convention of ChainRulesCore.jl, whose rules Zygote.jl reads; Enzyme.jl
  instead differentiates the compiled code before it runs
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: Modules 01 (Tensor), 02 (Activations) and 04 (Losses): this module gives each of their functions
its rule.

**External Dependencies**: None.

**Spinther Dependencies**: the functions of Modules 01, 02 and 04, which this module extends with a method for a
`Variable`; `Linear`, `Sequential` and `setup` of Module 03, whose networks its tests differentiate. All from the
package, so that this module works whether or not you finished those.

**Dependency Flow**:
```
Modules 01, 02, 04 → Module 06 (Autograd) → Module 07 (Optimizers) → Module 08 (Training)
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **5.4.5 Gradient computation and backpropagation** (p. 213): the chain rule through a network, step by step, and in
  5.4.5.5 (p. 219) why training takes more memory than inference.
- **7.4.1 Forward and reverse mode** (p. 321) and **7.4.2 Activation memory** (p. 324): why training uses reverse
  mode, and the values it must keep until the walk back.
- **7.4.3.1 Recording the backward graph** (p. 326) and **7.4.3.2 Saved tensors and the memory-compute trade-off**
  (p. 328): the record this module builds, node by node, and what each node keeps alive.
- **7.4.4 Tape-based and transform-based differentiation** (p. 331): a record made as the code runs, as here, against
  a derivative made before it runs.
- **7.7.2 Backward pass** (p. 347): the walk back as one step of training.

In *Speech and Language Processing* (Jurafsky and Martin), draft of 2026-08-19,
[web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/):

- **6.6.3 Computation Graphs** (p. 170) and **6.6.4**, backward differentiation on computation graphs (p. 171), with
  a whole network worked through by hand (p. 173).
=#

# %%
import Spinther: add, subtract, multiply, divide, matmul, permute, transpose_dims, reshape_to, masked_fill
import Spinther: sum_along, mean_along, max_along
import Spinther: relu, sigmoid, tanh_activation, gelu, softmax
import Spinther: log_softmax, mse_loss, cross_entropy_loss, binary_cross_entropy_loss
using Spinther: elementwise, memory_footprint, BCE_EPSILON, Linear, Sequential, setup
using Random

# %% export
export Variable, value, record, rrule, unbroadcast, one_hot
export topological_order, backward!, zero_grad!, track, value_and_gradient, gradient

# %% [markdown]
#=
## 💡 Introduction: What Is Automatic Differentiation?

Automatic differentiation is the engine that makes networks learn. Instead of deriving the gradient of every weight
by hand, it records the operations as the forward pass runs, then evaluates the gradients by walking that record
back from the loss.

### The Challenge

A network of three layers computes a loss as functions of functions:

$$\mathcal{L} = f_3\big(W_3, f_2(W_2, f_1(W_1, x))\big)$$

$$\frac{\partial \mathcal{L}}{\partial W_1} = ?, \quad \frac{\partial \mathcal{L}}{\partial W_2} = ?, \quad \frac{\partial \mathcal{L}}{\partial W_3} = ?$$

By hand, for millions of weights and any network you build, it cannot be done.

### The Solution: Computation Graphs

$$\begin{aligned}
\text{Forward pass:} \quad & x \longrightarrow \text{Linear}_1 \longrightarrow \text{ReLU} \longrightarrow \text{Linear}_2 \longrightarrow \mathcal{L} \\
\text{Backward pass:} \quad & \nabla_{x} \longleftarrow \nabla_{\text{Linear}_1} \longleftarrow \nabla_{\text{ReLU}} \longleftarrow \nabla_{\text{Linear}_2} \longleftarrow \nabla_{\mathcal{L}}
\end{aligned}$$

| Pass | What it does | What it keeps | What it does with gradients |
|:---|:---|:---|:---|
| **Forward** | computes $y = f(x)$ | the values its rules will need | records each operation and its inputs |
| **Backward** | applies the chain rule | reads what the forward pass kept | adds each input's share, in reverse order |

Each operation records how to send a gradient back through it. The chain rule joins them.
=#

# %% [markdown]
#=
## 📐 Foundations: The Chain Rule in Action

### Two Ways to Differentiate

The chain rule multiplies a chain of Jacobians, and a product can be evaluated from either end. **Forward mode**
starts at an input and carries derivatives forward with the values, $\partial(\cdot)/\partial w_i$ beside every
intermediate, so that it reaches the loss with $\partial \mathcal{L}/\partial w_i$ for the one weight $w_i$ it set
out from. **Reverse mode** starts at the loss and pulls derivatives back to the inputs,
$\partial \mathcal{L}/\partial(\cdot)$ beside every intermediate, so that it reaches the weights with
$\partial \mathcal{L}/\partial w_i$ for *every* weight at once.

Training has the shape that makes the two costs differ: many inputs, one output. A model of $N$ weights gives one
loss, so forward mode needs $N$ sweeps for the gradient and reverse mode one. At $N = 1{,}000{,}000$ and a
millisecond a sweep, forward mode spends about 17 minutes on the gradient of one step, where reverse mode spends a
few milliseconds. Reverse mode is not a cleverer chain rule: it is the same chain rule, grouped in the direction that
fits the problem. (With one input and many outputs, such as how a whole trajectory depends on its starting point,
forward mode wins by the same argument.)

Nothing is free. Forward mode keeps no history: values and derivatives travel together. Reverse mode cannot start
until the forward pass has finished, so every intermediate its rules will read must stay alive until then. That
history is the record this module builds, and its cost is what 📊 Systems Analysis measures at the end.

### Mathematical Foundation

For a composite function $f(g(x))$, the chain rule says:

$$\frac{df}{dx} = \frac{df}{dg} \cdot \frac{dg}{dx}$$

### A Computation Graph by Hand

Take $\mathcal{L} = (x \cdot y + 5)^2$ at $x = 2$, $y = 3$:

$$\begin{aligned}
\textbf{Forward:} \quad & z = x \cdot y = 6, \qquad w = z + 5 = 11, \qquad \mathcal{L} = w^2 = 121 \\[0.5em]
\textbf{Backward:} \quad & \frac{\partial \mathcal{L}}{\partial \mathcal{L}} = 1, \qquad
\frac{\partial \mathcal{L}}{\partial w} = 2w = 22, \qquad
\frac{\partial \mathcal{L}}{\partial z} = \frac{\partial \mathcal{L}}{\partial w} \cdot 1 = 22 \\
& \frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial z} \cdot y = 66, \qquad
\frac{\partial \mathcal{L}}{\partial y} = \frac{\partial \mathcal{L}}{\partial z} \cdot x = 44
\end{aligned}$$

| Node | Expression | Operation | What its rule keeps | Inputs | Gradient |
|:---:|:---|:---:|:---|:---:|:---|
| 1 | $x = 2$ | a leaf | nothing | none | $\nabla_x = 66$ |
| 2 | $y = 3$ | a leaf | nothing | none | $\nabla_y = 44$ |
| 3 | $z = x \cdot y$ | `multiply` | $x = 2$, $y = 3$ | $x, y$ | $\nabla_z = 22$ |
| 4 | $w = z + 5$ | `add` | the sizes of $z$ and $5$ | $z$ | $\nabla_w = 22$ |
| 5 | $\mathcal{L} = w \cdot w$ | `multiply` | $w = 11$, twice | $w$, $w$ | $\nabla_{\mathcal{L}} = 1$, the seed |

The memory of training is about twice the weights, their values and their gradients, plus what every node keeps.
The Aha Moment at the end computes this example with your engine.
=#

# %% [markdown]
#=
## 🏗️ Implementation: Building the Autograd Engine

### Rules, in Julia's Style

Every function that a gradient passes through needs two halves:
1. **Forward**: compute the result, and keep what the backward half will need
2. **Backward**: given the gradient of the loss with respect to the result, $\bar{y}$, give the gradient with respect
   to each input, $\bar{x}_i = \bar{y} \cdot \partial y / \partial x_i$, a vector-Jacobian product

TinyTorch gives each operation a class with a `forward` and a `backward` method. Julia's own libraries write one
function instead, a **rule**: `rrule(f, args...)` computes `f(args...)` and returns it with its **pullback**, a closure
that takes $\bar{y}$ and returns a tuple with $\bar{x}_i$ for each argument. What the backward half needs is simply
what the closure captures: no separate store of saved tensors.

```julia
function rrule(::typeof(add), a, b)
	y = add(a, b)
	add_pullback(Δ) = (unbroadcast(Δ, a), unbroadcast(Δ, b))
	return y, add_pullback
end
```

`::typeof(add)` makes this the method for the function `add` itself: each function has a type of its own, and
dispatch picks its rule. The rules take plain arrays and return plain arrays; they know nothing of recording. An
argument that has no gradient, such as an integer label or a mask, gets `nothing`.

| Group | Functions | What the pullback does |
|:---|:---|:---|
| **Arithmetic** | `add`, `subtract`, `multiply`, `divide`, `matmul` | the product rule and its relatives, then sums over broadcast dimensions |
| **Shape** | `permute`, `transpose_dims`, `reshape_to`, indexing, `copy`, `masked_fill` | moves the gradient back to where each element came from |
| **Reductions** | `sum_along`, `mean_along`, `max_along` | spreads one gradient back over the elements it summarised |
| **Activations** | `relu`, `sigmoid`, `tanh_activation`, `gelu`, `softmax` | multiplies by the derivative, often from the output alone |
| **Losses** | `mse_loss`, `binary_cross_entropy_loss`, `cross_entropy_loss`, `log_softmax` | where every walk back begins |

The rules first; then the `Variable` that records them, and the walk back.
=#

# %% export
"""
    rrule(f, args...; kwargs...)

The rule of `f`: its result `y = f(args...; kwargs...)` and its pullback, a function that takes the gradient of the
loss with respect to `y` and returns a tuple with the gradient with respect to each argument, or `nothing` for one
without. Each function this module differentiates has a method; this one says that `f` has none.
"""
function rrule(f, args...; kwargs...)
	throw(ArgumentError(
		"$(nameof(f)) has no rule: a gradient cannot pass back through it\n" *
		"  💡 Each function that a Variable goes through needs a method of rrule\n" *
		"  🔧 Write rrule(::typeof($(nameof(f))), args...) returning its result and its pullback"))
end

# %% [markdown]
#=
### Broadcasting in Gradients

The forward pass broadcasts; the backward pass must undo it. Adding a bias $b$ of length 128 to a batch $x$ of size
$(128, 32)$, 32 samples as columns, adds $b_j$ to every column:

$$y_{jb} = x_{jb} + b_j$$

Each $b_j$ took part in 32 results, so by the chain rule its gradient is the sum of theirs:

$$\frac{\partial \mathcal{L}}{\partial b_j} = \sum_{b=1}^{32} \frac{\partial \mathcal{L}}{\partial y_{jb}} \frac{\partial y_{jb}}{\partial b_j} = \sum_{b=1}^{32} \bar{y}_{jb}$$

$$\begin{bmatrix} y_{11} & y_{12} \\ y_{21} & y_{22} \end{bmatrix} = \begin{bmatrix} x_{11} & x_{12} \\ x_{21} & x_{22} \end{bmatrix} + \begin{bmatrix} b_1 \\ b_2 \end{bmatrix}
\quad \Longrightarrow \quad \nabla_b \mathcal{L} = \begin{bmatrix} \bar{y}_{11} + \bar{y}_{12} \\ \bar{y}_{21} + \bar{y}_{22} \end{bmatrix}$$

Julia matches dimensions from the first (Module 01), so broadcasting stretches an input in two ways, and the gradient
is summed back in both:

| An input that | Example | The gradient is summed |
|:---|:---|:---|
| **has fewer dimensions** | a bias `(128,)` with a batch `(128, 32)` | along the dimensions it lacks, the last ones |
| **has size 1 in a dimension** | `(1, 10)` with `(5, 10)` | along that dimension, kept with size 1 |
| **is a number** | `add(x, 2)` | along all of them, to a number |

(NumPy matches dimensions from the last, so in TinyTorch the missing dimensions are the first.)
=#

# %% export
"""
    unbroadcast(Δ, x)

The gradient `Δ`, of the size of a broadcast result, summed back to the size of the input `x`: along every
dimension that `x` lacks or has of size 1, and to a number if `x` is a number.

TODO: Sum `Δ` back to the size of `x`.

APPROACH:
1. If `x` is a number, return `Δ` if it is a number too, else `sum_along(Δ)`
2. If `size(Δ) == size(x)`, return `Δ` unchanged
3. The dimensions to sum: each `d` in `1:ndims(Δ)` with `d > ndims(x)` or `size(x, d) == 1`
4. `sum_along(Δ; dims)` keeps them with size 1: `reshape` the sum to `size(x)`

EXAMPLE:
```julia
julia> unbroadcast(ones(Float32, 3, 4), zeros(Float32, 3))
3-element Vector{Float32}:
 4.0
 4.0
 4.0
```

HINT: `Tuple(d for d in 1:ndims(Δ) if ...)` collects the dimensions.
"""
function unbroadcast(Δ, x)
	# BEGIN SOLUTION
	x isa Number && return Δ isa Number ? Δ : sum_along(Δ)
	size(Δ) == size(x) && return Δ
	dims = Tuple(d for d in 1:ndims(Δ) if d > ndims(x) || size(x, d) == 1)
	return reshape(sum_along(Δ; dims), size(x))
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Broadcast Gradient Reduction

**What we're testing**: the gradient of every pattern of broadcasting, summed back to the input's size
**Why it matters**: a gradient of the wrong size stops training; one summed along the wrong dimension trains it wrong
**Expected**: a bias summed over the batch, a dimension of size 1 kept, both at once, nothing to do, a number
=#

# %% test
using Random: Xoshiro

function test_unit_unbroadcast()
	println("🧪 Unit Test: unbroadcast...")
	reduced = unbroadcast(ones(Float32, 128, 32), zeros(Float32, 128))
	@assert size(reduced) == (128,) && all(==(32), reduced) "A bias is summed over the batch, the last dimension"
	println("  ✓ A missing last dimension is summed")
	reduced = unbroadcast(ones(Float32, 5, 10), zeros(Float32, 1, 10))
	@assert size(reduced) == (1, 10) && all(==(5), reduced) "A dimension of size 1 is summed and kept"
	println("  ✓ A dimension of size 1 is summed")
	reduced = unbroadcast(ones(Float32, 10, 5, 32), zeros(Float32, 10, 1))
	@assert size(reduced) == (10, 1) && all(==(5 * 32), reduced) "Both at once"
	println("  ✓ Both at once")
	Δ = randn(Xoshiro(1), Float32, 10, 5)
	@assert unbroadcast(Δ, zeros(Float32, 10, 5)) === Δ "Nothing to sum: Δ itself"
	println("  ✓ Nothing to sum")
	@assert unbroadcast(ones(Float32, 128, 32), 2.0f0) == 128 * 32 "A number receives the sum of everything"
	println("  ✓ A number")
	println("✅ unbroadcast works correctly!")
end

test_unit_unbroadcast()

# %% [markdown]
#=
### The Rules of Arithmetic

| Operation | Forward | What it keeps | Gradients |
|:---|:---|:---|:---|
| `add(a, b)` | $y = a + b$ | the inputs, for their sizes | $\bar{a} = \bar{y}$, $\bar{b} = \bar{y}$ |
| `subtract(a, b)` | $y = a - b$ | the same | $\bar{a} = \bar{y}$, $\bar{b} = -\bar{y}$ |
| `multiply(a, b)` | $y = a \odot b$ | $a$ and $b$ | $\bar{a} = \bar{y} \odot b$, $\bar{b} = \bar{y} \odot a$ |
| `divide(a, b)` | $y = a / b$ | $a$ and $b$ | $\bar{a} = \bar{y} / b$, $\bar{b} = -\bar{y} \odot a / b^2$ |

Each gradient is then summed back to its input's size with `unbroadcast`. Subtraction is the one whose sign goes
missing; division carries the quotient rule:

```
Forward:  a = [2, 3] ⊙ b = [4, 5]  →  y = [8, 15]
Backward: ȳ = [1, 1]  →  ā = ȳ ⊙ b = [4, 5],  b̄ = ȳ ⊙ a = [2, 3]
```

Write each pullback with your functions of Module 01: `multiply(Δ, b)`, not `Δ .* b`.
=#

# %% export
"""
    rrule(::typeof(add), a, b)

The rule of `add`: `y = a + b`, broadcast; each input's gradient is `Δ` itself, summed back to its size.

TODO: Return the gradient of `a` and the gradient of `b`.

APPROACH:
1. `∂(a + b)/∂a = 1` and `∂(a + b)/∂b = 1`: each gets `Δ`
2. Sum each back to its input's size: `unbroadcast(Δ, a)`, `unbroadcast(Δ, b)`

EXAMPLE:
```julia
julia> y, pullback = rrule(add, Float32[1 2; 3 4], Float32[10, 20]);

julia> pullback(ones(Float32, 2, 2))
(Float32[1.0 1.0; 1.0 1.0], Float32[2.0, 2.0])
```
"""
function rrule(::typeof(add), a, b)
	y = add(a, b)
	function add_pullback(Δ)
		# BEGIN SOLUTION
		return unbroadcast(Δ, a), unbroadcast(Δ, b)
		# END SOLUTION
	end
	return y, add_pullback
end

"""
    rrule(::typeof(subtract), a, b)

The rule of `subtract`: `y = a - b`; `a` gets `Δ`, `b` gets `-Δ`, each summed back to its size.

TODO: Return the gradient of `a` and the gradient of `b`.

HINT: `multiply(Δ, -1)` is `-Δ`; the minus sign is the whole difference from `add`.
"""
function rrule(::typeof(subtract), a, b)
	y = subtract(a, b)
	function subtract_pullback(Δ)
		# BEGIN SOLUTION
		return unbroadcast(Δ, a), unbroadcast(multiply(Δ, -1), b)
		# END SOLUTION
	end
	return y, subtract_pullback
end

"""
    rrule(::typeof(multiply), a, b)

The rule of `multiply`: `y = a ⊙ b`; each input's gradient is `Δ` times the *other* input, summed back to its size.

TODO: Return the gradient of `a` and the gradient of `b`.

APPROACH:
1. `∂(a ⊙ b)/∂a = b`: `unbroadcast(multiply(Δ, b), a)`
2. `∂(a ⊙ b)/∂b = a`: `unbroadcast(multiply(Δ, a), b)`

EXAMPLE:
```julia
julia> y, pullback = rrule(multiply, Float32[2, 3], Float32[4, 5]);

julia> pullback(Float32[1, 1])
(Float32[4.0, 5.0], Float32[2.0, 3.0])
```
"""
function rrule(::typeof(multiply), a, b)
	y = multiply(a, b)
	function multiply_pullback(Δ)
		# BEGIN SOLUTION
		return unbroadcast(multiply(Δ, b), a), unbroadcast(multiply(Δ, a), b)
		# END SOLUTION
	end
	return y, multiply_pullback
end

"""
    rrule(::typeof(divide), a, b)

The rule of `divide`: `y = a / b`; `a` gets `Δ / b`, `b` gets `-Δ ⊙ a / b²`, each summed back to its size.

TODO: Return the gradient of `a` and the gradient of `b`.

APPROACH:
1. `∂(a / b)/∂a = 1 / b`: `unbroadcast(divide(Δ, b), a)`
2. `∂(a / b)/∂b = -a / b²`: `Δ` times `divide(multiply(a, -1), multiply(b, b))`, summed back to the size of `b`

EXAMPLE:
```julia
julia> y, pullback = rrule(divide, Float32[8, 12], Float32[2, 3]);

julia> pullback(Float32[1, 1])
(Float32[0.5, 0.33333334], Float32[-2.0, -1.3333334])
```
"""
function rrule(::typeof(divide), a, b)
	y = divide(a, b)
	function divide_pullback(Δ)
		# BEGIN SOLUTION
		Δa = unbroadcast(divide(Δ, b), a)
		Δb = unbroadcast(multiply(Δ, divide(multiply(a, -1), multiply(b, b))), b)
		return Δa, Δb
		# END SOLUTION
	end
	return y, divide_pullback
end

# %% [markdown]
#=
### The Rule of Matrix Multiplication

$$Y = A B, \qquad Y_{ij} = \sum_k A_{ik} B_{kj} \quad \Longrightarrow \quad \frac{\partial Y_{ij}}{\partial A_{ik}} = B_{kj}, \quad \frac{\partial Y_{ij}}{\partial B_{kj}} = A_{ik}$$

Summed over the results each element took part in:

$$\bar{A} = \bar{Y} B^\top, \qquad \bar{B} = A^\top \bar{Y}$$

```
Forward:  A (m × k) · B (k × n) = Y (m × n)
Backward: Ȳ (m × n) · Bᵀ (n × k) = Ā (m × k) ✓
          Aᵀ (k × m) · Ȳ (m × n) = B̄ (k × n) ✓
```

Your `matmul` of Module 01 takes three kinds of arguments, and the rule must follow each:

| Arguments | Result | $\bar{A}$ | $\bar{B}$ |
|:---|:---|:---|:---|
| two vectors | a 0-dimensional array, the dot product | $\bar{y} \, b$ | $\bar{y} \, a$ |
| a matrix and a vector | a vector | $\bar{y}$ as a column times $b$ as a row | $A^\top \bar{y}$ |
| two matrices, or two batches of them | a matrix, or a batch | $\bar{Y} B^\top$ | $A^\top \bar{Y}$ |

`transpose_dims` swaps the first two dimensions, so it transposes each matrix of a batch too: the batch is the last
dimension.
=#

# %% export
"""
    rrule(::typeof(matmul), a, b)

The rule of `matmul`: `Ā = Ȳ Bᵀ` and `B̄ = Aᵀ Ȳ`, for two vectors, a matrix and a vector, two matrices or two
batches of matrices.

TODO: Return the gradient of `a` and the gradient of `b`.

APPROACH:
1. Two vectors: `Δ` is a 0-dimensional array; `Δ[]` is its number: `multiply(Δ[], b)`, `multiply(Δ[], a)`
2. A matrix and a vector `b` of length `k`: `Ā = matmul(reshape(Δ, :, 1), reshape(b, 1, :))`, the outer product,
   and `B̄ = matmul(transpose_dims(a), Δ)`
3. Otherwise: `matmul(Δ, transpose_dims(b))` and `matmul(transpose_dims(a), Δ)`

EXAMPLE:
```julia
julia> y, pullback = rrule(matmul, Float32[1 2], Float32[3; 4;;]);

julia> pullback(ones(Float32, 1, 1))
(Float32[3.0 4.0], Float32[1.0; 2.0;;])
```

HINT: Check the sizes: `Ā` has the size of `a`, `B̄` the size of `b`.
"""
function rrule(::typeof(matmul), a, b)
	y = matmul(a, b)
	function matmul_pullback(Δ)
		# BEGIN SOLUTION
		if ndims(a) == 1
			return multiply(Δ[], b), multiply(Δ[], a)
		elseif ndims(b) == 1
			return matmul(reshape(Δ, :, 1), reshape(b, 1, :)), matmul(transpose_dims(a), Δ)
		else
			return matmul(Δ, transpose_dims(b)), matmul(transpose_dims(a), Δ)
		end
		# END SOLUTION
	end
	return y, matmul_pullback
end

# %% [markdown]
#=
### 🧪 Unit Test: Arithmetic Backward Passes

**What we're testing**: the pullbacks of `add`, `subtract`, `multiply`, `divide` and `matmul`, against gradients
worked out by hand
**Why it matters**: a gradient of the right size and the wrong value trains a model that quietly learns the wrong
thing; a transposed `matmul` gradient and a subtraction without its minus sign have the right sizes
**Expected**: `add` passes the gradient on, `subtract` negates the second, `multiply` swaps the inputs, `divide`
carries the square of the divisor, `matmul` matches $\bar{Y} B^\top$ and $A^\top \bar{Y}$
=#

# %% test
function test_unit_arithmetic_backward()
	println("🧪 Unit Test: Arithmetic Backward Passes...")
	a, b, Δ = Float32[1, 2, 3], Float32[4, 5, 6], Float32[1, 1, 1]
	@assert last(rrule(add, a, b))(Δ) == (Δ, Δ) "add passes the gradient on to both"
	@assert last(rrule(subtract, a, b))(Δ) == (Δ, -Δ) "subtract negates the gradient of the second"
	@assert last(rrule(multiply, a, b))(Δ) == (b, a) "multiply gives each the other input"
	Δa, Δb = last(rrule(divide, a, b))(Δ)
	@assert Δa ≈ 1 ./ b && Δb ≈ -a ./ b .^ 2 "divide: 1/b and -a/b²"
	A, B, G = Float32[1 2; 3 4], Float32[5 6; 7 8], Float32[1 2; 3 4]
	ΔA, ΔB = last(rrule(matmul, A, B))(G)
	@assert ΔA ≈ G * B' && ΔB ≈ A' * G "matmul: Ȳ Bᵀ and Aᵀ Ȳ"
	ΔA, Δv = last(rrule(matmul, A, Float32[1, 2]))(Float32[1, 1])
	@assert ΔA ≈ Float32[1, 1] * Float32[1, 2]' && Δv ≈ A' * Float32[1, 1] "a matrix times a vector"
	Δu, Δv = last(rrule(matmul, Float32[1, 2], Float32[3, 4]))(fill(2.0f0))
	@assert Δu == Float32[6, 8] && Δv == Float32[2, 4] "two vectors: the dot product"
	X, Y = randn(Xoshiro(2), Float32, 2, 3, 4), randn(Xoshiro(3), Float32, 3, 5, 4)
	ΔX, ΔY = last(rrule(matmul, X, Y))(ones(Float32, 2, 5, 4))
	@assert all(ΔX[:, :, t] ≈ ones(Float32, 2, 5) * Y[:, :, t]' && ΔY[:, :, t] ≈ X[:, :, t]' * ones(Float32, 2, 5) for t in 1:4) "a batch: each matrix, along the last dimension"
	println("✅ Arithmetic backward passes work correctly!")
end

test_unit_arithmetic_backward()

# %% [markdown]
#=
### The Rules of Shape

These move elements without changing them, so their pullbacks move each gradient back to where its element came
from.

**`permute(a, order)`**: dimension `d` of the result is dimension `order[d]` of `a`. To send the gradient home, permute
it by the *inverse* permutation: `invperm(order)`, with `invperm([2, 3, 1]) == [3, 1, 2]`. Permuting by `order` again
works for a transpose only because swapping twice changes nothing; with three dimensions it is wrong.
(TinyTorch takes `np.argsort(axes)`, the same thing.)

**`transpose_dims(a, d1, d2)`**: a swap is its own inverse: transpose the gradient the same way.

**`reshape_to(a, dims...)`**: the same elements in the same order, grouped anew: reshape the gradient back to
`size(a)`.

**Indexing, `x[I...]`**: the elements chosen get their gradient, the others 0:

$$Y = A[I] \quad \Longrightarrow \quad \bar{A} = 0, \text{ then } \bar{A}[I] \mathrel{+}= \bar{Y}$$

`+=`, not `=`: an index chosen twice, `x[[1, 1]]`, took part twice, and its gradient is the sum of both. This is the
first pullback that builds an array of the size of its *input*. Module 11 uses the same scatter-add for the rows of an
embedding.

**`copy(x)`**: nothing changed, so the gradient passes through. **`masked_fill(a, mask, value)`**: the masked
positions were replaced by a constant, so they get no gradient: `masked_fill(Δ, mask, 0)`.
=#

# %% export
"""
    rrule(::typeof(permute), a, order)

The rule of `permute`: the gradient permuted back by the inverse permutation; `order` gets `nothing`.

TODO: Return the gradient of `a` and `nothing`.

HINT: `invperm(collect(order))` is the inverse permutation.
"""
function rrule(::typeof(permute), a, order)
	y = permute(a, order)
	function permute_pullback(Δ)
		# BEGIN SOLUTION
		return permute(Δ, invperm(collect(order))), nothing
		# END SOLUTION
	end
	return y, permute_pullback
end

"""
    rrule(::typeof(transpose_dims), a, d1 = 1, d2 = 2)

The rule of `transpose_dims`: the gradient with the same two dimensions swapped back; `d1` and `d2` get `nothing`.

TODO: Return the gradient of `a`, then `nothing` twice.
"""
function rrule(::typeof(transpose_dims), a, d1 = 1, d2 = 2)
	y = transpose_dims(a, d1, d2)
	function transpose_pullback(Δ)
		# BEGIN SOLUTION
		return transpose_dims(Δ, d1, d2), nothing, nothing
		# END SOLUTION
	end
	return y, transpose_pullback
end

"""
    rrule(::typeof(reshape_to), a, dims...)

The rule of `reshape_to`: the gradient reshaped back to the size of `a`; each of `dims` gets `nothing`.

TODO: Return the gradient of `a`, then `nothing` for each of `dims`.

HINT: `map(_ -> nothing, dims)...` gives one `nothing` for each.
"""
function rrule(::typeof(reshape_to), a, dims...)
	y = reshape_to(a, dims...)
	function reshape_pullback(Δ)
		# BEGIN SOLUTION
		return reshape(Δ, size(a)), map(_ -> nothing, dims)...
		# END SOLUTION
	end
	return y, reshape_pullback
end

"""
    rrule(::typeof(getindex), x, I...)

The rule of indexing, `x[I...]`: an array of zeros of the size of `x`, with the gradient added at each position
chosen; each index gets `nothing`.

TODO: Scatter the gradient back into the positions `I` chose, adding where a position was chosen twice.

APPROACH:
1. `Δx = zeros(Float32, size(x))`
2. `positions = LinearIndices(x)[I...]`: the position in `x` of each element of the result, a number for one element
3. For each `(p, d)` in `zip(positions, Δ)`: `Δx[p] += d`
4. Return `Δx`, then `nothing` for each index

EXAMPLE:
```julia
julia> y, pullback = rrule(getindex, Float32[1, 2, 3, 4], [2, 2, 4]);

julia> first(pullback(Float32[10, 20, 30]))
4-element Vector{Float32}:
  0.0
 30.0
  0.0
 30.0
```

HINT: `zip` of a number and a number gives one pair, so one element chosen needs no case of its own.
"""
function rrule(::typeof(getindex), x::AbstractArray, I...)
	y = x[I...]
	function getindex_pullback(Δ)
		# BEGIN SOLUTION
		Δx = zeros(Float32, size(x))
		positions = LinearIndices(x)[I...]
		for (p, d) in zip(positions, Δ)
			Δx[p] += d
		end
		return Δx, map(_ -> nothing, I)...
		# END SOLUTION
	end
	return y, getindex_pullback
end

"""
    rrule(::typeof(copy), x)

The rule of `copy`: the gradient passes through unchanged.

TODO: Return a tuple with `Δ`.
"""
function rrule(::typeof(copy), x)
	y = copy(x)
	function copy_pullback(Δ)
		# BEGIN SOLUTION
		return (Δ,)
		# END SOLUTION
	end
	return y, copy_pullback
end

"""
    rrule(::typeof(masked_fill), a, mask, value)

The rule of `masked_fill`: the gradient, with 0 where `mask` is `true`; `mask` and `value` get `nothing`.

TODO: Return the gradient of `a`, then `nothing` twice.

HINT: `masked_fill(Δ, mask, 0)` is the gradient with the masked positions set to 0.
"""
function rrule(::typeof(masked_fill), a, mask, value)
	y = masked_fill(a, mask, value)
	function masked_fill_pullback(Δ)
		# BEGIN SOLUTION
		return masked_fill(Δ, mask, 0), nothing, nothing
		# END SOLUTION
	end
	return y, masked_fill_pullback
end

# %% [markdown]
#=
### The Rules of Reductions

A reduction summarises many elements in one; its pullback spreads one gradient back over all of them.

| Reduction | Forward | Each element's derivative | Gradient |
|:---|:---|:---|:---|
| `sum_along` | $z = \sum_i a_i$ | $1$ | $\bar{z}$ for every element |
| `mean_along` | $z = \frac{1}{n}\sum_i a_i$ | $1/n$ | $\bar{z}/n$ for every element |
| `max_along` | $z = \max_i a_i$ | $1$ for the largest, $0$ for the rest | $\bar{z}$ for the largest, shared among ties |

With `dims`, the result keeps the reduced dimensions with size 1, so `multiply(ones(Float32, size(a)), Δ)` broadcasts
`Δ` back over them; without, `Δ` is a number and the same call fills an array with it. One line for both.

For the maximum, the winners are the elements equal to it: `elementwise((v, m) -> v == m ? 1 : 0, a, m)` marks them,
broadcasting the maximum `m` along `dims`. Where several tie, the gradient is shared equally among them (PyTorch's
`max` gives it to one of them instead).
=#

# %% export
"""
    rrule(::typeof(sum_along), a; dims = nothing)

The rule of `sum_along`: every element of `a` gets the gradient of the sum it took part in.

TODO: Return a tuple with `Δ` broadcast back to the size of `a`.

HINT: `multiply(ones(Float32, size(a)), Δ)`, whether `Δ` is a number or an array with size 1 along `dims`.
"""
function rrule(::typeof(sum_along), a; dims = nothing)
	y = sum_along(a; dims)
	function sum_pullback(Δ)
		# BEGIN SOLUTION
		return (multiply(ones(Float32, size(a)), Δ),)
		# END SOLUTION
	end
	return y, sum_pullback
end

"""
    rrule(::typeof(mean_along), a; dims = nothing)

The rule of `mean_along`: every element gets the gradient of its mean, divided by the number of elements averaged.

TODO: Return a tuple with `Δ` broadcast back to the size of `a`, divided by the count.

APPROACH:
1. The count: `length(a)` without `dims`, else the product of `size(a, d)` for each `d` in `Tuple(dims)`
2. `divide(multiply(ones(Float32, size(a)), Δ), count)`
"""
function rrule(::typeof(mean_along), a; dims = nothing)
	y = mean_along(a; dims)
	function mean_pullback(Δ)
		# BEGIN SOLUTION
		count = dims === nothing ? length(a) : prod(size(a, d) for d in Tuple(dims))
		return (divide(multiply(ones(Float32, size(a)), Δ), count),)
		# END SOLUTION
	end
	return y, mean_pullback
end

"""
    rrule(::typeof(max_along), a; dims = nothing)

The rule of `max_along`: the gradient goes to the largest elements, shared equally among ties, and 0 to the rest.

TODO: Return a tuple with the gradient of `a`.

APPROACH:
1. `winners = elementwise((v, top) -> v == top ? 1 : 0, a, m)`: 1 where `a` equals its maximum `m`
2. `ties = sum_along(winners; dims)`: how many share each maximum
3. `multiply(winners, divide(Δ, ties))`

EXAMPLE:
```julia
julia> y, pullback = rrule(max_along, Float32[1 5; 4 2]; dims = 1);

julia> first(pullback(Float32[10 20]))
2×2 Matrix{Float32}:
  0.0  20.0
 10.0   0.0
```
"""
function rrule(::typeof(max_along), a; dims = nothing)
	m = max_along(a; dims)
	function max_pullback(Δ)
		# BEGIN SOLUTION
		winners = elementwise((v, top) -> v == top ? 1 : 0, a, m)
		ties = sum_along(winners; dims)
		return (multiply(winners, divide(Δ, ties)),)
		# END SOLUTION
	end
	return m, max_pullback
end

# %% [markdown]
#=
### 🧪 Unit Test: Shape and Reduction Backward Passes

**What we're testing**: where each pullback of shape and of reduction puts the gradient, against gradients worked
out by hand
**Why it matters**: these move gradients rather than scale them; a permutation that is not inverted, an index chosen
twice that keeps one of its gradients, or a maximum that rewards every element, all have the right sizes
**Expected**: `permute` inverts its order, `reshape_to` and `transpose_dims` restore the size, indexing scatters and
adds, `masked_fill` gives the masked positions nothing, and the reductions spread as their definitions say
=#

# %% test
function test_unit_shape_reduction_backward()
	println("🧪 Unit Test: Shape and Reduction Backward Passes...")
	cube = reshape(Float32.(1:24), 2, 3, 4)
	order = (2, 3, 1)
	G = reshape(Float32.(1:24), 3, 4, 2)
	Δcube, _ = last(rrule(permute, cube, order))(G)
	@assert size(Δcube) == (2, 3, 4) && Δcube == permutedims(G, invperm(collect(order))) "permute: the inverse permutation, with three dimensions"
	x = Float32[1 2 3; 4 5 6]
	Δx, _, _ = last(rrule(transpose_dims, x))(Float32[1 2; 3 4; 5 6])
	@assert Δx == Float32[1 3 5; 2 4 6] "transpose_dims: swapped back"
	Δx = first(last(rrule(reshape_to, x, 3, 2))(Float32[1 4; 2 5; 3 6]))
	@assert Δx == Float32[1 3 5; 2 4 6] "reshape_to: the size of the input, the same order of elements"
	Δv = first(last(rrule(getindex, Float32[1, 2, 3, 4], 2:3))(Float32[10, 20]))
	@assert Δv == Float32[0, 10, 20, 0] "indexing: the chosen positions, 0 elsewhere"
	Δv = first(last(rrule(getindex, Float32[1, 2, 3, 4], [1, 1, 4]))(Float32[1, 2, 3]))
	@assert Δv == Float32[3, 0, 0, 3] "an index chosen twice adds both gradients"
	Δx = first(last(rrule(getindex, x, 2, 3))(5.0f0))
	@assert Δx == Float32[0 0 0; 0 0 5] "one element"
	mask = Bool[1 0 0; 0 0 1]
	Δx = first(last(rrule(masked_fill, x, mask, -1.0f9))(ones(Float32, 2, 3)))
	@assert Δx == Float32[0 1 1; 1 1 0] "masked_fill: no gradient where masked"
	@assert first(last(rrule(copy, x))(x)) == x "copy: unchanged"
	@assert first(last(rrule(sum_along, x))(2.0f0)) == fill(2.0f0, 2, 3) "sum: every element"
	@assert first(last(rrule(sum_along, x; dims = 2))(Float32[1; 2;;])) == Float32[1 1 1; 2 2 2] "sum along a dimension"
	@assert first(last(rrule(mean_along, x))(6.0f0)) ≈ ones(Float32, 2, 3) "mean: divided by 6"
	@assert first(last(rrule(mean_along, x; dims = 1))(Float32[2 4 6])) ≈ Float32[1 2 3; 1 2 3] "mean along a dimension"
	@assert first(last(rrule(max_along, x))(1.0f0)) == Float32[0 0 0; 0 0 1] "max: only the largest"
	@assert first(last(rrule(max_along, Float32[1 5; 4 2]; dims = 1))(Float32[10 20])) == Float32[0 20; 10 0] "max along a dimension"
	@assert first(last(rrule(max_along, Float32[3, 3, 1]))(1.0f0)) == Float32[0.5, 0.5, 0] "ties share the gradient"
	println("✅ Shape and reduction backward passes work correctly!")
end

test_unit_shape_reduction_backward()

# %% [markdown]
#=
### 🧪 Unit Test: Broadcasting in Gradients

**What we're testing**: the size of every gradient when the forward pass broadcast
**Why it matters**: the bias of every layer broadcasts over the batch; without the sum its gradient would have the
batch's size
**Expected**: each gradient has its input's size, a bias gets the sum over the batch
=#

# %% test
function test_unit_broadcast_gradients()
	println("🧪 Unit Test: Broadcasting in Gradients...")
	x, bias = randn(Xoshiro(4), Float32, 3, 4), ones(Float32, 3)
	Δx, Δbias = last(rrule(add, x, bias))(ones(Float32, 3, 4))
	@assert size(Δx) == (3, 4) && Δbias == fill(4.0f0, 3) "A bias: summed over the 4 samples"
	println("  ✓ A bias broadcast over the batch")
	Δx, Δscalar = last(rrule(add, x, 5.0f0))(ones(Float32, 3, 4))
	@assert size(Δx) == (3, 4) && Δscalar == 12 "A number"
	println("  ✓ A number")
	x, y = randn(Xoshiro(5), Float32, 10, 5, 32), randn(Xoshiro(6), Float32, 10, 1)
	Δx, Δy = last(rrule(multiply, x, y))(ones(Float32, 10, 5, 32))
	@assert size(Δx) == size(x) && size(Δy) == size(y) && Δy ≈ sum(x; dims = (2, 3))[:, :, 1] "Several dimensions"
	println("  ✓ Several dimensions")
	a, b = randn(Xoshiro(7), Float32, 16, 8), randn(Xoshiro(8), Float32, 16)
	for f in (add, subtract, multiply, divide)
		@assert size(last(last(rrule(f, a, b))(ones(Float32, 16, 8)))) == (16,) "$(nameof(f)): a gradient of size (16,)"
	end
	println("  ✓ add, subtract, multiply and divide")
	Δout = randn(Xoshiro(9), Float32, 128, 32)
	_, Δbias = last(rrule(add, zeros(Float32, 128, 32), zeros(Float32, 128)))(Δout)
	@assert Δbias ≈ vec(sum(Δout; dims = 2)) "A Linear layer's bias: the sum of the output's gradient over the batch"
	println("  ✓ A Linear layer's bias")
	println("✅ Broadcasting gradient tests pass!")
end

test_unit_broadcast_gradients()

# %% [markdown]
#=
### The Rules of Activations

Each activation of Module 02 acts on each element, except softmax, so each pullback multiplies $\bar{y}$ by the
derivative, element by element. Several derivatives are cheapest written with the *output*, which the rule already
has:

```
relu     → a gate: the gradient passes where x > 0, and nowhere else
sigmoid  → s(1 - s), from the output s alone
tanh     → 1 - t², from the output t alone
gelu     → the gate and how fast it opens: both carry gradient
softmax  → the outputs are coupled: raising one lowers the others
```

**Sigmoid**: $s = \sigma(x)$, $\;\partial s / \partial x = s(1 - s)$. Kept, the input would need $\sigma(x)$ again, an
exponential per element; the output needs two multiplications. The derivative is at most $0.25$, at $s = 0.5$: through
ten sigmoids a gradient shrinks by at least $0.25^{10}$, about a millionth. That is the vanishing gradient, and why
ReLU replaced sigmoid between layers.

**Tanh**: $t = \tanh(x)$, $\;\partial t / \partial x = 1 - t^2$, at most $1$: it vanishes more slowly than sigmoid,
which is why tanh outlived it in recurrent networks.

**GELU**: Module 02's `gelu(x) = x σ(1.702x)`. With $s = \sigma(1.702x)$:

$$\frac{\partial}{\partial x}\big(x \, s\big) = \underbrace{s}_{\text{what passes}} + \underbrace{1.702 \, x \, s(1 - s)}_{\text{how the gate moves}}$$

At $x = \pm\infty$ the second term is $\infty \cdot 0$; its limit is 0, so take $s$ alone there.

**Softmax**: $y = \text{softmax}(x)$, with Jacobian $\partial y_i / \partial x_j = y_i(\delta_{ij} - y_j)$. Contracted
with $\bar{y}$, without building the $n \times n$ Jacobian:

$$\bar{x} = y \odot \Big(\bar{y} - \sum_k \bar{y}_k \, y_k\Big)$$

The sum is taken along the softmax's `dims`, kept with size 1. It removes the part of $\bar{y}$ that would move all the
inputs together, which softmax ignores, as adding a constant to every input changes nothing. The Jacobian would cost
$O(n^2)$ a sample; this costs $O(n)$: for a vocabulary of 50,000 tokens, the difference between possible and not.
=#

# %% export
"""
    rrule(::typeof(relu), x)

The rule of `relu`: the gradient where `x > 0`, 0 elsewhere.

TODO: Return a tuple with the gradient of `x`.

HINT: `elementwise((d, v) -> v > 0 ? d : 0, Δ, x)`.
"""
function rrule(::typeof(relu), x)
	y = relu(x)
	function relu_pullback(Δ)
		# BEGIN SOLUTION
		return (elementwise((d, v) -> v > 0 ? d : 0, Δ, x),)
		# END SOLUTION
	end
	return y, relu_pullback
end

"""
    rrule(::typeof(sigmoid), x)

The rule of `sigmoid`: `Δ ⊙ s(1 - s)`, from the output `s`.

TODO: Return a tuple with the gradient of `x`, from the output `y`.

HINT: `multiply(Δ, map(s -> s * (1 - s), y))`.
"""
function rrule(::typeof(sigmoid), x)
	y = sigmoid(x)
	function sigmoid_pullback(Δ)
		# BEGIN SOLUTION
		return (multiply(Δ, map(s -> s * (1 - s), y)),)
		# END SOLUTION
	end
	return y, sigmoid_pullback
end

"""
    rrule(::typeof(tanh_activation), x)

The rule of `tanh_activation`: `Δ ⊙ (1 - t²)`, from the output `t`.

TODO: Return a tuple with the gradient of `x`, from the output `y`.
"""
function rrule(::typeof(tanh_activation), x)
	y = tanh_activation(x)
	function tanh_pullback(Δ)
		# BEGIN SOLUTION
		return (multiply(Δ, map(t -> 1 - t^2, y)),)
		# END SOLUTION
	end
	return y, tanh_pullback
end

"""
    rrule(::typeof(gelu), x)

The rule of `gelu`, `x σ(1.702x)`: `Δ ⊙ (s + 1.702 x s(1 - s))` with `s = σ(1.702x)`, and `s` alone where `x` is
infinite.

TODO: Return a tuple with the gradient of `x`.

APPROACH:
1. The derivative of one element `v`: `s = sigmoid(1.702f0 * v)`, then `isinf(v) ? s : s + 1.702f0 * v * s * (1 - s)`
2. `multiply(Δ, map(derivative, x))`
"""
function rrule(::typeof(gelu), x)
	y = gelu(x)
	function gelu_pullback(Δ)
		# BEGIN SOLUTION
		function derivative(v)
			s = sigmoid(1.702f0 * v)
			return isinf(v) ? s : s + 1.702f0 * v * s * (1 - s)
		end
		return (multiply(Δ, map(derivative, x)),)
		# END SOLUTION
	end
	return y, gelu_pullback
end

"""
    rrule(::typeof(softmax), x; dims = 1)

The rule of `softmax`: `y ⊙ (Δ - Σ(Δ ⊙ y))`, the sum along `dims`, from the output `y`.

TODO: Return a tuple with the gradient of `x`.

APPROACH:
1. `sum_along(multiply(Δ, y); dims)`: the sum, kept with size 1 along `dims`
2. `multiply(y, subtract(Δ, that sum))`
"""
function rrule(::typeof(softmax), x; dims = 1)
	y = softmax(x; dims)
	function softmax_pullback(Δ)
		# BEGIN SOLUTION
		return (multiply(y, subtract(Δ, sum_along(multiply(Δ, y); dims))),)
		# END SOLUTION
	end
	return y, softmax_pullback
end

# %% [markdown]
#=
### 🧪 Unit Test: Activation Backward Passes

Five derivatives, and no way to see by eye whether one is right. So the test does not write the five formulas again:
it moves each input a little, measures how the output moves, and checks the pullback against that measurement, a
**finite difference**:

$$\frac{\partial f}{\partial x_i} \approx \frac{f(x + \varepsilon e_i) - f(x - \varepsilon e_i)}{2\varepsilon}$$

A sign flipped or a term dropped shows as a mismatch, whatever the activation.

**What we're testing**: every activation's pullback, against central differences through its own forward pass
**Why it matters**: a wrong activation gradient does not stop anything; the network trains, slowly and to a worse
place, and the loss does not say why
**Expected**: the pullback and the finite difference agree within $10^{-2}$
=#

# %% test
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

"""Whether the pullback of `f` at `x`, given `upstream`, matches finite differences of `sum(upstream .* f(x))`."""
function check_rule(f, x, upstream; kwargs...)
	analytic = first(last(rrule(f, x; kwargs...))(upstream))
	numeric = numerical_gradient(v -> sum(upstream .* f(v; kwargs...)), x)
	return isapprox(analytic, numeric; rtol = 1.0f-2, atol = 1.0f-2)
end

function test_unit_activation_backward()
	println("🧪 Unit Test: Activation Backward Passes...")
	x = Float32[-1.5, -0.25, 0.75, 2.0]       # both sides of 0, so that a sign error cannot hide
	for f in (relu, sigmoid, tanh_activation, gelu)
		@assert check_rule(f, x, ones(Float32, 4)) "$(nameof(f)): the pullback disagrees with finite differences"
		println("  ✓ $(nameof(f)) matches finite differences")
	end
	# softmax is unchanged by adding a constant, so a uniform upstream gives a gradient of 0, which a pullback
	# returning zeros would pass: the upstream is not uniform
	@assert check_rule(softmax, x, Float32[1, 0, 0, 0]) "softmax disagrees with finite differences"
	X = randn(Xoshiro(10), Float32, 3, 4)
	@assert check_rule(softmax, X, randn(Xoshiro(11), Float32, 3, 4); dims = 1) "softmax of a batch"
	println("  ✓ softmax matches finite differences")
	@assert first(last(rrule(gelu, Float32[-Inf, Inf]))(Float32[1, 1])) == Float32[0, 1] "gelu at ±Inf: 0 and 1"
	println("✅ Activation backward passes work correctly!")
end

test_unit_activation_backward()

# %% [markdown]
#=
### The Rules of Losses

A loss is where every walk back begins: an error in its gradient scales every gradient behind it.

**Mean squared error**: $\mathcal{L} = \frac{1}{N}\sum (p - t)^2$, so $\;\partial \mathcal{L} / \partial p = \frac{2}{N}(p - t)$:

```
prediction too high → p - t > 0 → positive gradient → step down
prediction too low  → p - t < 0 → negative gradient → step up
```

The gradient grows with the error, so one prediction far off gives a large gradient: the mean squared error is
sensitive to outliers. The loss is symmetric in its inputs, so the targets' gradient is the opposite, which matters
when the targets come from another network.

**Binary cross-entropy**: $\mathcal{L} = -\frac{1}{N}\sum \big[t \log p + (1 - t)\log(1 - p)\big]$, so

$$\frac{\partial \mathcal{L}}{\partial p} = \frac{1}{N} \, \frac{p - t}{p(1 - p)}$$

and when $p$ came from a sigmoid, the pieces cancel:
$\;\frac{\partial \mathcal{L}}{\partial \text{logit}} = \frac{p - t}{p(1 - p)} \cdot p(1 - p) = p - t$, the same clean
form as the squared error, by another road. Without the cancellation, the division by $p(1 - p)$ grows without bound
as the model becomes sure: a confident wrong prediction gives a gradient that overflows. Frameworks fuse sigmoid and
binary cross-entropy into one operation so that the cancellation comes before any division.

**The clamp has a price**: Module 04 clamps $p$ into $[10^{-7}, 1 - 10^{-7}]$ before the logarithms, so a prediction
outside sits on a flat piece of the loss and gets a gradient of exactly 0, however wrong. Inside, including the two
ends, the derivative is the formula above, with the clamped $p$. The targets' gradient, for soft targets, is
$\frac{1}{N}\big(\log(1 - p) - \log p\big)$.

**Cross-entropy** with integer classes: $\mathcal{L} = -\frac{1}{B}\sum_b \log \text{softmax}(z_b)_{t_b}$, and the
gradient with respect to the logits is one of the most elegant results of machine learning:

$$\frac{\partial \mathcal{L}}{\partial z} = \frac{1}{B}\big(\text{softmax}(z) - \text{onehot}(t)\big)$$

```
Logits:  [2.0, 1.0, 0.1]      Target: class 1
Softmax: [0.659, 0.242, 0.099]
One-hot: [1, 0, 0]
Gradient: [-0.341, 0.242, 0.099]
```

How far each class's probability is from the target. The one-hot encoding of the targets is a matrix
`(classes, batch)`, a column for each sample, as the logits are. Module 02's `softmax` already subtracts the maximum, so
the probabilities are safe from overflow. (TinyTorch writes a helper for a stable softmax here; in Spinther, Module 02's
is that helper.) Integer classes have no gradient: `nothing`.

**Log-softmax**: $y = \text{log\_softmax}(x)$ along `dims`, and $\text{softmax}(x) = e^{y}$:

$$\bar{x} = \bar{y} - e^{y} \odot \sum \bar{y}$$
=#

# %% export
"""
    rrule(::typeof(mse_loss), predictions, targets)

The rule of `mse_loss`: `2Δ(p - t)/N` for the predictions, its opposite for the targets.

TODO: Return the gradient of the predictions and the gradient of the targets.

APPROACH:
1. `g = multiply(subtract(predictions, targets), 2 * Δ / length(predictions))`
2. Return `g` and `multiply(g, -1)`

EXAMPLE:
```julia
julia> y, pullback = rrule(mse_loss, Float32[2, 3], Float32[1, 2]);

julia> pullback(1.0f0)
(Float32[1.0, 1.0], Float32[-1.0, -1.0])
```
"""
function rrule(::typeof(mse_loss), predictions, targets)
	loss = mse_loss(predictions, targets)
	function mse_pullback(Δ)
		# BEGIN SOLUTION
		g = multiply(subtract(predictions, targets), 2 * Δ / length(predictions))
		return g, multiply(g, -1)
		# END SOLUTION
	end
	return loss, mse_pullback
end

"""
    rrule(::typeof(binary_cross_entropy_loss), predictions, targets)

The rule of `binary_cross_entropy_loss`: `Δ(p - t) / (p(1 - p)N)` with `p` clamped as Module 04 clamps it, and 0 for
a prediction outside the clamp; `Δ(log(1 - p) - log p)/N` for the targets.

TODO: Return the gradient of the predictions and the gradient of the targets.

APPROACH:
1. `scale = Δ / length(predictions)` and `clamped(p) = clamp(p, BCE_EPSILON, 1 - BCE_EPSILON)`
2. The predictions: for each pair `(p, t)`, `scale * (q - t) / (q * (1 - q))` with `q = clamped(p)` if
   `BCE_EPSILON <= p <= 1 - BCE_EPSILON`, else 0: `map((p, t) -> ..., predictions, targets)`
3. The targets: `scale * (log(1 - q) - log(q))` for each `p`

HINT: `map` of two arrays of one size goes through them in pairs.
"""
function rrule(::typeof(binary_cross_entropy_loss), predictions, targets)
	loss = binary_cross_entropy_loss(predictions, targets)
	function bce_pullback(Δ)
		# BEGIN SOLUTION
		scale = Δ / length(predictions)
		clamped(p) = clamp(p, BCE_EPSILON, 1 - BCE_EPSILON)
		inside(p) = BCE_EPSILON <= p <= 1 - BCE_EPSILON
		Δp = map((p, t) -> inside(p) ? scale * (clamped(p) - t) / (clamped(p) * (1 - clamped(p))) : zero(scale),
			predictions, targets)
		Δt = map(p -> scale * (log(1 - clamped(p)) - log(clamped(p))), predictions)
		return Δp, Δt
		# END SOLUTION
	end
	return loss, bce_pullback
end

# %% [markdown]
#=
### 🧪 Unit Test: Loss Backward Passes

**What we're testing**: the pullbacks of the squared error and of binary cross-entropy, against their closed forms
**Why it matters**: a loss gradient off by a constant still trains, at the wrong learning rate; a missing $1/N$ makes
that constant the batch size
**Expected**: the squared error gives $2(p - t)/N$, binary cross-entropy $(p - t)/(p(1 - p)N)$, and 0 outside the clamp
=#

# %% test
function test_unit_loss_backward()
	println("🧪 Unit Test: Loss Backward Passes...")
	p, t = Float32[0.5, 0.8, 0.2, 0.9], Float32[1, 1, 0, 0]
	n = length(p)
	Δp, Δt = last(rrule(mse_loss, p, t))(1.0f0)
	@assert Δp ≈ 2 .* (p .- t) ./ n && Δt ≈ -Δp "mse: 2(p - t)/N, and its opposite"
	@assert !(Δp ≈ (p .- t) ./ n) "mse: the factor 2 is missing"
	@assert !(Δp ≈ 2 .* (p .- t)) "mse: the division by N is missing"
	println("  ✓ mse: 2(p - t)/N")
	Δp, Δt = last(rrule(binary_cross_entropy_loss, p, t))(1.0f0)
	@assert Δp ≈ (p .- t) ./ (p .* (1 .- p) .* n) "bce: (p - t)/(p(1 - p)N)"
	@assert Δt ≈ (log.(1 .- p) .- log.(p)) ./ n "bce: the targets' gradient"
	@assert isapprox(Δp, numerical_gradient(v -> binary_cross_entropy_loss(v, t), p); rtol = 1.0f-2) "bce: finite differences"
	Δp, _ = last(rrule(binary_cross_entropy_loss, Float32[0, 0.5], Float32[1, 1]))(1.0f0)
	@assert Δp[1] == 0 && Δp[2] ≈ -1 "bce: 0 for a prediction outside the clamp, however wrong"
	println("  ✓ bce: (p - t)/(p(1 - p)N), 0 outside the clamp")
	println("✅ Loss backward passes work correctly!")
end

test_unit_loss_backward()

# %% export
"""
    one_hot(targets, n_classes)

The classes `targets`, from 1 to `n_classes`, as a `Float32` matrix `(n_classes, length(targets))`: a column for each
sample, 1 in the row of its class, 0 elsewhere. One class, a number, gives one column.

TODO: Build the matrix.

APPROACH:
1. `encoded = zeros(Float32, n_classes, length(targets))`
2. For each `(b, t)` in `enumerate(targets)`: `encoded[t, b] = 1`
3. Return `encoded`

EXAMPLE:
```julia
julia> one_hot([1, 3, 2], 3)
3×3 Matrix{Float32}:
 1.0  0.0  0.0
 0.0  0.0  1.0
 0.0  1.0  0.0
```
"""
function one_hot(targets, n_classes::Integer)
	# BEGIN SOLUTION
	encoded = zeros(Float32, n_classes, length(targets))
	for (b, t) in enumerate(targets)
		encoded[t, b] = 1
	end
	return encoded
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: One-Hot Encoding

**What we're testing**: classes turned into columns of zeros and a one
**Why it matters**: a one in the wrong row gives the cross-entropy gradient of another class
**Expected**: a column for each sample, a single 1 in the row of its class
=#

# %% test
function test_unit_one_hot()
	println("🧪 Unit Test: One-Hot Encoding...")
	@assert one_hot([1, 3, 2], 3) == Float32[1 0 0; 0 0 1; 0 1 0] "A column for each sample"
	single = one_hot(2, 4)
	@assert size(single) == (4, 1) && single[2, 1] == 1 && sum(single) == 1 "One class: one column"
	@assert all(==(1), sum(one_hot(1:5, 5); dims = 1)) "Each column sums to 1"
	println("✅ One-hot encoding works correctly!")
end

test_unit_one_hot()

# %% export
"""
    rrule(::typeof(cross_entropy_loss), logits, targets)

The rule of `cross_entropy_loss`: `Δ (softmax(logits) - onehot(targets)) / B` for the logits, `nothing` for the
targets.

TODO: Return the gradient of the logits and `nothing`.

APPROACH:
1. `probabilities = softmax(logits; dims = 1)`
2. `targets_hot = reshape(one_hot(targets, size(logits, 1)), size(logits))`: the reshape lets logits of one sample, a
   vector, take one column
3. `multiply(subtract(probabilities, targets_hot), Δ / size(logits, 2))`

EXAMPLE:
```julia
julia> y, pullback = rrule(cross_entropy_loss, Float32[2.0; 1.0; 0.1;;], [1]);

julia> first(pullback(1.0f0))
3×1 Matrix{Float32}:
 -0.34099707
  0.24243298
  0.09856409
```

HINT: `size(v, 2)` of a vector is 1.
"""
function rrule(::typeof(cross_entropy_loss), logits, targets)
	loss = cross_entropy_loss(logits, targets)
	function cross_entropy_pullback(Δ)
		# BEGIN SOLUTION
		probabilities = softmax(logits; dims = 1)
		targets_hot = reshape(one_hot(targets, size(logits, 1)), size(logits))
		return multiply(subtract(probabilities, targets_hot), Δ / size(logits, 2)), nothing
		# END SOLUTION
	end
	return loss, cross_entropy_pullback
end

"""
    rrule(::typeof(log_softmax), x; dims = 1)

The rule of `log_softmax`: `Δ - exp(y) ⊙ Σ Δ`, the sum along `dims`, from the output `y`.

TODO: Return a tuple with the gradient of `x`.

HINT: `map(exp, y)` is the softmax; `sum_along(Δ; dims)` the sum, kept with size 1.
"""
function rrule(::typeof(log_softmax), x; dims = 1)
	y = log_softmax(x; dims)
	function log_softmax_pullback(Δ)
		# BEGIN SOLUTION
		return (subtract(Δ, multiply(map(exp, y), sum_along(Δ; dims))),)
		# END SOLUTION
	end
	return y, log_softmax_pullback
end

# %% [markdown]
#=
### 🧪 Unit Test: Cross-Entropy and Log-Softmax Backward Passes

**What we're testing**: the cross-entropy gradient against its closed form and finite differences, and log-softmax
against finite differences
**Why it matters**: cross-entropy is the loss of every classifier in this course
**Expected**: $(\text{softmax}(z) - \text{onehot}(t))/B$; the same for one sample as a vector
=#

# %% test
function test_unit_cross_entropy_backward()
	println("🧪 Unit Test: Cross-Entropy and Log-Softmax Backward Passes...")
	logits = Float32[2.0; 1.0; 0.1;;]
	Δz, Δt = last(rrule(cross_entropy_loss, logits, [1]))(1.0f0)
	@assert isapprox(Δz, Float32[-0.341; 0.242; 0.099;;]; atol = 1.0f-3) "softmax minus one-hot"
	@assert Δt === nothing "Integer classes have no gradient"
	Z, t = randn(Xoshiro(12), Float32, 4, 6), [1, 4, 2, 2, 3, 1]
	Δz = first(last(rrule(cross_entropy_loss, Z, t))(1.0f0))
	@assert Δz ≈ (softmax(Z; dims = 1) .- one_hot(t, 4)) ./ 6 "A batch: divided by B"
	@assert isapprox(Δz, numerical_gradient(z -> cross_entropy_loss(z, t), Z); rtol = 1.0f-2, atol = 1.0f-3) "finite differences"
	Δv = first(last(rrule(cross_entropy_loss, Float32[2.0, 1.0, 0.1], 1))(1.0f0))
	@assert size(Δv) == (3,) && isapprox(Δv, Float32[-0.341, 0.242, 0.099]; atol = 1.0f-3) "One sample as a vector"
	@assert check_rule(log_softmax, Z, randn(Xoshiro(13), Float32, 4, 6); dims = 1) "log_softmax: finite differences"
	println("✅ Cross-entropy and log-softmax backward passes work correctly!")
end

test_unit_cross_entropy_backward()

# %% [markdown]
#=
## 🔧 Integration: Recording the Computation

Every rule is written. What is missing is the record: which function made which value from which inputs, so that the
walk back knows whose pullback to call, in what order.

### A Variable: A Value With Its History

TinyTorch gives its `Tensor` a flag, `requires_grad`, and a field, `_grad_fn`, and checks the flag in every
operation. Julia decides by **type**: a `Variable` holds a value, an array or a number, and the history of how it was
made; a plain array has none.

| Field | What it holds |
|:---|:---|
| `value` | the array or the number |
| `grad` | the gradient of the loss with respect to it, once `backward!` has run; `nothing` until then |
| `op` | the function that made it, or `nothing` for a leaf, a value made by you |
| `parents` | the arguments the function was called with |
| `pullback` | the rule's pullback, which sends a gradient to the parents |

A function records itself when one of its arguments is a `Variable`: dispatch picks the method for a `Variable`, which
calls `record`; `record` calls the rule on the plain values and wraps the result, with its pullback, in a new
`Variable`.

```
add(a::Variable, b)  →  record(add, a, b)  →  rrule(add, a.value, b)  →  Variable(y, add, (a, b), pullback)
```

The functions of Modules 01 to 04 are not changed: a method is added to each, for a `Variable`. Plain arrays still go
to the methods they always went to, record nothing, and cost nothing more.
=#

# %% export
"""
    Variable(value)

A value, an array or a number, whose gradient the engine computes: a leaf, made by you. Each function given a
`Variable` returns one too, which remembers the function, the arguments and the pullback that made it; `grad` holds
the gradient once `backward!` has run.
"""
mutable struct Variable{T}
	value::T
	grad::Any
	op::Any
	parents::Tuple
	pullback::Any
	released::Bool
end

Variable(value) = Variable(value, nothing, nothing, (), nothing, false)

"""
    value(x)

The array or the number a `Variable` holds; `x` itself for anything else.
"""
value(x::Variable) = x.value
value(x) = x

Base.size(x::Variable, d...) = size(x.value, d...)
Base.ndims(x::Variable) = ndims(x.value)
Base.length(x::Variable) = length(x.value)
Base.eltype(x::Variable) = eltype(x.value)
Base.lastindex(x::Variable, d...) = lastindex(x.value, d...)
Base.axes(x::Variable, d...) = axes(x.value, d...)

function Base.show(io::IO, x::Variable)
	print(io, "Variable(", x.value isa AbstractArray ? summary(x.value) : x.value)
	x.op === nothing || print(io, ", from ", nameof(x.op))
	x.grad === nothing || print(io, ", with its gradient")
	print(io, ")")
end

"""
    record(f, args...; kwargs...)

Run `f` through its rule on the plain values of `args`, and return the result as a `Variable` that remembers `f`, the
arguments and the pullback.
"""
function record(f, args...; kwargs...)
	y, pullback = rrule(f, map(value, args)...; kwargs...)
	return Variable(y, nothing, f, args, pullback, false)
end

# The method of each function for a Variable: it records itself
for f in (:add, :subtract, :multiply, :divide, :matmul, :mse_loss, :binary_cross_entropy_loss)
	@eval begin
		$f(a::Variable, b::Variable) = record($f, a, b)
		$f(a::Variable, b) = record($f, a, b)
		$f(a, b::Variable) = record($f, a, b)
	end
end
for f in (:relu, :sigmoid, :tanh_activation, :gelu)
	@eval $f(x::Variable) = record($f, x)
end
softmax(x::Variable; dims = 1) = record(softmax, x; dims)
log_softmax(x::Variable; dims = 1) = record(log_softmax, x; dims)
sum_along(a::Variable; dims = nothing) = record(sum_along, a; dims)
mean_along(a::Variable; dims = nothing) = record(mean_along, a; dims)
max_along(a::Variable; dims = nothing) = record(max_along, a; dims)
cross_entropy_loss(logits::Variable, targets) = record(cross_entropy_loss, logits, targets)
permute(a::Variable, order) = record(permute, a, order)
transpose_dims(a::Variable, d1::Integer = 1, d2::Integer = 2) = record(transpose_dims, a, d1, d2)
reshape_to(a::Variable, dims...) = record(reshape_to, a, dims...)
masked_fill(a::Variable, mask, value) = record(masked_fill, a, mask, value)
Base.copy(x::Variable) = record(copy, x)
Base.getindex(x::Variable, I...) = record(getindex, x, I...)

# %% [markdown]
#=
`@eval` writes the three methods of each function of two arguments, with `$f` replaced by its name: for `add`,
`add(a::Variable, b::Variable)`, `add(a::Variable, b)` and `add(a, b::Variable)`, all `record(add, a, b)`. Three,
because a `Variable` can come first, second or both, and Julia must not find two methods equally good for a call.

### Where Is `no_grad`?

PyTorch and TinyTorch switch recording off with `no_grad()`, a global flag that every operation checks: for evaluation,
where the record would only cost memory, and for updating weights. Here nothing is global. A computation with plain
arrays records nothing, because no `Variable` takes part: `model(x, ps, st)` with plain parameters is evaluation, and
`value(x)` gives the plain value of a `Variable` to compute with without recording. Whether to record is decided by
dispatch, on the types of the arguments, before anything runs.
=#

# %% [markdown]
#=
### Walking the Graph in the Right Order

Every rule is in place, and every result knows its parents. What remains is the walk: from the output, give each
`Variable` its gradient. The obvious way is recursion: compute a node's gradient, then go down into its parents at
once. It works until a value is used twice.

In `y * y`, `y` feeds `multiply` twice, so its gradient is the *sum* of what both arguments send back. Recursion reaches
`y` along the first and goes down the whole graph below it before the second has given anything: everything below
gets a partial gradient. When the second arrives, it goes down the same graph again: the work doubles at every value
used twice, exponential in a graph with several.

The fix is a **topological order**: an order in which every user of a value comes before the value itself.

| Step | Order | What happens |
|:---|:---|:---|
| **0. Depth first** | `[x, y, loss]` | each node after its parents: the post-order |
| **1. Reversed** | `[loss, y, x]` | the seed: $\partial \mathcal{L}/\partial \mathcal{L} = 1$ |
| **2. Users first** | `y` | $\bar{y}$ = the sum from both arguments, complete before `y` sends anything on |
| **3. Leaves** | `x` | reached once, after everything that used it |

In this order each node is visited once, when its gradient is complete: $O(|V| + |E|)$ instead of exponential. It is
why PyTorch, JAX and every other framework sort before they walk.

The order buys one more thing. Each pullback is called exactly once, so the record could be freed as the walk passes;
PyTorch frees it node by node. `backward!` frees it in one sweep at the end, which reads more simply and gives the
same gradients; `retain_graph = true` keeps it for a second walk. Either way is safe only because of the sort.

### `backward!`, `gradient` and `value_and_gradient`

`backward!(y)` walks the graph of `y` and **adds** each gradient to the `grad` of each `Variable`: a value used by
several functions gets the sum, and so does a leaf across several calls, until `zero_grad!` empties it. The `!` is
Julia's mark of a function that changes its arguments.

`gradient(f, ps)` is the form a training loop uses, the form of Zygote.jl and of Lux's networks: it wraps each array
of floating-point numbers in `ps`, through nested named tuples, in a new `Variable`, calls `f`, walks back from the
number it returns, and gives the gradients in the same structure as `ps`. Each call makes new leaves, so nothing
carries over from one call to the next, and once it returns nothing refers to the graph. `value_and_gradient` also
returns the loss.

```julia
ps, st = setup(rng, model)
loss_of(ps) = cross_entropy_loss(first(model(x, ps, st)), labels)
loss, grads = value_and_gradient(loss_of, ps)   # grads.layer_1.weight has the size of ps.layer_1.weight
```

The engine is given, as TinyTorch gives its own: what is yours is every rule it calls. Read it: it is short.
=#

# %% export
"""
    topological_order(y)

The `Variable`s of the graph of `y`, each after every `Variable` that used it: `y` first, leaves last. Throws if the
graph was released by an earlier `backward!`.
"""
function topological_order(y::Variable)
	order = Variable[]
	seen = IdDict{Variable, Bool}()
	stack = Tuple{Variable, Bool}[(y, false)]   # a stack, not recursion: thousands of operations deep is fine
	while !isempty(stack)
		node, expanded = pop!(stack)
		if expanded
			push!(order, node)                   # after all its parents: the post-order
			continue
		end
		haskey(seen, node) && continue
		node.released && throw(ArgumentError(
			"backward! through a graph that was released\n" *
			"  ❌ An earlier backward! freed the record of how this value was made\n" *
			"  💡 The record is freed so that its memory can go\n" *
			"  🔧 Run the forward pass again, or call the first backward! with retain_graph = true"))
		seen[node] = true
		push!(stack, (node, true))
		for parent in node.parents
			parent isa Variable && push!(stack, (parent, false))
		end
	end
	return reverse!(order)
end

"""
    backward!(y, seed = nothing; retain_graph = false)

Walk the graph of `y` back from `y`, and add to the `grad` of each `Variable` the gradient with respect to it of
`y`, seeded with `seed`: 1 for a number or an array of one element, which may omit it. Unless `retain_graph`, the
graph is released afterwards. Returns `y`.
"""
function backward!(y::Variable, seed = nothing; retain_graph::Bool = false)
	if seed === nothing
		length(y.value) == 1 || throw(ArgumentError(
			"backward! of a value of size $(size(y.value)) needs a seed\n" *
			"  💡 The walk back starts from one number, the loss, whose gradient with respect to itself is 1\n" *
			"  🔧 Reduce to a loss first, or pass the gradient of the loss with respect to this value as the seed"))
		seed = y.value isa Number ? one(y.value) : ones(Float32, size(y.value))
	end
	size(seed) == size(y.value) || throw(DimensionMismatch(
		"The seed, of size $(size(seed)), must have the size of the value, $(size(y.value))"))
	order = topological_order(y)
	pending = IdDict{Variable, Any}(y => seed)   # the gradient gathered so far for each Variable
	for node in order
		Δ = get(pending, node, nothing)
		Δ === nothing && continue
		node.grad = node.grad === nothing ? Δ : node.grad .+ Δ
		node.pullback === nothing && continue    # a leaf
		for (parent, Δparent) in zip(node.parents, node.pullback(Δ))
			(parent isa Variable && Δparent !== nothing) || continue
			size(Δparent) == size(parent.value) || throw(DimensionMismatch(
				"The rule of $(nameof(node.op)) gave a gradient of size $(size(Δparent)) for an argument of size " *
				"$(size(parent.value))"))
			pending[parent] = haskey(pending, parent) ? pending[parent] .+ Δparent : Δparent
		end
	end
	if !retain_graph
		for node in order
			if node.pullback !== nothing
				node.pullback, node.parents, node.released = nothing, (), true
			end
		end
	end
	return y
end

"""
    zero_grad!(x)

Empty the gradient of the `Variable` `x`, so that the next `backward!` does not add to it. Returns `x`.
"""
function zero_grad!(x::Variable)
	x.grad = nothing
	return x
end

"""
    track(x)

`x` with each array of floating-point numbers, and each such number, wrapped in a new `Variable`, through tuples and
named tuples: the leaves of a computation.
"""
track(x::AbstractArray{<:AbstractFloat}) = Variable(x)
track(x::AbstractFloat) = Variable(x)
track(x::Union{Tuple, NamedTuple}) = map(track, x)
track(x) = x

"""The gradients of the leaves `tracked` made, in its structure: zeros for a leaf the loss did not use."""
gradients_of(x::Variable) = x.grad === nothing ? zero(x.value) : x.grad
gradients_of(x::Union{Tuple, NamedTuple}) = map(gradients_of, x)
gradients_of(x) = nothing

"""
    value_and_gradient(f, args...)

`f(args...)`, a number, and its gradient with respect to each array of floating-point numbers in `args`, in the
structure of `args`: a tuple with one entry for each argument, `nothing` for one with no such array.
"""
function value_and_gradient(f, args...)
	tracked = map(track, args)
	y = f(tracked...)
	y isa Variable || throw(ArgumentError(
		"The function did not use any array of floating-point numbers of its arguments: there is no gradient\n" *
		"  💡 Only what goes through the functions with a rule is recorded\n" *
		"  🔧 Check that the function computes its result from its arguments, with Spinther's functions"))
	backward!(y)
	return y.value, map(gradients_of, tracked)
end

"""
    gradient(f, args...)

The gradient of the number `f(args...)` with respect to each array of floating-point numbers in `args`, in the
structure of `args`: a tuple with one entry for each argument. `gradient(loss, ps)[1]` has the structure of `ps`.
"""
gradient(f, args...) = last(value_and_gradient(f, args...))

# %% [markdown]
#=
### 🧪 Unit Test: The Engine

**What we're testing**: gradients through a chain, a matrix product and a reduction, recorded and walked back
**Why it matters**: this is automatic differentiation: every gradient of the course comes from here
**Expected**: $3x + 1$ gives 3; $AB$ gives $B^\top$ and $A^\top$; $\sum 2x$ gives 2 everywhere
=#

# %% test
function test_unit_engine()
	println("🧪 Unit Test: The Engine...")
	x = Variable(Float32[2])
	z = add(multiply(x, 3), 1)
	@assert z isa Variable && z.op === add "A function given a Variable records itself"
	backward!(z)
	@assert x.grad == Float32[3] "d(3x + 1)/dx = 3"
	a, b = Variable(Float32[1 2]), Variable(Float32[3; 4;;])
	backward!(matmul(a, b))
	@assert a.grad == Float32[3 4] && b.grad == Float32[1; 2;;] "matmul through the engine"
	x = Variable(Float32[1, 2])
	backward!(sum_along(multiply(x, 2)))
	@assert x.grad == Float32[2, 2] "a sum of 2x"
	@assert add(Float32[1], Float32[2]) isa Vector{Float32} "Plain arrays record nothing"
	println("✅ The engine works correctly!")
end

test_unit_engine()

# %% [markdown]
#=
### 🧪 Unit Test: Gradients Through a Value Used Twice

**What we're testing**: the topological order: a value used by several functions gathers from all of them before it
sends anything on; a released graph; the seed
**Why it matters**: residual connections, attention, and any `y * y` take this path; a walk that visits a node once
for each use gets the gradient wrong
**Expected**: the gradients worked out by hand, $2^8$ through eight levels of reuse, an error for a released graph and
for a seed of the wrong size
=#

# %% test
function test_unit_reused_gradients()
	println("🧪 Unit Test: Gradients Through a Value Used Twice...")
	x, W = Variable(Float32[2;;]), Variable(Float32[3;;])
	y = matmul(x, W)
	backward!(multiply(y, y))                           # (xW)²: 2(xW)x = 24 and 2(xW)W = 36
	@assert W.grad == Float32[24;;] && x.grad == Float32[36;;] "y = xW, loss = y²"
	println("  ✓ y = xW, loss = y²")
	x, W = Variable(Float32[2;;]), Variable(Float32[3;;])
	z = matmul(x, W)
	backward!(add(z, z))
	@assert W.grad == Float32[4;;] "z = xW, out = z + z: from both"
	println("  ✓ z + z gathers from both")
	x, W = Variable(Float32[1;;]), Variable(Float32[1;;])
	h = matmul(x, W)
	for _ in 1:8
		h = add(h, h)
	end
	backward!(h)
	@assert W.grad == Float32[2^8;;] "Eight levels of reuse: 2^8, in one walk"
	println("  ✓ Eight levels: 2^8")
	leaf = Variable(Float32[2])
	shared = multiply(leaf, 2)
	backward!(sum_along(multiply(shared, 3)); retain_graph = true)
	backward!(sum_along(multiply(shared, 4)))
	@assert leaf.grad == Float32[14] "Two walks through a retained graph both reach the leaf"
	released = try
		backward!(sum_along(multiply(shared, 5)))
		false
	catch error
		error isa ArgumentError && occursin("released", error.msg)
	end
	@assert released "A released graph is an error, not a gradient that stops silently"
	@assert leaf.grad == Float32[14] "A walk refused changes no gradient"
	println("  ✓ A retained graph, then a released one")
	wrong_seed = try
		backward!(Variable(Float32[1, 2]), ones(Float32, 3, 2))
		false
	catch error
		error isa DimensionMismatch
	end
	@assert wrong_seed "The seed must have the size of the value"
	println("✅ Gradients through a value used twice work correctly!")
end

test_unit_reused_gradients()

# %% [markdown]
#=
### 🧪 Unit Test: The Gradient of a Network

**What we're testing**: `gradient` of a cross-entropy loss with respect to the parameters of a network of Module 03,
against finite differences, element by element
**Why it matters**: this is the gradient Module 08 trains with: Module 03's layers, unchanged, give it because each
function they call has a rule
**Expected**: gradients in the structure of the parameters, equal to the finite differences
=#

# %% test
function test_unit_network_gradient()
	println("🧪 Unit Test: The Gradient of a Network...")
	model = Sequential(Linear(4 => 5, tanh_activation), Linear(5 => 3))
	ps, st = setup(Xoshiro(14), model)
	x, labels = randn(Xoshiro(15), Float32, 4, 6), [1, 3, 2, 2, 1, 3]
	loss_of(ps) = cross_entropy_loss(first(model(x, ps, st)), labels)
	loss, (grads,) = value_and_gradient(loss_of, ps)
	@assert loss ≈ loss_of(ps) "value_and_gradient: the loss, as the plain parameters give it"
	@assert size(grads.layer_1.weight) == (5, 4) && size(grads.layer_2.bias) == (3,) "The structure of the parameters"
	with_weight(w) = loss_of(merge(ps, (layer_1 = merge(ps.layer_1, (weight = w,)),)))
	@assert isapprox(grads.layer_1.weight, numerical_gradient(with_weight, ps.layer_1.weight); rtol = 2.0f-2, atol = 1.0f-3) "The first layer's weight"
	with_bias(b) = loss_of(merge(ps, (layer_2 = merge(ps.layer_2, (bias = b,)),)))
	@assert isapprox(grads.layer_2.bias, numerical_gradient(with_bias, ps.layer_2.bias); rtol = 2.0f-2, atol = 1.0f-3) "The last layer's bias"
	println("✅ The gradient of a network works correctly!")
end

test_unit_network_gradient()

# %% [markdown]
#=
### Changing a Value in Place Breaks Autograd

**The most common silent failure of autograd.**

A pullback captures the arrays it will need, the arrays themselves, not copies: change one between the forward and
the backward pass, and the walk back differentiates a computation that never happened.

**Wrong ❌**: `multiply` kept `x.value`, and its pullback reads the changed array:
```julia
x = Variable(Float32[1, 2, 3])
y = sum_along(multiply(x, x))
x.value[1] = 999      # ❌ changed in place
backward!(y)
x.grad                # ❌ [1998, 4, 6]: the first should be 2
```

**Right ✅**: leave a recorded value alone until the walk back is done; for other values, a new `Variable` and a new
forward pass.
```julia
x = Variable(Float32[1, 2, 3])
y = sum_along(multiply(x, x))
backward!(y)
x.grad                # ✅ [2, 4, 6]
```

The two differ only in the assignment between the passes, and it turns the first gradient from 2 into 1998. The cell
below runs both.

**What changes an array in place**: `x.value[i] = v`, `x.value .= ...`, `x.value .+= ...`, `fill!`, `copyto!`, and
any function whose name ends in `!`. **A shared array**: `reshape_to` gives the same memory under another size, so
changing its result changes its input too.

**Updating weights**: Module 07's optimisers change the weights in place, but only *after* the walk back, when the
record has been released: the order that makes it safe.
=#

# %%
x = Variable(Float32[1, 2, 3])
y = sum_along(multiply(x, x))
x.value[1] = 999
backward!(y)
println("Changed in place between the passes: ", x.grad)
x = Variable(Float32[1, 2, 3])
backward!(sum_along(multiply(x, x)))
println("Left alone:                          ", x.grad)

# %% [markdown]
#=
## 📊 Systems Analysis: The Memory and the Time of the Record

### The Memory of the Record

Each operation keeps alive what its pullback captures: its inputs, or its output. The record grows with the number
of operations, not with the number of weights. First, a chain of operations on a tensor of 1 MB.
=#

# %%
"""The bytes of the values of the non-leaf nodes of the graph of `y`, and how many nodes it has."""
function recorded_bytes(y::Variable)
	nodes = filter(node -> node.op !== nothing, topological_order(y))
	return sum(node -> memory_footprint(node.value), nodes; init = 0), length(nodes)
end

function analyze_graph_memory()
	println("📊 Analysis: The Memory of the Record...")
	x = randn(Xoshiro(16), Float32, 500, 500)
	println("A 500 × 500 tensor: ", memory_footprint(x) / 1e6, " MB\n")
	println("Operations  Nodes  Recorded MB  Reachable from the output, MB")
	for n_ops in (1, 2, 4, 8, 16)
		y = Variable(x)
		for _ in 1:n_ops
			y = multiply(y, 2)
		end
		bytes, nodes = recorded_bytes(y)
		println(lpad(n_ops, 10), lpad(nodes, 7), lpad(round(bytes / 1e6; digits = 1), 13),
			lpad(round(Base.summarysize(y) / 1e6; digits = 1), 31))
	end
	y = x
	for _ in 1:16
		y = multiply(y, 2)
	end
	println("\nThe same 16 operations on a plain array: ", round(Base.summarysize(y) / 1e6; digits = 1),
		" MB reachable from the result: nothing recorded")
end

analyze_graph_memory()

# %% [markdown]
#=
**What the measurement shows.** Each `multiply` keeps its result, 1 MB, and its pullback keeps its inputs, which are
the values of the nodes before it: from the output, everything the chain made is reachable, about one tensor more for
each operation, besides the leaf. On plain arrays the same chain keeps only its result: each intermediate is garbage
once the next is made. This is why training takes several times the memory of inference: the activations of every
layer are kept until the walk back has passed them.

### The Time of the Walk Back

A layer's forward pass is one matrix product, $y = W x$. Its walk back is two: $\bar{W} = \bar{y} x^\top$ for the
weight, and $\bar{x} = W^\top \bar{y}$ for the input, which the layer before it needs. A network of three layers,
batches of 64 MNIST-sized samples, your `matmul` of Module 01.
=#

# %%
"""The shortest of `n` timings of `f()`, in milliseconds."""
milliseconds(f; n = 3) = minimum(@elapsed(f()) for _ in 1:n) * 1000

function analyze_backward_cost()
	println("📊 Analysis: The Time of the Walk Back...")
	model = Sequential(Linear(784 => 256, relu), Linear(256 => 128, relu), Linear(128 => 10))
	ps, st = setup(Xoshiro(17), model)
	x, labels = randn(Xoshiro(18), Float32, 784, 64), rand(Xoshiro(19), 1:10, 64)
	loss_of(ps) = cross_entropy_loss(first(model(x, ps, st)), labels)
	loss_of(ps)
	gradient(loss_of, ps)                                    # compiled, before timing
	forward = milliseconds(() -> loss_of(ps))
	tracked = milliseconds(() -> loss_of(track(ps)))
	both = milliseconds(() -> gradient(loss_of, ps))
	W, Δ = ps.layer_1.weight, randn(Xoshiro(20), Float32, 256, 64)
	product = milliseconds(() -> matmul(W, x))
	weight_gradient = milliseconds(() -> matmul(Δ, transpose_dims(x)))
	data_gradient = milliseconds(() -> matmul(transpose_dims(W), Δ))
	println("Forward pass, plain arrays:           ", round(forward; digits = 1), " ms")
	println("Forward pass, recorded:               ", round(tracked; digits = 1), " ms")
	println("Forward and backward, gradient:       ", round(both; digits = 1), " ms")
	println("The walk back alone:                  ", round(both - tracked; digits = 1), " ms, ",
		round((both - tracked) / forward; digits = 1), " times the forward pass")
	println("Of which the gradient of the data x:  ", round(data_gradient; digits = 1), " ms, ",
		round(Int, 100 * data_gradient / (both - tracked)), "% of the walk back, for nothing")
	println("\nThe first layer's three products, each of 256 × 784 × 64 multiply-adds:")
	println("  forward, W x:            ", round(product; digits = 1), " ms")
	println("  the weight's, Δ xᵀ:      ", round(weight_gradient; digits = 1), " ms")
	println("  the data's, Wᵀ Δ:        ", round(data_gradient; digits = 1), " ms")
end

analyze_backward_cost()

# %% [markdown]
#=
**What the measurement shows.** Recording adds little to the forward pass: a `Variable` and a closure for each
operation, beside the matrix products. The walk back took about one and a half times the forward pass, on the machine
this was written on, not the twice that two products for one predict: the first layer's three products have the
same number of multiply-adds and not the same speed. The inner loop of your `matmul` goes along a row of its first
argument, whose elements lie a column apart in memory (Module 01), and the shapes of the three make those rows long
or short. And about half the walk back is spent on the gradient of the data: the rule of `matmul` computes
$W_1^\top \bar{y}$ for the first layer's input, the batch itself, although nothing will use it. PyTorch skips it by checking `requires_grad`
before each gradient; ChainRulesCore.jl lets a rule return a *thunk*, a gradient computed only if it is asked for.
Timings move from run to run: run the cell again to see how much.
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again, then a network of layers, gradient accumulation, a composite expression, and the reductions and
copies every model uses.
=#

# %% test
function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_unbroadcast()
	test_unit_arithmetic_backward()
	test_unit_shape_reduction_backward()
	test_unit_broadcast_gradients()
	test_unit_activation_backward()
	test_unit_loss_backward()
	test_unit_one_hot()
	test_unit_cross_entropy_backward()
	test_unit_engine()
	test_unit_reused_gradients()
	test_unit_network_gradient()
	println("Running integration scenarios...")
	x = Variable(Float32[1; 2;;])
	W1, b1 = Variable(Float32[0.5 0.2; 0.3 0.4; 0.1 0.6]), Variable(Float32[0.1, 0.2, 0.3])
	W2 = Variable(Float32[0.1 0.2 0.3])
	h1 = add(matmul(W1, x), b1)
	h2 = matmul(W2, h1)
	@assert size(h1) == (3, 1) && size(h2) == (1, 1)
	backward!(multiply(h2, h2))
	@assert all(v -> v.grad !== nothing && size(v.grad) == size(v.value), (x, W1, b1, W2)) "Every parameter has a gradient of its size"
	println("  ✓ Layers by hand")
	x = Variable(Float32[2])
	backward!(multiply(x, 3))
	backward!(multiply(x, 5))
	@assert x.grad == Float32[8] "Two walks add up: 3 + 5"
	zero_grad!(x)
	@assert x.grad === nothing
	println("  ✓ Gradients accumulate until zero_grad!")
	a, b = Variable(Float32[1 2; 3 4]), Variable(Float32[2 1; 1 2])
	backward!(sum_along(multiply(add(matmul(a, b), a), b)))
	Ga = numerical_gradient(v -> sum((v * b.value .+ v) .* b.value), a.value)
	@assert isapprox(a.grad, Ga; rtol = 1.0f-2) "((ab) + a) ⊙ b"
	println("  ✓ A composite expression")
	x = Variable(Float32[1 5 3; 4 2 6])
	backward!(add(add(mean_along(x), sum_along(max_along(x; dims = 1))), sum_along(copy(x))))
	@assert x.grad ≈ fill(1.0f0 / 6, 2, 3) .+ Float32[0 1 0; 1 0 1] .+ 1 "mean, max along a dimension, copy"
	println("  ✓ Reductions and copies")
	v = Variable(Float32[1, 2, 3, 4])
	backward!(sum_along(multiply(v[2:end], v[end])))
	@assert v.grad == Float32[0, 4, 4, 2 + 3 + 4 + 4] "Indexing, with end"
	println("  ✓ Indexing")
	println("🎉 ALL TESTS PASSED! Module 06 is complete.")
end

test_module()

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: The Memory of the Record

**Scenario**: a network of 10 layers takes one sample; each layer is a matrix product and a bias.

**Question**: how much memory does the record take, beside the weights?

**Consider**:
- What does each pullback capture: the input of the product, its output, the weight?
- If the weights take 10 MB, what does the record add for one sample? For a batch of 256?
- When is the record freed, by `backward!` or by `gradient`?

### Question 2: Gradient Accumulation

**Scenario**: one weight matrix is used in two places of a network (tied weights), so it appears twice in the graph.

**Question**: `backward!` adds each new gradient to what a `Variable` has gathered: `grad .+ Δ`. Why is adding right
for a value with two users, and what would the walk give if it assigned instead?

**Consider**:
- What does the chain rule say of a variable in two terms of one expression?
- Which of the two would an assignment keep, and does it depend on the order of the walk?
- Why must the topological order reach a value after every user has given it something?
- The same addition goes on across calls of `backward!`. What does that cost you without `zero_grad!`?

### Question 3: The Cost of the Walk Back

**Scenario**: the forward pass of a network of three layers takes 10 ms.

**Question**: is the walk back faster, slower, or the same? Why?

**Consider**:
- The forward pass: products, activations, additions; the walk back: products for the gradients, element-wise
  products for the chain rule
- How many products for each in the forward pass, how many in the walk back?
- Which of them does no one need? (The 📊 analysis measured one.)

```
Forward:  y = W x                  one product
Backward: W̄ = ȳ xᵀ                 one product
          x̄ = Wᵀ ȳ                 another
```

### Question 4: When the Record Goes

**Scenario**: you train a language model on sequences of different lengths, in a loop.

**Question**: with `backward!` on `Variable`s you keep from step to step, where does `zero_grad!` go, and what happens
without it? With `value_and_gradient`, why is there none?

```julia
for (x, y) in loader
	# zero_grad! here?
	loss = loss_of(x, y, tracked_ps)
	backward!(loss)
	# update the weights
	# or zero_grad! here?
end
```

**Consider**:
- Accumulation (Question 2) and what the weights are updated with
- Which leaves `value_and_gradient` makes, and when they are made
- What is left of the graph after each step, and the memory over many steps

### Question 5: Recording by Type

**Scenario**: PyTorch records an operation only if one of its inputs has `requires_grad`; here, only if one is a
`Variable`.

**Question**: why should recording be chosen, not always on? And why is a choice by type, at dispatch, not
the end of the story?

**Consider**:
- The data, the weights, the activations, the labels: which need a gradient?
- What a node keeps (📊 analysis), and what plain arrays keep
- The gradient of the data, which the rule of `matmul` computes although nothing uses it: what would a rule need to
  know to skip it?

After these, consider: what surprised you most? Which trade-offs did you meet, memory or time, simplicity or speed?
=#

# %% [markdown]
#=
## ⭐ Aha Moment: Gradients Flow Automatically

**What you built:** an engine that computes the gradient of any computation made of your functions.

**Why it matters:** before automatic differentiation, every gradient of every model was derived and written by
hand, and every mistake trained a worse model. Now the loss of any network you build is differentiated by the rules
you wrote. PyTorch, JAX and Julia's Zygote and Enzyme all have such an engine at their core: you just built one.
=#

# %%
function demo_autograd()
	println("🎯 AHA MOMENT: Gradients Flow Automatically")
	x, y = Variable(2.0f0), Variable(3.0f0)
	loss = multiply(add(multiply(x, y), 5), add(multiply(x, y), 5))   # (xy + 5)²
	println("x = ", x.value, ", y = ", y.value, ", (xy + 5)² = ", loss.value[])
	backward!(loss)
	println("∂/∂x: worked out by hand 2(xy + 5)y = 66, computed ", x.grad)
	println("∂/∂y: worked out by hand 2(xy + 5)x = 44, computed ", y.grad)
	println("✨ Gradients computed automatically, with no derivative written for this expression!")
end

demo_autograd()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Autograd

Congratulations! You have built the engine that makes networks learn.

### Key Accomplishments
- A rule for each function of Modules 01, 02 and 04, `rrule(f, args...)`, in the convention of Julia's own libraries:
  the result and its pullback
- `unbroadcast`, which sums a gradient back over the dimensions broadcasting stretched
- A `Variable` that records the computation through a method of each function, Modules 01 to 04 unchanged
- `backward!`, a walk in topological order, and `gradient` and `value_and_gradient` of a network's parameters
- All tests pass (`test_module()`), against gradients by hand and finite differences

### Systems Insights Discovered
- **Reverse against forward mode**: one walk gives all $N$ gradients; forward mode would need $N$ sweeps for one loss
- **The record's memory grows with the operations**, about one tensor kept for each, not with the weights
- **The walk back costs two products for each product of the forward pass**, measured at one and a half times its
  time, as products of other shapes run at other speeds; about half went on the gradient of the data, which no one
  uses
- **Gradients add up**: a value with several users gathers from all of them, and a leaf across walks until
  `zero_grad!`; `gradient` makes new leaves each call
- **Recording is chosen by type**: plain arrays record nothing; a rule that cannot tell which inputs need a gradient
  computes them all, the data's too

### Ready for Next Steps
Every weight now has its gradient. What is missing is how to step each weight against it.

**Next**: Module 07 brings the optimisers, SGD and Adam, which turn gradients into better weights.
=#
