# Module 07 of Spinther: Optimisers.
# The source of notebooks/07_optimisers.ipynb, src/optimisers.jl and test/modules/07_optimisers.jl, written from it by
# scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 07: Optimisers

Welcome to Module 07! You are about to build the optimisers that turn the gradients of Module 06 into better weights:
SGD with momentum, Adam and AdamW.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 07: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: Tensors, activations, layers, losses, the data loader, and autograd (Modules 01 to 06): every weight
has its gradient.
**You'll Build**: Three rules that turn a gradient into a step, SGD with momentum, Adam and AdamW, each with the state
it keeps for every weight; and `setup` and `update!`, which apply a rule to every array of a network.
**You'll Enable**: Module 08's training loop, which calls `update!` after each gradient.

**Connection Map**:
```
Autograd (Module 06) → Optimisers → Training (Module 08)
(gradients)            (steps)
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Write SGD with momentum, which damps the zigzag across a narrow valley
2. Write Adam's two moving averages, with their correction for starting at zero
3. Write AdamW's weight decay, decoupled from Adam's scaling, and see what the coupled decay loses
4. Apply a rule to a whole network's parameters, with the state of each array beside it
5. Measure the memory of the optimiser's state, 16 bytes per parameter for Adam, and the time of a step, which memory
   bandwidth sets
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/07_optimisers.ipynb`.
**Building Side:** The same code is in the package, in `src/optimisers.jl`.

```julia
using Spinther   # SGD, Adam, AdamW, setup, update!, and Modules 01 to 06
```

**Why this matters:**
- **Learning:** the update rules every network is trained with, and the memory they cost
- **Building:** Module 08's training step is `update!(state, ps, gradient(loss_of, ps)[1])`, with your optimisers
- **Comparison:** the interface is that of Optimisers.jl, which Lux and Flux use: `state = setup(rule, ps)` and
  `update!(state, ps, grads)`, each rule with its `init` and its `apply!`. Optimisers.jl also chains rules,
  `OptimiserChain(WeightDecay(), Adam())`, and has many more; TinyTorch, like PyTorch, makes each optimiser an object
  that holds the parameters
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: Modules 03 (Layers), whose parameters are named tuples of arrays, and 06 (Autograd), whose
`gradient` gives their gradients in the same structure.

**External Dependencies**: Julia's standard library `Random`, in the tests.

**Spinther Dependencies**: `setup` of Module 03, which this module extends with a method for a rule; `Linear`,
`Sequential`, `tanh_activation`, `mse_loss` and `gradient`, with which its tests train a network. All from the package,
so that this module works whether or not you finished those.

**Dependency Flow**:
```
Modules 03, 06 → Module 07 (Optimisers) → Module 08 (Training)
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **5.4.4 Gradient descent and parameter updates** (p. 213): the update rule, the 8 bytes per parameter that plain
  gradient descent already holds, and why momentum and adaptive methods add more.
- **8.3.2 Optimisers and their memory** (p. 370): mini-batches in 8.3.2.1 (p. 371); momentum, RMSprop and Adam, with
  its bias correction, in 8.3.2.2 (p. 371); in 8.3.2.3 (p. 372) the 16 bytes per parameter of Adam's training state,
  AdamW, and the memory of GPT-2's optimiser.
- **8.3.2.4 The optimiser step** (p. 374): Adam's step as an algorithm, the 28 bytes it moves per parameter, and fused
  optimiser kernels; **8.3.2.5 Reducing optimiser memory** (p. 374): Adafactor, 8-bit moments and GaLore.
- **8.4.4 Parameter updates** (p. 387): the step on the path between one forward pass and the next.
- **8.4.5 Training state and checkpoints** (p. 388): why the moments and the step counters are saved and restored
  together.

In *Speech and Language Processing* (Jurafsky and Martin), draft of 2026-08-19,
[web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/):

- **4.6 Gradient Descent** (p. 103), worked through by hand, and **4.6.4**, mini-batch training (p. 107).
- **4.14 Advanced: Regularisation** (p. 121): L2 regularisation, whose gradient is SGD's weight decay.
- **6.6.5 More details on learning** (p. 175): the learning rate among the hyperparameters, and Adam as a variant of
  gradient descent.
=#

# %%
import Spinther: setup
using Spinther: Linear, Sequential, tanh_activation, mse_loss, gradient
using Random

# %% export
export AbstractRule, SGD, Adam, AdamW, Leaf, init, apply!, update_moments!, update!

# %% [markdown]
#=
## 💡 Introduction: What Are Optimisers?

An optimiser turns the gradient of every weight into a step. Gradient descent steps straight down the slope; the
others remember something of the past steps, and that memory is both their strength and their cost.

### A Narrow Valley

Loss surfaces are rarely round bowls. Take one that curves a hundred times more steeply along one axis than along the
other:

$$\mathcal{L}(w_1, w_2) = 50 w_1^2 + 0.5 w_2^2, \qquad \nabla \mathcal{L} = (100\, w_1,\; w_2)$$

- **The steep axis $w_1$**: a large gradient; a step that is too long jumps across the valley and back.
- **The gentle axis $w_2$**: a small gradient; the same step barely moves along the valley's floor.

The ratio of the two curvatures, the *condition number* $\kappa = 100$, is what every optimiser here is built to
cope with. Each is the same template with a different step $\mathbf{u}$:

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta\, \mathbf{u}(\mathbf{g}_t, \mathbf{s}_t)$$

where $\eta$ is the learning rate, $\mathbf{g}_t$ the gradient, and $\mathbf{s}_t$ the state the optimiser keeps.
📊 Systems Analysis runs all of them on this valley.
=#

# %% [markdown]
#=
## 📐 Foundations: Three Rules

### 1. Momentum

A ball rolling along a narrow valley: the pushes across it alternate and cancel, the push along it adds up. Momentum
keeps a *velocity* $\mathbf{v}$, a running sum of the gradients:

$$\mathbf{v}_t = \mu\, \mathbf{v}_{t-1} + \mathbf{g}_t, \qquad \boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta\, \mathbf{v}_t$$

Unrolled, $\mathbf{v}_t = \sum_{\tau \le t} \mu^{t-\tau} \mathbf{g}_\tau$: gradients that keep their sign add up, to
$1/(1-\mu) = 10$ times one of them at $\mu = 0.9$; gradients that flip sign cancel.

### 2. Adam: Adaptive Moment Estimation

Adam keeps two moving averages for every weight, of the gradient (the first moment $\mathbf{m}$) and of its square
(the second, $\mathbf{v}$), and divides one by the root of the other:

$$\begin{aligned}
\mathbf{m}_t &= \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1)\, \mathbf{g}_t, & \hat{\mathbf{m}}_t &= \frac{\mathbf{m}_t}{1 - \beta_1^t} \\
\mathbf{v}_t &= \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2)\, \mathbf{g}_t^2, & \hat{\mathbf{v}}_t &= \frac{\mathbf{v}_t}{1 - \beta_2^t} \\
\boldsymbol{\theta}_{t+1} &= \boldsymbol{\theta}_t - \eta\, \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}
\end{aligned}$$

Each weight's step is its average gradient over its typical size: about $\eta$ for every weight, whether its gradients
are large or small.

### 3. AdamW: Decoupled Weight Decay

Weight decay pulls every weight towards zero, by $\lambda \boldsymbol{\theta}$. Added to the gradient, as SGD does, it
goes through Adam's division and is rescaled weight by weight. AdamW subtracts it from the weight directly:

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \left( \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} + \lambda\, \boldsymbol{\theta}_t \right)$$

| Rule | State for each weight | Step $\mathbf{u}_t$ | Weight decay |
|:---|:---|:---|:---|
| **SGD** | none | $\mathbf{g}_t$ | added to the gradient |
| **SGD with momentum** | the velocity $\mathbf{v}$ | $\mathbf{v}_t = \mu \mathbf{v}_{t-1} + \mathbf{g}_t$ | added to the gradient |
| **Adam** | the moments $\mathbf{m}$ and $\mathbf{v}$ | $\hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ | added to the gradient |
| **AdamW** | the moments $\mathbf{m}$ and $\mathbf{v}$ | $\hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ | **decoupled**: $\lambda \boldsymbol{\theta}_t$ added to the step |
=#

# %% [markdown]
#=
## 🏗️ Implementation: Building Optimisers

### Rules, State and Parameters, Kept Apart

In TinyTorch, as in PyTorch, an optimiser is an object that holds the list of parameters and their state, and
`optimizer.step()` changes them. In Julia's style, as in Optimisers.jl, three things are kept apart:

| Thing | What it is | Here |
|:---|:---|:---|
| **A rule** | the hyperparameters, nothing else | `SGD(0.01; momentum = 0.9)`, `Adam(0.001)` |
| **The state** | what the rule keeps for each array: a velocity, two moments | `init(rule, x)`, a `Leaf` for each array |
| **The parameters** | the network's named tuple of arrays, from Module 03 | `ps`, stepped in place |

A rule has two methods, which you write: `init(rule, x)` makes the state of one array, and
`apply!(rule, state, x, dx)` takes that state, the array and its gradient and returns the new state and the step.
`setup(rule, ps)` makes a tree of the shape of `ps` with a `Leaf` for each array, and `update!(state, ps, grads)` walks
the three trees together and subtracts each step from its array.

```julia
ps, st = setup(Xoshiro(1), model)          # Module 03: the parameters
state = setup(Adam(0.001), ps)             # this module: the optimiser's state
grads = gradient(loss_of, ps)[1]           # Module 06: the gradients, in the structure of ps
update!(state, ps, grads)                  # every array of ps, one step down
```

The rules first. Each stores its hyperparameters as `Float32`: a `Float64` learning rate times a `Float32` array is a
`Float64` array in Julia, twice the memory of the step, so the constructors convert them, once.
=#

# %% export
"""
    AbstractRule

The supertype of the optimisers' rules: `SGD`, `Adam` and `AdamW`. A rule holds its hyperparameters; its methods
`init` and `apply!` say what state it keeps for an array and how it makes a step.
"""
abstract type AbstractRule end

"""Throws unless each named value is finite and at least zero, and, if `below_one`, less than one."""
function check_hyperparameters(; below_one = (), values...)
	for (name, value) in pairs(values)
		isfinite(value) && value >= 0 || throw(ArgumentError(
			"$name must be finite and at least zero, not $value\n" *
			"  💡 A negative learning rate climbs the loss; a negative decay grows the weights\n" *
			"  🔧 Pass a value such as $name = 0.01"))
		name in below_one && value >= 1 && throw(ArgumentError(
			"$name must be less than one, not $value\n" *
			"  💡 A moving average with a factor of one never forgets, and above one it grows without bound\n" *
			"  🔧 Pass a value such as 0.9"))
	end
end

# %% [markdown]
#=
## 🏗️ SGD: Stochastic Gradient Descent

### Steepest Descent

The gradient points where the loss rises fastest, so the step goes the other way:

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta\, \nabla_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta}_t)$$

*Stochastic* because the gradient is that of a mini-batch (Module 05), an estimate of the whole dataset's.

### The Zigzag, and Momentum

In the narrow valley a step long enough for the gentle axis overshoots the steep one: the gradient across the valley
flips sign at every step, $\mathbf{g}_{t+1} \approx -\mathbf{g}_t$ along $w_1$, while along $w_2$ it barely moves.
Momentum (Polyak's heavy ball) adds up the gradients in its velocity, where the flips cancel and the steady push
along the floor grows:

| | SGD ($\mu = 0$) | SGD with momentum ($\mu = 0.9$) |
|:---|:---|:---|
| **Velocity** | $\mathbf{v}_t = \mathbf{g}_t$ | $\mathbf{v}_t = 0.9\, \mathbf{v}_{t-1} + \mathbf{g}_t$ |
| **A steady gradient's step** | $\eta\, \mathbf{g}$ | up to $\eta\, \mathbf{g} / (1 - \mu) = 10\, \eta\, \mathbf{g}$ |
| **In a narrow valley** | zigzags across | cancels the zigzag, speeds along |
| **State** | none | 4 bytes per weight, the velocity |

### Weight Decay, Added to the Gradient

SGD's weight decay is the gradient of L2 regularisation, $\frac{\lambda}{2} \|\boldsymbol{\theta}\|^2$, added to the
loss's: $\mathbf{g} \leftarrow \mathbf{g} + \lambda \boldsymbol{\theta}$. Each step then shrinks every weight by the
same factor, $1 - \eta\lambda$, besides the gradient's step.
=#

# %% export
"""
    SGD(learning_rate = 0.01; momentum = 0, weight_decay = 0)

Stochastic gradient descent: `x .-= learning_rate .* v`, where the velocity `v = momentum .* v .+ g` is kept for each
array when `momentum > 0`, and `g` is the gradient plus `weight_decay .* x`.
"""
struct SGD <: AbstractRule
	learning_rate::Float32
	momentum::Float32
	weight_decay::Float32
	function SGD(learning_rate::Real = 0.01; momentum::Real = 0, weight_decay::Real = 0)
		check_hyperparameters(; learning_rate, momentum, weight_decay, below_one = (:momentum,))
		return new(learning_rate, momentum, weight_decay)
	end
end

"""
    init(rule, x)

The state that `rule` keeps for the array `x`: for `SGD`, its velocity, an array of zeros of the size of `x` when
`rule.momentum > 0`, else `nothing`.

TODO: Return the velocity of `x`, or `nothing` without momentum.

APPROACH:
1. Without momentum, `rule.momentum == 0`, there is no state: `nothing`
2. With it, the velocity starts at zero: `zero(x)`, an array of zeros of the size and type of `x`

EXAMPLE:
```julia
julia> init(SGD(0.1; momentum = 0.9), Float32[1, 2])
2-element Vector{Float32}:
 0.0
 0.0
```
"""
function init(rule::SGD, x::AbstractArray)
	# BEGIN SOLUTION
	return rule.momentum == 0 ? nothing : zero(x)
	# END SOLUTION
end

"""
    apply!(rule, state, x, dx)

One step of `rule` for the array `x`, whose gradient is `dx`: the new state, and the step to subtract from `x`. The
state's arrays are changed in place; `x` is not.

TODO: Write SGD's step, with weight decay and momentum.

APPROACH:
1. The gradient: `dx`, plus `rule.weight_decay .* x` if the decay is not zero
2. Without momentum (`state === nothing`): return `nothing` and `rule.learning_rate .* g`
3. With it: `state .= rule.momentum .* state .+ g`, in place, then return `state` and `rule.learning_rate .* state`

EXAMPLE:
```julia
julia> apply!(SGD(0.1), nothing, Float32[1, 2], Float32[0.1, 0.2])
(nothing, Float32[0.01, 0.02])
```

HINT: `.=` writes into the array that is already there: the velocity is kept from step to step without a new one.
"""
function apply!(rule::SGD, state, x::AbstractArray, dx::AbstractArray)
	# BEGIN SOLUTION
	g = rule.weight_decay == 0 ? dx : dx .+ rule.weight_decay .* x
	state === nothing && return nothing, rule.learning_rate .* g
	state .= rule.momentum .* state .+ g
	return state, rule.learning_rate .* state
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: SGD

**What we're testing**: SGD's step without momentum, with it over two steps, and with weight decay
**Why it matters**: the rule every other is measured against
**Expected**: the values worked out by hand, in `Float32`
=#

# %% test
using Random: Xoshiro

function test_unit_sgd()
	println("🧪 Unit Test: SGD...")
	x, dx = Float32[1, 2], Float32[0.1, 0.2]
	state, step = apply!(SGD(0.1), init(SGD(0.1), x), x, dx)
	@assert state === nothing && step ≈ Float32[0.01, 0.02] "x - 0.1 × [0.1, 0.2]"
	@assert eltype(step) == Float32 "A Float32 step for Float32 weights"
	println("  ✓ A plain step")
	rule = SGD(0.1; momentum = 0.9)
	velocity = init(rule, x)
	@assert velocity == zeros(Float32, 2) "The velocity starts at zero"
	velocity, step = apply!(rule, velocity, x, dx)
	@assert step ≈ Float32[0.01, 0.02] "The first step: v = g"
	kept = velocity
	velocity, step = apply!(rule, velocity, x, dx)
	@assert velocity ≈ Float32[0.19, 0.38] && step ≈ Float32[0.019, 0.038] "The second: v = 0.9 × [0.1, 0.2] + [0.1, 0.2]"
	@assert velocity === kept "The velocity is changed in place"
	println("  ✓ Momentum")
	_, step = apply!(SGD(0.1; weight_decay = 0.01), nothing, x, dx)
	@assert step ≈ 0.1f0 .* Float32[0.11, 0.22] "The gradient plus 0.01 × [1, 2]"
	println("  ✓ Weight decay")
	@assert try SGD(-0.1); false catch error; error isa ArgumentError end "A negative learning rate is refused"
	@assert try SGD(0.1; momentum = 1); false catch error; error isa ArgumentError end "A momentum of one is refused"
	println("  ✓ Hyperparameters checked")
	println("✅ SGD works correctly!")
end

test_unit_sgd()

# %% [markdown]
#=
## 🏗️ Adam: Adaptive Moment Estimation

### One Learning Rate for Weights of Every Scale

In a deep network the gradients of the first layers may be a thousand times smaller than those of the last. One
learning rate cannot suit both: small enough for the last layers, it barely moves the first; large enough for the
first, it throws the last about. Adam gives each weight a step of about $\eta$, by dividing its average gradient by its
typical size.

### Two Moving Averages

$$\begin{aligned}
\mathbf{m}_t &= \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1)\, \mathbf{g}_t && \text{the first moment: the average gradient} \\
\mathbf{v}_t &= \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2)\, \mathbf{g}_t^2 && \text{the second: the average square}
\end{aligned}$$

With the usual $\beta_1 = 0.9$ and $\beta_2 = 0.999$, $\mathbf{m}$ averages over about the last 10 steps and
$\mathbf{v}$ over about the last 1000.

### Correcting the Start at Zero

Both averages start at zero, so at first they are too small: after one step $\mathbf{m}_1 = 0.1\, \mathbf{g}_1$.
For gradients of a steady mean, $\mathbb{E}[\mathbf{m}_t] = (1 - \beta_1^t)\, \mathbb{E}[\mathbf{g}]$, and dividing by
$1 - \beta_1^t$ undoes it:

| Step $t$ | $\mathbf{m}_t$, for a steady $\mathbf{g}$ | $1 - \beta_1^t$ | $\hat{\mathbf{m}}_t$ |
|:---:|:---|:---|:---|
| 1 | $0.100\, \mathbf{g}$ | $0.100$ | $\mathbf{g}$ |
| 2 | $0.190\, \mathbf{g}$ | $0.190$ | $\mathbf{g}$ |
| 3 | $0.271\, \mathbf{g}$ | $0.271$ | $\mathbf{g}$ |

The correction fades as $\beta^t \to 0$: after 50 steps for $\mathbf{m}$, after several thousand for $\mathbf{v}$.

Each array keeps its own count of steps, $t$, in its state: an array that got no gradient at a step (`nothing`) has
not been averaged, and its correction must not move on. Adam and AdamW keep the same state, so one method of `init`
serves both.
=#

# %% export
"""
    Adam(learning_rate = 0.001; betas = (0.9, 0.999), epsilon = 1e-8, weight_decay = 0)

Adam: each array's step is `learning_rate .* m̂ ./ (sqrt.(v̂) .+ epsilon)`, from moving averages of the gradient and
of its square kept for each array, corrected for their start at zero. Weight decay is added to the gradient.
"""
struct Adam <: AbstractRule
	learning_rate::Float32
	betas::NTuple{2, Float32}
	epsilon::Float32
	weight_decay::Float32
	function Adam(learning_rate::Real = 0.001; betas = (0.9, 0.999), epsilon::Real = 1e-8, weight_decay::Real = 0)
		β1, β2 = betas
		check_hyperparameters(; learning_rate, β1, β2, epsilon, weight_decay, below_one = (:β1, :β2))
		return new(learning_rate, (β1, β2), epsilon, weight_decay)
	end
end

"""
    AdamW(learning_rate = 0.001; betas = (0.9, 0.999), epsilon = 1e-8, weight_decay = 0.01)

Adam with decoupled weight decay: each array's step is
`learning_rate .* (m̂ ./ (sqrt.(v̂) .+ epsilon) .+ weight_decay .* x)`, the moments averaging the gradient alone.
"""
struct AdamW <: AbstractRule
	learning_rate::Float32
	betas::NTuple{2, Float32}
	epsilon::Float32
	weight_decay::Float32
	function AdamW(learning_rate::Real = 0.001; betas = (0.9, 0.999), epsilon::Real = 1e-8, weight_decay::Real = 0.01)
		β1, β2 = betas
		check_hyperparameters(; learning_rate, β1, β2, epsilon, weight_decay, below_one = (:β1, :β2))
		return new(learning_rate, (β1, β2), epsilon, weight_decay)
	end
end

"""
    init(rule::Union{Adam, AdamW}, x)

The state of Adam and AdamW for the array `x`: the named tuple `(m, v, t)` of the two moments, arrays of zeros of the
size of `x`, and the count of the steps they have averaged, zero.

TODO: Return the moments and the count of a new array.

EXAMPLE:
```julia
julia> init(Adam(), Float32[1, 2])
(m = Float32[0.0, 0.0], v = Float32[0.0, 0.0], t = 0)
```

HINT: `(m = ..., v = ..., t = ...)` makes a named tuple; `zero(x)` twice makes two arrays, not one.
"""
function init(rule::Union{Adam, AdamW}, x::AbstractArray)
	# BEGIN SOLUTION
	return (m = zero(x), v = zero(x), t = 0)
	# END SOLUTION
end

# %% [markdown]
#=
### The Moments: Averaged in Place, Corrected

`update_moments!` is the part of the step that Adam and AdamW share. It averages the gradient into the two moments,
in place, counts the step, and returns the new state with the corrected moments:

$$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1)\, \mathbf{g}_t, \qquad
\mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2)\, \mathbf{g}_t^2, \qquad
\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \qquad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}$$
=#

# %% export
"""
    update_moments!(rule, state, dx)

Averages the gradient `dx` into the moments of `state`, in place, and counts the step: the new state `(m, v, t)`, and
the corrected moments `m̂` and `v̂`, new arrays.

TODO: Update the moments and return the state with the corrected moments.

APPROACH:
1. `β1, β2 = rule.betas`, and `(; m, v, t) = state` takes the state apart
2. `m .= β1 .* m .+ (1 - β1) .* dx` and `v .= β2 .* v .+ (1 - β2) .* dx .^ 2`: in place
3. `t + 1` is the new count
4. `m̂ = m ./ (1 - β1^t)` and `v̂ = v ./ (1 - β2^t)`, with the new count
5. Return `(m = m, v = v, t = t)`, `m̂` and `v̂`

EXAMPLE:
```julia
julia> state, m̂, v̂ = update_moments!(Adam(), init(Adam(), Float32[1, 2]), Float32[0.1, 0.2]);

julia> m̂, v̂   # at the first step, the gradient and its square
(Float32[0.1, 0.2], Float32[0.01, 0.04])
```

HINT: `(; m, v, t) = state` sets `m`, `v` and `t` from the fields of the same names.
"""
function update_moments!(rule::Union{Adam, AdamW}, state, dx::AbstractArray)
	# BEGIN SOLUTION
	β1, β2 = rule.betas
	(; m, v, t) = state
	m .= β1 .* m .+ (1 - β1) .* dx
	v .= β2 .* v .+ (1 - β2) .* dx .^ 2
	t += 1
	m̂ = m ./ (1 - β1^t)
	v̂ = v ./ (1 - β2^t)
	return (m = m, v = v, t = t), m̂, v̂
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Adam's Moments

**What we're testing**: the moving averages, their correction, and the count of steps
**Why it matters**: wrong moments give every weight a wrong step size, silently
**Expected**: at the first step, the gradient and its square; the moments changed in place; Adam and AdamW alike
=#

# %% test
function test_unit_adam_moments()
	println("🧪 Unit Test: Adam's Moments...")
	x, dx = Float32[1, 2], Float32[0.1, 0.2]
	state = init(Adam(0.01), x)
	@assert state.m == zeros(Float32, 2) && state.v == zeros(Float32, 2) && state.t == 0 "Zeros, and no step yet"
	@assert state.m !== state.v "Two arrays, not one"
	m, v = state.m, state.v
	state, m̂, v̂ = update_moments!(Adam(0.01), state, dx)
	@assert state.m ≈ Float32[0.01, 0.02] && state.v ≈ Float32[1.0f-5, 4.0f-5] "m = 0.1 g, v = 0.001 g²"
	@assert m̂ ≈ dx && isapprox(v̂, dx .^ 2; rtol = 1.0f-3) "Corrected, the gradient and its square"
	@assert state.t == 1 && state.m === m && state.v === v "One step, counted; the moments changed in place"
	println("  ✓ The first step")
	state, m̂, v̂ = update_moments!(Adam(0.01), state, dx)
	@assert state.t == 2 && m̂ ≈ dx "A steady gradient stays the gradient, corrected"
	println("  ✓ The second")
	_, m̂W, v̂W = update_moments!(AdamW(0.01), init(AdamW(0.01), x), dx)
	@assert m̂W ≈ dx && isapprox(v̂W, dx .^ 2; rtol = 1.0f-3) "AdamW's moments are Adam's"
	println("  ✓ AdamW alike")
	@assert try Adam(; betas = (1, 0.999)); false catch error; error isa ArgumentError end "β₁ = 1 is refused"
	println("✅ Adam's moments work correctly!")
end

test_unit_adam_moments()

# %% [markdown]
#=
### Adam's Step

| Step | What it does |
|:---|:---|
| **1. The gradient** | `dx`, plus `weight_decay .* x` if there is decay: coupled, added before the moments |
| **2. The moments** | `update_moments!`, the new state and the corrected moments |
| **3. The step** | $\eta\, \hat{\mathbf{m}} / (\sqrt{\hat{\mathbf{v}}} + \epsilon)$ |
=#

# %% export
"""
    apply!(rule::Adam, state, x, dx)

Adam's step for the array `x`, whose gradient is `dx`: the new state and the step,
`learning_rate .* m̂ ./ (sqrt.(v̂) .+ epsilon)`.

TODO: Write Adam's step with `update_moments!`.

APPROACH:
1. The gradient: `dx`, plus `rule.weight_decay .* x` if the decay is not zero
2. `state, m̂, v̂ = update_moments!(rule, state, g)`
3. Return `state` and `rule.learning_rate .* m̂ ./ (sqrt.(v̂) .+ rule.epsilon)`

EXAMPLE:
```julia
julia> rule = Adam(0.01); _, step = apply!(rule, init(rule, Float32[1, 2]), Float32[1, 2], Float32[0.1, 0.2]);

julia> step   # at the first step, the learning rate times the gradient's sign
2-element Vector{Float32}:
 0.01
 0.01
```
"""
function apply!(rule::Adam, state, x::AbstractArray, dx::AbstractArray)
	# BEGIN SOLUTION
	g = rule.weight_decay == 0 ? dx : dx .+ rule.weight_decay .* x
	state, m̂, v̂ = update_moments!(rule, state, g)
	return state, rule.learning_rate .* m̂ ./ (sqrt.(v̂) .+ rule.epsilon)
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Adam

**What we're testing**: Adam's first step, worked out by hand; weight decay; a second step
**Why it matters**: the optimiser most networks are trained with
**Expected**: at the first step, $\hat{\mathbf{m}} / \sqrt{\hat{\mathbf{v}}} = \mathbf{g}/|\mathbf{g}|$, so each weight
moves by the learning rate, whatever the size of its gradient
=#

# %% test
function test_unit_adam()
	println("🧪 Unit Test: Adam...")
	rule = Adam(0.01)
	x = Float32[1, 2]
	state, step = apply!(rule, init(rule, x), x, Float32[0.1, -20])
	@assert isapprox(step, Float32[0.01, -0.01]; rtol = 1.0f-4) "Both weights move by the learning rate"
	@assert state.t == 1
	println("  ✓ A step of the learning rate, at any scale of gradient")
	state, step = apply!(rule, state, x, Float32[0.1, -20])
	@assert state.t == 2 && isapprox(step, Float32[0.01, -0.01]; rtol = 1.0f-4) "A steady gradient, the same step"
	println("  ✓ A second step")
	decayed = Adam(0.01; weight_decay = 0.5)
	_, plain = apply!(rule, init(rule, x), x, Float32[0.1, 0.2])
	_, with_decay = apply!(decayed, init(decayed, x), x, Float32[-0.1, 0.2])
	@assert with_decay[1] > 0 && plain[1] > 0 "The decay, 0.5 × 1, outweighs a gradient of -0.1"
	println("  ✓ Weight decay, added to the gradient")
	println("✅ Adam works correctly!")
end

test_unit_adam()

# %% [markdown]
#=
## 🏗️ AdamW: Adam with Decoupled Weight Decay

### Weight Decay Is Not L2 Regularisation, in Adam

For SGD the two are one thing (Loshchilov and Hutter): adding $\lambda \boldsymbol{\theta}$ to the gradient gives

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta\, (\mathbf{g}_t + \lambda \boldsymbol{\theta}_t) = (1 - \eta \lambda)\, \boldsymbol{\theta}_t - \eta\, \mathbf{g}_t$$

every weight shrinking by the same factor. In Adam, the decay added to the gradient goes through the division:

$$\Delta \boldsymbol{\theta}_t \approx -\eta\, \frac{\mathbf{g}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} - \frac{\eta \lambda}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}\, \boldsymbol{\theta}_t$$

- **Weights with large gradients**: $\hat{\mathbf{v}}$ is large, and their decay all but vanishes.
- **Weights with small gradients**: $\hat{\mathbf{v}}$ is small, and their decay is magnified.

The decay comes out the wrong way round: weakest where the weights are most active.

### The Decoupled Step

AdamW averages the gradient alone into the moments, and adds the decay to the step after the division:

$$\boldsymbol{\theta}_{t+1} = \underbrace{(1 - \eta \lambda)\, \boldsymbol{\theta}_t}_{\text{the same for every weight}} - \underbrace{\eta\, \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}}_{\text{Adam's step}}$$

| | Adam, decay added to the gradient | AdamW, decay decoupled |
|:---|:---|:---|
| **Averaged into the moments** | $\mathbf{g}_t + \lambda \boldsymbol{\theta}_t$ | $\mathbf{g}_t$ |
| **Each weight's decay** | $\eta \lambda / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$, weight by weight | $\eta \lambda$, the same for all |
| **The best $\lambda$** | moves with $\eta$ | largely independent of $\eta$ |

The state is the same as Adam's, and so is `init`: only the step differs.
=#

# %% export
"""
    apply!(rule::AdamW, state, x, dx)

AdamW's step for the array `x`, whose gradient is `dx`: the new state and the step,
`learning_rate .* (m̂ ./ (sqrt.(v̂) .+ epsilon) .+ weight_decay .* x)`, the moments averaging `dx` alone.

TODO: Write AdamW's step, the decay outside the moments.

APPROACH:
1. `state, m̂, v̂ = update_moments!(rule, state, dx)`: the gradient alone, no decay
2. Return `state` and `rule.learning_rate .* (m̂ ./ (sqrt.(v̂) .+ rule.epsilon) .+ rule.weight_decay .* x)`

EXAMPLE:
```julia
julia> rule = AdamW(0.1; betas = (0, 0), weight_decay = 0.5);

julia> last(apply!(rule, init(rule, Float32[2]), Float32[2], Float32[1]))   # 0.1 × (1 + 0.5 × 2)
1-element Vector{Float32}:
 0.2
```
"""
function apply!(rule::AdamW, state, x::AbstractArray, dx::AbstractArray)
	# BEGIN SOLUTION
	state, m̂, v̂ = update_moments!(rule, state, dx)
	return state, rule.learning_rate .* (m̂ ./ (sqrt.(v̂) .+ rule.epsilon) .+ rule.weight_decay .* x)
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: AdamW

**What we're testing**: AdamW's step against Adam's, with and without weight decay
**Why it matters**: the optimiser of most large models today
**Expected**: with $\beta_1 = \beta_2 = 0$, so that the moments are this step's gradient, a weight of 2 with a gradient
of 1, $\eta = 0.1$ and $\lambda = 0.5$: AdamW steps $0.1 \times (1 + 0.5 \times 2) = 0.2$; Adam divides the decay
away with the gradient and steps $0.1$, as if there were no decay
=#

# %% test
function test_unit_adamw()
	println("🧪 Unit Test: AdamW...")
	x, dx = Float32[2], Float32[1]
	decoupled = AdamW(0.1; betas = (0, 0), weight_decay = 0.5)
	coupled = Adam(0.1; betas = (0, 0), weight_decay = 0.5)
	_, step = apply!(decoupled, init(decoupled, x), x, dx)
	@assert step ≈ Float32[0.2] "AdamW: 0.1 × (1 + 0.5 × 2)"
	_, step = apply!(coupled, init(coupled, x), x, dx)
	@assert step ≈ Float32[0.1] "Adam: (1 + 1) / √(1 + 1)², the decay divided away"
	println("  ✓ The decay kept by AdamW, lost by Adam")
	x, dx = Float32[1, 2], Float32[0.1, 0.2]
	_, adam = apply!(Adam(0.01), init(Adam(0.01), x), x, dx)
	_, adamw = apply!(AdamW(0.01; weight_decay = 0), init(AdamW(0.01), x), x, dx)
	@assert adam ≈ adamw "Without decay, AdamW is Adam"
	_, adamw = apply!(AdamW(0.01), init(AdamW(0.01), x), x, dx)
	@assert adamw ≈ adam .+ 0.01f0 .* 0.01f0 .* x "The default decay, 0.01, adds η λ x"
	println("  ✓ Without decay, Adam")
	println("✅ AdamW works correctly!")
end

test_unit_adamw()

# %% [markdown]
#=
## 🔧 Integration: The Optimiser's State for a Whole Network

### A Tree of the Shape of the Parameters

A network's parameters are a named tuple of named tuples of arrays (Module 03). `setup(rule, ps)` makes a tree of the
same shape, with a `Leaf` where `ps` has an array of floating-point numbers: the rule, and the state `init` made for
that array. Anything else, a layer without parameters or an array of integers, gets `nothing`: it is not trained.

```julia
julia> ps, st = setup(Xoshiro(1), Sequential(Linear(4 => 3, relu), Linear(3 => 2)));

julia> state = setup(SGD(0.1; momentum = 0.9), ps);

julia> state.layer_1.weight.state   # the velocity of the first layer's weight, 3 × 4
```

`setup` has two methods now: `setup(rng, layer)`, Module 03's, makes a layer's parameters; `setup(rule, ps)` makes the
optimiser's state for them. Julia picks by the type of the first argument.

The same array twice in `ps`, a weight shared by two layers, would get two states and two steps: `setup` refuses it.
(Optimisers.jl instead gives a shared array one state and adds its two gradients.)

### `update!`: Three Trees Walked Together

`update!(state, ps, grads)` walks the state, the parameters and their gradients together, as `map` walks named tuples
with the same names. At each `Leaf`, `apply!` gives the new state and the step, and the step is subtracted from the
array, in place. A gradient of `nothing` leaves the array and its state as they are.

### Where Are `zero_grad` and `step`?

TinyTorch's optimiser has `zero_grad()`, because PyTorch adds each walk's gradients to `param.grad` (Module 06,
Question 2). `gradient` returns new gradients each time, so there is nothing to clear. And TinyTorch's `step()`, which
reads the gradients from the parameters, is `update!`, which takes them as an argument. Adam's count of steps is in
each array's state, `t`.
=#

# %% export
"""
    Leaf(rule, state)

The optimiser's state for one array: the rule, and what it keeps for that array, changed by each `update!`.
"""
mutable struct Leaf{R <: AbstractRule, S}
	rule::R
	state::S
end

Base.show(io::IO, leaf::Leaf) = print(io, "Leaf(", nameof(typeof(leaf.rule)), ")")

"""
    setup(rule::AbstractRule, ps)

The optimiser's state for the parameters `ps`: a tree of the shape of `ps`, through tuples and named tuples, with a
`Leaf(rule, init(rule, x))` for each array `x` of floating-point numbers and `nothing` for anything else. Throws if
an array appears twice.
"""
function setup(rule::AbstractRule, ps)
	return make_leaves(rule, ps, IdDict{Any, Nothing}())
end

function make_leaves(rule, x::AbstractArray{<:AbstractFloat}, seen)
	haskey(seen, x) && throw(ArgumentError(
		"The same array appears twice in the parameters\n" *
		"  💡 It would get two states and two steps at each update\n" *
		"  🔧 Keep each array once in the parameters, or give each place an array of its own"))
	seen[x] = nothing
	return Leaf(rule, init(rule, x))
end
make_leaves(rule, x::Union{Tuple, NamedTuple}, seen) = map(p -> make_leaves(rule, p, seen), x)
make_leaves(rule, x, seen) = nothing

"""
    update!(state, ps, grads)

One step of the optimiser for every array of the parameters `ps`, in place, from their gradients `grads`, both of the
shape of `state` (which `setup` made): each `Leaf`'s state is updated, and its step subtracted from its array. A
gradient of `nothing` leaves the array and its state unchanged. Returns `ps`.
"""
function update!(state::Union{Tuple, NamedTuple}, ps, grads)
	grads === nothing && return ps
	map((s, p, g) -> update!(s, p, g), state, ps, grads)
	return ps
end

update!(::Nothing, x, dx) = x

# %% [markdown]
#=
### One Array's Step

The method for a `Leaf` is where the step is taken: the rule's `apply!`, then the subtraction, in place.
=#

# %% export
"""
    update!(leaf::Leaf, x, dx)

One step of the leaf's rule for the array `x`, whose gradient is `dx`: the leaf's state is updated, and the step is
subtracted from `x`, in place. Nothing changes if `dx` is `nothing`. Returns `x`.

TODO: Take the step and store the new state.

APPROACH:
1. `state, step = apply!(leaf.rule, leaf.state, x, dx)`
2. `leaf.state = state`: the leaf is mutable, so the state is kept for the next step
3. `x .-= step`, in place: the network's arrays are the ones that change

HINT: `leaf.state, step = apply!(...)` stores the state in one line.
"""
function update!(leaf::Leaf, x::AbstractArray, dx)
	dx === nothing && return x
	size(dx) == size(x) || throw(DimensionMismatch(
		"A gradient of size $(size(dx)) for an array of size $(size(x))\n" *
		"  💡 The gradients must have the structure and the sizes of the parameters\n" *
		"  🔧 Pass gradient(loss_of, ps)[1], the gradient with respect to ps"))
	# BEGIN SOLUTION
	leaf.state, step = apply!(leaf.rule, leaf.state, x, dx)
	x .-= step
	# END SOLUTION
	return x
end

# %% [markdown]
#=
### 🧪 Unit Test: The Optimiser's State

**What we're testing**: `setup` for a network; what it leaves out and what it refuses
**Why it matters**: every array of the network needs its own state, and only those arrays
**Expected**: a `Leaf` for each weight and bias, `nothing` for a layer without parameters and for integers, an error
for a shared array
=#

# %% test
function test_unit_setup()
	println("🧪 Unit Test: The Optimiser's State...")
	ps, _ = setup(Xoshiro(1), Sequential(Linear(4 => 3), tanh_activation, Linear(3 => 2)))
	state = setup(SGD(0.1; momentum = 0.9), ps)
	@assert keys(state) == keys(ps) && keys(state.layer_1) == (:weight, :bias) "The shape of the parameters"
	@assert state.layer_1.weight isa Leaf && size(state.layer_1.weight.state) == (3, 4) "A velocity of the weight's size"
	@assert state.layer_2 == NamedTuple() "A layer without parameters, nothing to keep"
	@assert setup(SGD(0.1), ps).layer_3.bias.state === nothing "Without momentum, no state"
	println("  ✓ A Leaf for each array")
	W = randn(Xoshiro(2), Float32, 2, 2)
	@assert setup(Adam(), (w = W, labels = [1, 2])).labels === nothing "Integers are not trained"
	@assert try setup(Adam(), (a = W, b = W)); false catch error; error isa ArgumentError end "A shared array is refused"
	println("  ✓ Integers left out, a shared array refused")
	println("✅ The optimiser's state works correctly!")
end

test_unit_setup()

# %% [markdown]
#=
### 🧪 Unit Test: `update!`

**What we're testing**: a step of every array of a network, in place; a gradient of `nothing`; a gradient of the
wrong size
**Why it matters**: this is the call Module 08's training loop makes after every batch
**Expected**: the arrays of `ps` changed, the same arrays; an array without a gradient, and its count, unchanged
=#

# %% test
function test_unit_update()
	println("🧪 Unit Test: update!...")
	ps = (a = Float32[1, 2], b = Float32[3 4; 5 6])
	a, b = ps.a, ps.b
	state = setup(SGD(0.1), ps)
	@assert update!(state, ps, (a = Float32[1, 1], b = Float32[1 0; 0 1])) === ps
	@assert ps.a === a && a ≈ Float32[0.9, 1.9] && b ≈ Float32[2.9 4; 5 5.9] "Every array, in place"
	println("  ✓ Every array, one step, in place")
	state = setup(Adam(0.01), ps)
	update!(state, ps, (a = Float32[1, 1], b = nothing))
	@assert state.a.state.t == 1 && state.b.state.t == 0 && b ≈ Float32[2.9 4; 5 5.9] "No gradient, no step, no count"
	println("  ✓ A gradient of nothing")
	@assert try update!(state, ps, (a = Float32[1, 1, 1], b = nothing)); false catch error; error isa DimensionMismatch end
	println("  ✓ A gradient of the wrong size refused")
	println("✅ update! works correctly!")
end

test_unit_update()

# %% [markdown]
#=
### The State Is a Value: Checkpoints

A long run is saved now and then, to resume after a failure. Its state is the weights *and* the optimiser's: the
velocity, the moments, and the counts of steps, restored together. Restore the moments without the counts and the
next step's correction is that of a first step; start from fresh moments and Adam starts its averages again.

TinyTorch writes `get_momentum_state` and `set_momentum_state` for this. Here the state is an ordinary Julia value,
a tree of named tuples and arrays: `deepcopy` makes a checkpoint in memory, and Julia's `Serialization` writes one to a
file (Module 08). The test resumes from a copy and from a fresh state, and compares both with the run that went on.
=#

# %% test
function test_unit_checkpoint()
	println("🧪 Unit Test: Resuming from a Checkpoint...")
	gradients = [randn(Xoshiro(3 + k), Float32, 3, 2) for k in 1:5]
	ps = (w = randn(Xoshiro(3), Float32, 3, 2),)
	state = setup(Adam(0.01), ps)
	for k in 1:3
		update!(state, ps, (w = gradients[k],))
	end
	saved_state, saved_ps = deepcopy(state), deepcopy(ps)
	for k in 4:5
		update!(state, ps, (w = gradients[k],))
	end
	resumed = deepcopy(saved_ps)
	for k in 4:5
		update!(saved_state, resumed, (w = gradients[k],))
	end
	@assert resumed.w == ps.w "Resumed from the copy, the same weights to the last bit"
	println("  ✓ Resumed, the same run")
	restarted, fresh = deepcopy(saved_ps), setup(Adam(0.01), saved_ps)
	for k in 4:5
		update!(fresh, restarted, (w = gradients[k],))
	end
	@assert restarted.w != ps.w "Fresh moments, another run"
	println("  ✓ Without the optimiser's state, another run")
	println("✅ Checkpoints work correctly!")
end

test_unit_checkpoint()

# %% [markdown]
#=
## 📊 Systems Analysis: The Memory, the Path and the Time of a Step

### The Memory of the Optimiser's State

Every number below is per parameter and counts the weight (4 bytes, `Float32`), its gradient (another 4) and the
optimiser's state, measured with `sizeof` on the arrays after a step.
=#

# %%
"""The bytes of the arrays in `x`, through leaves, tuples and named tuples."""
array_bytes(x::AbstractArray) = sizeof(x)
array_bytes(x::Union{Tuple, NamedTuple}) = sum(array_bytes, x; init = 0)
array_bytes(leaf::Leaf) = array_bytes(leaf.state)
array_bytes(x) = 0

function analyze_optimiser_memory()
	println("📊 Analysis: The Memory of the Optimiser's State...")
	rules = (("SGD", SGD(0.01)), ("SGD + momentum", SGD(0.01; momentum = 0.9)), ("Adam", Adam()), ("AdamW", AdamW()))
	println(rpad("Parameters", 12), join(lpad.(first.(rules), 16)))
	per_parameter = Dict{String, Int}()
	for n in (1_000, 10_000, 100_000)
		ps, grads = (w = randn(Xoshiro(21), Float32, n),), (w = randn(Xoshiro(22), Float32, n),)
		row = rpad(n, 12)
		for (name, rule) in rules
			state = setup(rule, ps)
			update!(state, ps, grads)
			bytes = array_bytes(ps) + array_bytes(grads) + array_bytes(state)
			per_parameter[name] = bytes ÷ n
			row *= lpad(string(round(bytes / 1000; digits = 1), " kB"), 16)
		end
		println(row)
	end
	println(rpad("per param", 12), join(lpad.(string.(getindex.(Ref(per_parameter), first.(rules)), " B"), 16)))
	billions = 7
	println("\nA model of $billions billion parameters, in Float32: weights ",
		4billions, " GB; with Adam's training state, ", per_parameter["Adam"] * billions, " GB")
end

analyze_optimiser_memory()

# %% [markdown]
#=
**What the measurement shows.** SGD holds 8 bytes per parameter, the weight and its gradient; momentum adds the
velocity, 12; Adam and AdamW add two moments, 16, four times the weights. The state grows with the parameters, not
with the batch: at 7 billion parameters it is 112 GB before a single activation is kept, more than one accelerator
of 80 GB holds. This is the 16 bytes per parameter of the textbook's 8.3.2.3, and why AdamW, which keeps the same two
moments, costs no more than Adam.

### The Path Through a Narrow Valley

The valley of the introduction, $\mathcal{L} = 50 w_1^2 + 0.5 w_2^2$, from $(1, 1)$, 50 steps of each rule. The
learning rates differ on purpose: SGD's is set by the steep axis, where its step multiplies $w_1$ by $1 - 100\eta$,
which diverges beyond $\eta = 0.02$; Adam's step is about $\eta$ whatever the curvature, so it can take a learning rate
that would throw SGD out of the valley.
=#

# %%
function analyze_convergence()
	println("📊 Analysis: The Path Through a Narrow Valley...")
	curvature = Float32[100, 1]
	loss(w) = sum(curvature .* w .^ 2) / 2
	rules = (("SGD", SGD(0.01)), ("SGD + momentum", SGD(0.01; momentum = 0.9)), ("Adam", Adam(0.1)),
		("AdamW", AdamW(0.1; weight_decay = 0.01)))
	println(rpad("Rule", 16), rpad("η", 6), join(lpad.(("step 0", "step 10", "step 25", "step 50"), 11)),
		lpad("|w₁|", 10), lpad("|w₂|", 10))
	for (name, rule) in rules
		w = Float32[1, 1]
		state = setup(rule, (; w))
		losses = [loss(w)]
		for _ in 1:50
			update!(state, (; w), (w = curvature .* w,))
			push!(losses, loss(w))
		end
		println(rpad(name, 16), rpad(rule.learning_rate, 6),
			join(lpad.(string.(round.(losses[[1, 11, 26, 51]]; sigdigits = 3)), 11)),
			lpad(round(abs(w[1]); sigdigits = 3), 10), lpad(round(abs(w[2]); sigdigits = 3), 10))
	end
end

analyze_convergence()

# %% [markdown]
#=
**What the measurement shows.** SGD's learning rate of 0.01 is exactly right for the steep axis, $1 - 100\eta = 0$,
which it solves in one step, and a hundred times too small for the gentle one: $|w_2| = 0.99^{50} = 0.605$, most of
the way still to go. Momentum multiplies the steady push along $w_2$ and brings it to 0.058, but it also carries
$w_1$ past the floor and back, so its loss at steps 10 and 25 is worse than SGD's. Adam moves both axes by about the
learning rate, despite curvatures a hundred times apart: $|w_1|$ and $|w_2|$ end equal, both nearer the minimum
than any SGD came. Its own momentum, $\beta_1$, carries it past the floor on the way, and its loss rises and falls
again before it settles. The decay of AdamW, a factor $1 - \eta\lambda = 0.999$ a step, changes little here: weight
decay is for generalisation, not for speed.

### The Time of a Step

A step reads each weight, its gradient and the state, and writes the weight and the state: a few operations for every
12 to 28 bytes moved. Ten million parameters, 40 MB an array: your `update!`, then Adam's step written as one loop
over the arrays, once with Julia's `sqrt` and once with `@fastmath`. *At memory speed* is the time the bytes alone
would take, at the speed this machine copies an array.
=#

# %%
"""The shortest of `n` timings of `f()`, in milliseconds."""
milliseconds(f; n = 7) = minimum(@elapsed(f()) for _ in 1:n) * 1000

"""Adam's step for `x` in one loop, the moments and the weight changed in place, nothing allocated; `root` takes the
square root."""
function fused_adam_step!(x, m, v, dx, t; root = sqrt, learning_rate = 0.001f0, β1 = 0.9f0, β2 = 0.999f0,
	epsilon = 1.0f-8)
	c1, c2 = 1 - β1^t, 1 - β2^t
	@inbounds @simd for i in eachindex(x, m, v, dx)
		m[i] = β1 * m[i] + (1 - β1) * dx[i]
		v[i] = β2 * v[i] + (1 - β2) * dx[i]^2
		x[i] -= learning_rate * (m[i] / c1) / (root(v[i] / c2) + epsilon)
	end
	return x
end

"""The square root without the check for a negative argument, which `@fastmath` drops."""
fast_sqrt(z) = @fastmath sqrt(z)

function analyze_step_cost()
	println("📊 Analysis: The Time of a Step...")
	n = 10_000_000
	x, dx = randn(Xoshiro(30), Float32, n), randn(Xoshiro(31), Float32, n)
	copied = similar(x)
	bandwidth = 8n / milliseconds(() -> copyto!(copied, x)) / 1e6
	println("This machine copies an array at ", round(bandwidth; digits = 1), " GB/s, reading and writing\n")
	steps = Any[]
	for (name, rule, moved) in (("SGD", SGD(0.01), 12), ("SGD + momentum", SGD(0.01; momentum = 0.9), 20),
		("Adam", Adam(), 28))
		ps, grads = (w = copy(x),), (w = dx,)
		state = setup(rule, ps)
		push!(steps, (name, () -> update!(state, ps, grads), moved))
	end
	w, m, v = copy(x), zeros(Float32, n), zeros(Float32, n)
	push!(steps, ("Adam, one loop", () -> fused_adam_step!(w, m, v, dx, 2), 28))
	push!(steps, ("Adam, one loop, fast", () -> fused_adam_step!(w, m, v, dx, 2; root = fast_sqrt), 28))
	foreach(step -> step[2](), steps)                       # compiled, and every array touched, before timing
	println(rpad("Step", 22), lpad("ms", 8), lpad("bytes moved", 14), lpad("at memory speed", 17), lpad("allocated", 13))
	for (name, step, moved) in steps
		time = milliseconds(step)
		allocated = @allocated step()
		println(rpad(name, 22), lpad(round(time; digits = 1), 8), lpad("$moved B/param", 14),
			lpad(string(round(moved * n / bandwidth / 1e6; digits = 1), " ms"), 17), lpad("$(allocated ÷ n) B/param", 13))
	end
end

analyze_step_cost()

# %% [markdown]
#=
**What the measurement shows.** *Bytes moved* is the least a step must read and write: for Adam, the weight, the
gradient and two moments read, the weight and the moments written, 28 bytes per parameter for about a dozen
operations. SGD has a multiplication and a subtraction to do per weight, and the bytes take the time: on the machine
this was written on it took about twice its memory speed, as `apply!` returns the step as a new array, 4 bytes per
parameter more to write and read. Your Adam took about six times its memory speed, and allocated 12 bytes per
parameter at every step, $\hat{\mathbf{m}}$, $\hat{\mathbf{v}}$ and the step, as much again as the moments.

The loop allocates nothing and passes over memory once, yet with Julia's `sqrt` it is no faster: the allocations were
not what cost. The square root was. Julia's `sqrt` checks its argument and throws a `DomainError` for a negative
number, and that check keeps the loop from the processor's vector instructions, which take 4 or 8 roots at a time.
`@fastmath` drops the check, $\hat{\mathbf{v}}$ is never negative, and the same loop ran about four times faster,
within one and a half times its memory speed. Your `apply!` can do the same: `@fastmath sqrt.(v̂)`.

On an accelerator, the textbook's case in 8.3.2.4, the arithmetic is cheap and the step is limited by memory: there
the *fused optimiser kernel*, one pass over the arrays for the whole step instead of one per operation, is what
saves the time. Optimisers.jl gets close to it in a library: its rules return the step as a lazy broadcast, which
`x .-= step` evaluates in one pass. Timings move from run to run: run the cell again to see how much.
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again, then a network trained with each optimiser: Module 03's layers, Module 04's loss, Module 06's
gradients, and this module's steps.
=#

# %% test
function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_sgd()
	test_unit_adam_moments()
	test_unit_adam()
	test_unit_adamw()
	test_unit_setup()
	test_unit_update()
	test_unit_checkpoint()
	println("Running integration scenarios...")
	x = randn(Xoshiro(40), Float32, 2, 64)
	y = sin.(x[1:1, :]) .+ 0.5f0 .* x[2:2, :] .^ 2
	model = Sequential(Linear(2 => 16, tanh_activation), Linear(16 => 1))
	for rule in (SGD(0.05; momentum = 0.9), Adam(0.01), AdamW(0.01))
		ps, st = setup(Xoshiro(41), model)
		loss_of(ps) = mse_loss(first(model(x, ps, st)), y)
		state = setup(rule, ps)
		before = loss_of(ps)
		for _ in 1:300
			update!(state, ps, gradient(loss_of, ps)[1])
		end
		after = loss_of(ps)
		@assert after < before / 10 "$(nameof(typeof(rule))): the loss falls tenfold, from $before to $after"
		println("  ✓ ", nameof(typeof(rule)), ": the loss from ", round(before; digits = 3), " to ",
			round(after; digits = 4), " in 300 steps")
	end
	println("🎉 ALL TESTS PASSED! Module 07 is complete.")
end

test_module()

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: The Memory of the Optimiser

**Scenario**: a model of 10 billion parameters in `Float32`, on accelerators of 80 GB.

**Question**: how much memory do the weights, gradients and state take with SGD, with momentum, and with Adam? What is
the largest model one accelerator holds with each, before any activation?

**Calculate**:
- SGD, 8 bytes per parameter: ______ GB
- SGD with momentum, 12: ______ GB
- Adam, 16: ______ GB

**Consider**: what would you give up to fit a model on fewer accelerators: momentum, Adam, `Float32`?

### Question 2: The Learning Rate and the Curvature

**Scenario**: the narrow valley of 📊 Systems Analysis, $\mathcal{L} = 50 w_1^2 + 0.5 w_2^2$.

**Question**: why does SGD diverge beyond $\eta = 0.02$, and Adam not even at $\eta = 0.1$?

**Consider**:
- SGD multiplies $w_1$ by $1 - 100\eta$ at each step: when is that larger than one in size?
- What does Adam's division do to a gradient a hundred times larger?
- When might one learning rate for all weights be what you want?

### Question 3: Resuming a Run

**Scenario**: a run of Adam is stopped at step 50,000 and resumed from a checkpoint.

**Question**: what must the checkpoint hold, and what goes wrong without each part?

**Consider**:
- The weights, the moments, the counts $t$: which can be rebuilt, which cannot?
- Moments restored with $t = 0$: what is $1 - \beta_2^t$ at the next step, and the step it gives?
- You resume with a learning rate ten times smaller: should the moments be kept?

### Question 4: Coupled and Decoupled Decay

**Scenario**: the test of AdamW, a weight of 2, a gradient of 1, $\lambda = 0.5$, $\beta_1 = \beta_2 = 0$.

**Question**: Adam stepped 0.1 and AdamW 0.2. Where did Adam's decay go?

**Consider**:
- With $\beta = 0$, $\hat{\mathbf{m}} = \mathbf{g}$ and $\hat{\mathbf{v}} = \mathbf{g}^2$: what is
  $\hat{\mathbf{m}}/\sqrt{\hat{\mathbf{v}}}$ for any gradient?
- With $\beta_2 = 0.999$ the decay is not lost, only rescaled: for which weights is it weakest?
- Which weights would you want decayed most?

### Question 5: The Cost of a Step

**Scenario**: your `update!` and the loop `fused_adam_step!` of 📊 Systems Analysis.

**Question**: the loop allocates nothing and passes over memory once, yet with Julia's `sqrt` it was no faster. What
set the time, and what would set it on an accelerator?

**Consider**:
- How many times does each pass over the arrays? What does each allocation cost besides its bytes?
- What does a check for a negative argument cost when the processor could take 8 roots at once?
- 28 bytes moved for about a dozen operations: on a chip with far more arithmetic than memory bandwidth, which limits?
- At 1.5 billion parameters, how much does your Adam allocate at every step?

After these, consider: what surprised you most? Which trade-offs did you meet, memory or speed of convergence,
simplicity or speed of a step?
=#

# %% [markdown]
#=
## ⭐ Aha Moment: Optimisers Move the Weights

**What you built:** the rules that turn gradients into steps, and the state each keeps for every weight.

**Why it matters:** a gradient says which way is downhill; an optimiser decides how far to go, and remembers where it
has been. Below, Module 06 gives the gradient of $(w - 3)^2$ and SGD walks $w$ from 5 towards 3, halving the
distance at each step.
=#

# %%
function demo_optimisers()
	println("🎯 AHA MOMENT: Optimisers Move the Weights")
	ps = (w = Float32[5],)
	state = setup(SGD(0.25), ps)
	loss_of(ps) = mse_loss(ps.w, Float32[3])
	for step in 1:5
		grads = gradient(loss_of, ps)[1]
		update!(state, ps, grads)
		println("Step $step: the gradient was ", grads.w[], ", w is now ", ps.w[])
	end
	println("✨ Each step against the gradient, w nearer the minimum at 3!")
end

demo_optimisers()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Optimisers

Congratulations! You have built the optimisers that make networks learn.

### Key Accomplishments
- SGD, with momentum and weight decay added to the gradient
- Adam, its two moving averages corrected for their start at zero, each array with its own count of steps
- AdamW, its weight decay decoupled from Adam's scaling
- `setup(rule, ps)` and `update!(state, ps, grads)`, the interface of Optimisers.jl, for a whole network
- All tests pass (`test_module()`), from steps worked out by hand to a network trained with each optimiser

### Systems Insights Discovered
- **Memory**: 8 bytes per parameter for SGD, 12 with momentum, 16 for Adam and AdamW, counting the weight, its
  gradient and the state; 112 GB at 7 billion parameters before any activation
- **Curvature**: SGD's learning rate is capped by the steepest direction; Adam's step is about the learning rate in
  every direction
- **Weight decay**: added to the gradient, Adam divides it away weight by weight; AdamW applies it to all alike
- **The time of a step**: SGD's time is in its bytes; Adam's square root, checked for a negative argument, kept it from
  the processor's vector instructions, and `@fastmath` brought one loop near memory speed. On an accelerator the
  step is limited by memory, 28 bytes per parameter, and a fused kernel passes over it once
- **The state is a value**: a checkpoint is a copy of the weights and of the optimiser's state, counts included

### Ready for Next Steps
Gradients, and steps from them. What is missing is the loop that runs them over a dataset, epoch after epoch.

**Next**: Module 08 brings training: the loop, learning-rate schedules, evaluation and checkpoints.
=#
