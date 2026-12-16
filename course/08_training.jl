# Module 08 of Spinther: Training.
# The source of notebooks/08_training.ipynb, src/training.jl and test/modules/08_training.jl, written from it by
# scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 08: Training

Welcome to Module 08! You are about to build the training loop: the code that runs data loaders, gradients and
optimisers, epoch after epoch, with learning-rate schedules, gradient clipping, evaluation and checkpoints.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 08: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: Tensors, activations, layers, losses, the data loader, autograd and optimisers (Modules 01 to 07).
**You'll Build**: A cosine learning-rate schedule; gradient clipping by global norm; a `Trainer` that holds a
network, its parameters and its optimiser, and trains it an epoch at a time, with gradient accumulation; evaluation;
and checkpoints that a run resumes from exactly.
**You'll Enable**: Every model of the modules to come is trained with this loop.

**Connection Map**:
```
DataLoader (Module 05) ┐
Autograd (Module 06)   ├→ Training → Convolutions (Module 09) and every model after
Optimisers (Module 07) ┘
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Write a cosine schedule, which lowers the learning rate smoothly over a run
2. Clip gradients by their global norm, which keeps one bad batch from throwing the weights far off
3. Accumulate the gradients of several batches into one step, weighted by their samples
4. Train and evaluate a network an epoch at a time, the training mode in its state
5. Save a run's state atomically and resume it bit for bit, and measure what accumulation and checkpoints cost
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/08_training.ipynb`.
**Building Side:** The same code is in the package, in `src/training.jl`.

```julia
using Spinther   # Trainer, train_epoch!, evaluate, CosineSchedule, clip_gradients, checkpoints, and Modules 01 to 07
```

**Why this matters:**
- **Learning:** the whole of a training run, from batches to a checkpoint on disk
- **Building:** `train_epoch!(trainer, loader)` trains every model of the course from here on
- **Comparison:** TinyTorch's `Trainer` follows PyTorch's loop, forward, `backward()`, `step()`, `zero_grad()`. Here it
  follows Lux, whose `Training.TrainState` holds the model, its parameters and states and the optimiser's state:
  the gradients are returned, not stored in the parameters, and the training mode is in the layers' state
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: Modules 03 (Layers), 04 (Losses), 05 (DataLoader), 06 (Autograd) and 07 (Optimisers).

**External Dependencies**: Julia's standard libraries `Serialization`, which writes a checkpoint to a file, and
`Random`.

**Spinther Dependencies**: `trainmode` and `testmode` of Module 03, the losses of Module 04, `numobs`,
`TensorDataset` and `DataLoader` of Module 05, `value_and_gradient` of Module 06, and the rules, `setup` and
`update!` of Module 07. All from the package, so that this module works whether or not you finished those.

**Dependency Flow**:
```
x, y (Module 05) → model (Module 03) → loss (Module 04) → gradient (Module 06) → update! (Module 07) → Trainer (Module 08)
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **7.7 Anatomy of a Training Step** (p. 346): one step of an MNIST classifier, from the forward pass to the update,
  traced through a framework.
- **8.1 From One Step to a Training Run** (p. 362): a run is one step repeated millions of times, so every byte and
  every millisecond of a step is multiplied.
- **8.3.2.6 Learning rate schedules** (p. 375): warmup and cosine decay, and the schedule's state, which a checkpoint
  must hold.
- **8.3.3.1 Activation memory requirements** (p. 376): the memory of the values the walk back needs, which grows with
  the batch.
- **8.4.5 Training state and checkpoints** (p. 388): what a checkpoint holds, the random-number state and the
  position in the data besides the weights and moments, and PaLM's loss spikes, which gradient clipping did not
  prevent (p. 390).
- **8.6.5.1 Gradient accumulation** (p. 409): micro-batches summed into one step, when that equals one large batch,
  and what breaks the equality.

In *Speech and Language Processing* (Jurafsky and Martin), draft of 2026-08-19,
[web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/):

- **4.10 Test sets and Cross-validation** (p. 115): training, development and test sets, and why a model is
  evaluated on data it did not learn from.
=#

# %%
using Spinther: Linear, Dropout, Sequential, relu, setup, trainmode, testmode
using Spinther: mse_loss, cross_entropy_loss, binary_cross_entropy_loss
using Spinther: numobs, TensorDataset, DataLoader, value_and_gradient, track
using Spinther: AbstractRule, SGD, Adam, AdamW, Leaf, update!
using Random, Serialization

# %% export
using Serialization: serialize, deserialize

export CosineSchedule, adjust!, map_gradients, gradient_arrays, clip_gradients
export Trainer, batch_gradients!, step!, train_epoch!, evaluate, save_checkpoint, load_checkpoint!

# %% [markdown]
#=
## 💡 Introduction: What Is Training?

Training is the loop that turns a network of random weights into one that solves a problem. Nothing mysterious
happens inside it: show the network examples, measure how wrong it was, and move its weights so that the next
prediction lands closer.

1. **Forward pass**: a batch goes through the network to its predictions
2. **Loss**: the predictions against the answers
3. **Gradient**: how each weight should move (Module 06)
4. **Update**: each weight moved by the optimiser (Module 07)
5. **Repeat**: batch after batch, epoch after epoch

A real run needs more than the loop: a **schedule** that starts with long steps and ends with short ones; **gradient
clipping**, which keeps one bad batch from throwing the weights off; **gradient accumulation**, a batch larger than
memory holds; **evaluation**, on data the network did not learn from; and **checkpoints**, to resume after a failure.

What this loop still leaves out, so that you know where the gap is when you read a production trainer:
- **No early stopping**: nothing ends a run whose evaluation loss has turned upwards
- **No best checkpoint**: the file is the latest state, not the best
- **No warmup**: the first step is taken at the full learning rate
- **One learning rate an epoch**: the schedule is read at each epoch, not at each step
- **No position in the data**: a checkpoint holds the generator of dropout, in the layers' state, but not that of a
  shuffled data loader, so a resumed run sees its batches in another order

Each is bookkeeping around the loop you are about to build, not a change to it.
=#

# %% [markdown]
#=
## 📐 Foundations: The Mathematics of the Loop

1. **The update**, with a learning rate $\eta_t$ that the schedule sets at each epoch:
   $$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta_t\, \mathbf{u}(\mathbf{g}_t, \mathbf{s}_t)$$

2. **The cosine schedule**, from $\eta_{\max}$ at epoch 0 to $\eta_{\min}$ at epoch $T$:
   $$\eta(t) = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\frac{\pi t}{T}\right)$$

3. **Clipping by the global norm**, the norm of all the gradients of all the arrays together:
   $$\|\mathbf{g}\| = \sqrt{\sum_{p} \|\mathbf{g}_p\|^2}, \qquad \mathbf{g}_p \leftarrow \mathbf{g}_p \cdot \min\left(1, \frac{c}{\|\mathbf{g}\|}\right)$$

4. **Gradient accumulation**, over $K$ batches of $n_1, \dots, n_K$ samples: each loss is a mean over its batch, so
   each gradient is weighted by its samples, and the sum divided by all of them,
   $$\mathbf{g} = \frac{1}{\sum_k n_k} \sum_{k=1}^K n_k\, \nabla_{\boldsymbol{\theta}} \bar{\mathcal{L}}_k$$
   the gradient of the mean loss over all $\sum_k n_k$ samples, as if they had been one batch.

### The Training Mode Is in the State

Dropout acts differently when training and when evaluating (Module 03), and the mode is in the layers' state:
`trainmode(st)` and `testmode(st)`. TinyTorch's trainer also needs `no_grad()` to stop recording during evaluation,
and `zero_grad()` to clear the gradients between steps. Here neither exists: evaluation runs on plain arrays, which
record nothing (Module 06), and `gradient` returns new gradients at each call.
=#

# %% [markdown]
#=
## 🏗️ Implementation: Building the Training Loop

Each part as before: explanation, code, test. First the schedule and clipping, then the `Trainer` and its loop.

### The Learning-Rate Schedule

A large learning rate early covers ground quickly; a small one late settles into a minimum without overshooting it.
Cosine annealing (Loshchilov and Hutter) goes from one to the other smoothly: flat at the start, steepest in the
middle, flat again at the end.

| Epoch | $\pi t / T$ | $\frac{1}{2}(1 + \cos)$ | $\eta$, from 0.1 to 0.01 |
|:---|:---:|:---:|:---:|
| $0$ | $0$ | $1.000$ | $0.1000$ |
| $T/4$ | $\pi/4$ | $0.854$ | $0.0868$ |
| $T/2$ | $\pi/2$ | $0.500$ | $0.0550$ |
| $3T/4$ | $3\pi/4$ | $0.146$ | $0.0232$ |
| $T$ | $\pi$ | $0.000$ | $0.0100$ |

A schedule is a value with a method that makes it callable, as a layer is: `schedule(epoch)` is the learning rate of
that epoch, counted from 0. After `total_epochs`, it stays at the minimum.
=#

# %% export
"""
    CosineSchedule(; max_lr = 0.1, min_lr = 0.01, total_epochs = 100)

A learning rate that falls from `max_lr` at epoch 0 to `min_lr` at epoch `total_epochs` along half a cosine, and stays
at `min_lr` after: `schedule(epoch)` is the learning rate of an epoch.
"""
struct CosineSchedule
	max_lr::Float64
	min_lr::Float64
	total_epochs::Int
	function CosineSchedule(; max_lr::Real = 0.1, min_lr::Real = 0.01, total_epochs::Integer = 100)
		0 <= min_lr <= max_lr && isfinite(max_lr) || throw(ArgumentError(
			"The learning rates must be finite, with 0 ≤ min_lr ≤ max_lr, not min_lr = $min_lr and max_lr = $max_lr"))
		total_epochs >= 1 || throw(ArgumentError("total_epochs must be at least 1, not $total_epochs"))
		return new(max_lr, min_lr, total_epochs)
	end
end

"""
    (schedule::CosineSchedule)(epoch)

The learning rate of the epoch `epoch`, counted from 0.

TODO: Compute the cosine schedule's learning rate.

APPROACH:
1. From `total_epochs` on, return `min_lr`
2. The factor `(1 + cos(π * epoch / total_epochs)) / 2`, from 1 down to 0
3. Return `min_lr + (max_lr - min_lr) * factor`

EXAMPLE:
```julia
julia> schedule = CosineSchedule(max_lr = 0.1, min_lr = 0.01, total_epochs = 100);

julia> schedule(0), schedule(50), schedule(100)
(0.1, 0.055, 0.01)
```
"""
function (schedule::CosineSchedule)(epoch::Integer)
	# BEGIN SOLUTION
	epoch >= schedule.total_epochs && return schedule.min_lr
	factor = (1 + cos(π * epoch / schedule.total_epochs)) / 2
	return schedule.min_lr + (schedule.max_lr - schedule.min_lr) * factor
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: The Cosine Schedule

**What we're testing**: the learning rate at the start, a quarter, the middle and the end, and after the end
**Why it matters**: a schedule that jumps or never reaches its minimum unsettles the end of a run
**Expected**: the values of the table, falling all the way
=#

# %% test
using Random: Xoshiro

function test_unit_cosine_schedule()
	println("🧪 Unit Test: The Cosine Schedule...")
	schedule = CosineSchedule(max_lr = 0.1, min_lr = 0.01, total_epochs = 100)
	@assert schedule(0) ≈ 0.1 && schedule(100) ≈ 0.01 && schedule(150) ≈ 0.01 "From max_lr to min_lr, and staying there"
	@assert schedule(50) ≈ 0.055 && isapprox(schedule(25), 0.0868; atol = 1.0e-4) "The middle, and a quarter"
	@assert all(schedule(t) > schedule(t + 1) for t in 0:99) "Falling at every epoch"
	println("  ✓ The values of the table")
	@assert try CosineSchedule(max_lr = 0.01, min_lr = 0.1); false catch error; error isa ArgumentError end
	println("  ✓ A minimum above the maximum refused")
	println("✅ The cosine schedule works correctly!")
end

test_unit_cosine_schedule()

# %% [markdown]
#=
### Changing a Rule's Learning Rate

The schedule's learning rate goes into the optimiser's rules, which Module 07 made immutable: `adjust!` puts a rule
with the new learning rate in each `Leaf`, its state kept. (Optimisers.jl has an `adjust!` too.)
=#

# %% export
"""The rule `rule` with the learning rate `learning_rate`, its other hyperparameters unchanged."""
with_learning_rate(rule::SGD, learning_rate) =
	SGD(learning_rate; momentum = rule.momentum, weight_decay = rule.weight_decay)
with_learning_rate(rule::Adam, learning_rate) =
	Adam(learning_rate; betas = rule.betas, epsilon = rule.epsilon, weight_decay = rule.weight_decay)
with_learning_rate(rule::AdamW, learning_rate) =
	AdamW(learning_rate; betas = rule.betas, epsilon = rule.epsilon, weight_decay = rule.weight_decay)

"""
    adjust!(state, learning_rate)

Sets the learning rate of every rule of the optimiser's state `state`, which `setup` made; the state of each array is
kept. Returns `state`.
"""
function adjust!(state, learning_rate)
	adjust_leaf!(state, learning_rate)
	return state
end

adjust_leaf!(leaf::Leaf, learning_rate) = (leaf.rule = with_learning_rate(leaf.rule, learning_rate); nothing)
adjust_leaf!(x::Union{Tuple, NamedTuple}, learning_rate) = foreach(value -> adjust_leaf!(value, learning_rate), x)
adjust_leaf!(x, learning_rate) = nothing

# %% [markdown]
#=
### Gradients as Trees

The gradients of a network have the shape of its parameters: named tuples of arrays, with `nothing` where there is
no gradient. Two helpers walk them. `map_gradients(f, trees...)` applies `f` to the arrays of one or more trees of
the same shape and returns a new tree; `gradient_arrays(tree)` lists the arrays.

The trainer never changes a gradient in place: the gradients `gradient` returns may share an array. Module 06's walk
gives the rule's Δ itself to a leaf, and the rule of `add` gives the same Δ to both its arguments when their sizes
match. Scaling one in place would scale the other with it.
=#

# %% export
"""
    map_gradients(f, tree, trees...)

A new tree of the shape of `tree`, through tuples and named tuples, with `f(x, ys...)` for each array `x` of `tree`
and the arrays `ys` in the same place of `trees`; `nothing` where `tree` has `nothing`.
"""
map_gradients(f, x::AbstractArray, ys...) = f(x, ys...)
map_gradients(f, x::Union{Tuple, NamedTuple}, ys...) = map((values...) -> map_gradients(f, values...), x, ys...)
map_gradients(f, ::Nothing, ys...) = nothing

"""
    gradient_arrays(tree)

The arrays of `tree`, through tuples and named tuples, `nothing` left out.
"""
gradient_arrays(tree) = collect_gradient_arrays!(AbstractArray[], tree)

collect_gradient_arrays!(arrays, x::AbstractArray) = push!(arrays, x)
collect_gradient_arrays!(arrays, x::Union{Tuple, NamedTuple}) =
	(foreach(value -> collect_gradient_arrays!(arrays, value), x); arrays)
collect_gradient_arrays!(arrays, x) = arrays

# %% [markdown]
#=
### Gradient Clipping

Through many layers the gradient can grow without bound: a single step then throws the weights where the loss is
flat or huge, and the run does not recover. Clipping caps the size of the step's gradient.

Clipping each element separately would change the gradient's direction. Clipping by the **global norm** scales every
array of the network by the same factor, so the direction is kept and only the length is capped:

| Array | Gradient | Its norm | Clipped to a global norm of 1 | Ratio kept |
|:---|:---|:---|:---|:---|
| **Weight** | $[100, 200]$ | $223.61$ | $[0.436, 0.873]$ | $0.873 / 0.436 = 2$ |
| **Bias** | $[50]$ | $50$ | $[0.218]$ | $0.218 / 0.436 = 0.5$ |
| **Global** | | $229.13$ | | $1$ |

The squares are summed in `Float64`: a `Float32` gradient of $10^{20}$ has a square beyond `Float32`'s range, and a
global norm of `Inf` would clip every gradient to zero.
=#

# %% export
"""
    clip_gradients(grads, max_norm)

The gradients `grads`, a tree of arrays, scaled so that their global norm, the square root of the sum of the squares
of all their elements, is at most `max_norm`, and that norm before clipping. `grads` itself is returned if its norm is
within `max_norm`; it is never changed.

TODO: Compute the global norm and scale the gradients down to `max_norm`.

APPROACH:
1. The norm: `sqrt` of the sum over `gradient_arrays(grads)` of `sum(x -> Float64(x)^2, g)` (`init = 0.0` for none)
2. If it is at most `max_norm`, return `grads` and the norm
3. Else the factor `Float32(max_norm / norm)`: return `map_gradients(g -> g .* factor, grads)` and the norm

EXAMPLE:
```julia
julia> clipped, norm = clip_gradients((a = Float32[3, 4],), 1.0);

julia> clipped.a, norm
(Float32[0.6, 0.8], 5.0)
```

HINT: A `Float32` factor keeps `Float32` gradients `Float32`.
"""
function clip_gradients(grads, max_norm::Real)
	isfinite(max_norm) && max_norm >= 0 || throw(ArgumentError(
		"max_norm must be finite and at least zero, not $max_norm\n" *
		"  🔧 A common value is 1.0"))
	# BEGIN SOLUTION
	norm = sqrt(sum(g -> sum(x -> Float64(x)^2, g), gradient_arrays(grads); init = 0.0))
	norm <= max_norm && return grads, norm
	factor = Float32(max_norm / norm)
	return map_gradients(g -> g .* factor, grads), norm
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Gradient Clipping

**What we're testing**: the global norm through a nested tree, the clipped norm, the ratios kept, a small gradient
left alone
**Why it matters**: clipping is the safeguard of most large runs
**Expected**: a norm of $\sqrt{5^2 + 10^2} = 11.18$ clipped to 1, the input unchanged
=#

# %% test
function test_unit_clip_gradients()
	println("🧪 Unit Test: Gradient Clipping...")
	grads = (a = Float32[3, 4], layer = (b = Float32[6, 8], c = nothing))
	clipped, norm = clip_gradients(grads, 1.0)
	@assert norm ≈ sqrt(125) "The global norm through the tree"
	@assert sqrt(sum(abs2, clipped.a) + sum(abs2, clipped.layer.b)) ≈ 1 "Clipped to 1"
	@assert clipped.a ≈ grads.a ./ Float32(sqrt(125)) && clipped.layer.c === nothing "Every array by the same factor"
	@assert grads.a == Float32[3, 4] && eltype(clipped.a) == Float32 "The input unchanged; Float32 kept"
	println("  ✓ Clipped to the norm, the direction kept")
	small = (a = Float32[0.1, 0.2],)
	@assert first(clip_gradients(small, 1.0)) === small "A small gradient is returned as it is"
	_, huge = clip_gradients((a = Float32[1.0f20, 1.0f20],), 1.0)
	@assert isfinite(huge) "Squares summed in Float64: no overflow"
	println("  ✓ Small gradients left alone; no overflow")
	println("✅ Gradient clipping works correctly!")
end

test_unit_clip_gradients()

# %% [markdown]
#=
### The Trainer: What a Run Holds

A `Trainer` holds everything a run changes and everything it needs, as Lux's `Training.TrainState` does:

| Field | What it is | Set by |
|:---|:---|:---|
| `model` | the network's description (Module 03) | the constructor |
| `ps`, `st` | its parameters and its state, the training mode and dropout's generator in `st` | `setup(rng, model)` |
| `optimiser_state` | the rule and its state for each array (Module 07) | `setup(rule, ps)` |
| `loss` | a function `loss(ŷ, y)` of Module 04 | the constructor |
| `schedule`, `clip_norm` | a schedule or `nothing`; a maximum norm or `nothing` | keywords |
| `epoch`, `step` | the epochs done, the optimiser's steps taken | the loop |
| `history` | the training loss of each epoch, the evaluation losses, the learning rates | the loop |

It is mutable: the loop replaces `st` at each batch, as dropout's generator advances, and `ps` and the optimiser's
state when a checkpoint is loaded.
=#

# %% export
"""
    Trainer(model, ps, st, rule, loss; schedule = nothing, clip_norm = nothing)

A training run of `model`, whose parameters and state are `ps` and `st`, with the optimiser `rule` and the loss
`loss(ŷ, y)`; `schedule(epoch)` sets the learning rate of each epoch, and `clip_norm` caps the global norm of each
step's gradient.
"""
mutable struct Trainer{M, L}
	model::M
	ps::Any
	st::Any
	optimiser_state::Any
	loss::L
	schedule::Any
	clip_norm::Union{Nothing, Float64}
	epoch::Int
	step::Int
	history::@NamedTuple{train_loss::Vector{Float64}, eval_loss::Vector{Float64}, learning_rates::Vector{Float64}}
end

function Trainer(model, ps, st, rule::AbstractRule, loss; schedule = nothing, clip_norm = nothing)
	clip_norm === nothing || (isfinite(clip_norm) && clip_norm > 0) || throw(ArgumentError(
		"clip_norm must be finite and positive, or nothing, not $clip_norm"))
	history = (train_loss = Float64[], eval_loss = Float64[], learning_rates = Float64[])
	return Trainer(model, ps, st, setup(rule, ps), loss, schedule,
		clip_norm === nothing ? nothing : Float64(clip_norm), 0, 0, history)
end

Base.show(io::IO, trainer::Trainer) =
	print(io, "Trainer: ", nameof(trainer.loss), ", epoch ", trainer.epoch, ", step ", trainer.step)

# %% [markdown]
#=
### The Gradient of a Batch

`batch_gradients!` runs one batch forward and back. The loss of a batch is its mean over the samples; to weigh
batches of different sizes rightly, it returns the *sum*: the mean times the number of samples $n$, and the
gradients times $n$ too. The step will divide by all the samples it gathered.

The model returns its new state with its output, `ŷ, st = model(x, ps, st)`: dropout's generator has moved on. Inside
the function that `value_and_gradient` differentiates, the new state is kept in a `Ref`, a box, and stored in the
trainer afterwards; without it, every batch would draw the same dropout mask.
=#

# %% export
"""
    batch_gradients!(trainer, x, y)

The forward and backward pass of one batch, inputs `x` and targets `y`: the loss summed over the batch's samples, the
batch's mean loss times their number `n`, and the gradients with respect to `trainer.ps` times `n`. The model's new
state is stored in `trainer.st`.

TODO: Differentiate the loss of the batch and return the sums.

APPROACH:
1. `n = numobs(x)`, the batch's samples, along its last dimension
2. `new_state = Ref{Any}(trainer.st)`, and a function `loss_of(ps)` that runs `ŷ, new_state[] =
   trainer.model(x, ps, trainer.st)` and returns `trainer.loss(ŷ, y)`
3. `loss, (grads,) = value_and_gradient(loss_of, trainer.ps)`
4. `trainer.st = new_state[]`
5. Return `n * Float64(loss)` and `map_gradients(g -> n .* g, grads)`

EXAMPLE:
```julia
julia> loss_sum, grads = batch_gradients!(trainer, x, y);   # a batch of 32: 32 times its mean loss
```
"""
function batch_gradients!(trainer::Trainer, x, y)
	numobs(x) > 0 || throw(ArgumentError("A batch must have at least one sample"))
	# BEGIN SOLUTION
	n = numobs(x)
	new_state = Ref{Any}(trainer.st)
	function loss_of(ps)
		ŷ, new_state[] = trainer.model(x, ps, trainer.st)
		return trainer.loss(ŷ, y)
	end
	loss, (grads,) = value_and_gradient(loss_of, trainer.ps)
	trainer.st = new_state[]
	return n * Float64(loss), map_gradients(g -> n .* g, grads)
	# END SOLUTION
end

# %% [markdown]
#=
### The Step

`step!` takes the gradients gathered over `samples` samples: it divides them by `samples`, to the gradient of the
mean loss, clips them if the trainer has a `clip_norm`, and moves the weights with Module 07's `update!`. The
division comes before the clipping, so that the threshold does not depend on how the samples were split into batches.
=#

# %% export
"""
    step!(trainer, grads, samples)

One step of the optimiser from the gradients `grads`, summed over `samples` samples: their mean, clipped to
`trainer.clip_norm` if it is set, moves `trainer.ps` with `update!`, and the step is counted. Returns `trainer`.

TODO: Divide, clip, update, count.

APPROACH:
1. `mean = map_gradients(g -> g ./ samples, grads)`
2. If `trainer.clip_norm !== nothing`: `mean = first(clip_gradients(mean, trainer.clip_norm))`
3. `update!(trainer.optimiser_state, trainer.ps, mean)`
4. `trainer.step += 1`
"""
function step!(trainer::Trainer, grads, samples::Integer)
	samples > 0 || throw(ArgumentError("A step needs at least one sample, not $samples"))
	# BEGIN SOLUTION
	mean = map_gradients(g -> g ./ samples, grads)
	if trainer.clip_norm !== nothing
		mean = first(clip_gradients(mean, trainer.clip_norm))
	end
	update!(trainer.optimiser_state, trainer.ps, mean)
	trainer.step += 1
	# END SOLUTION
	return trainer
end

# %% [markdown]
#=
### 🧪 Unit Test: A Batch and a Step

**What we're testing**: the sums of one batch, worked out by hand; a step from them, plain and clipped
**Why it matters**: the unit every epoch is made of
**Expected**: a layer $\hat{y} = [1\;1]\,x$ on two samples, $x = (1, 2)$ and $(0.5, 1)$, with targets 2 and 1: errors
1 and 0.5, a mean squared error of 0.625, so a sum of 1.25; the weight's gradient summed,
$2 \times (1 \times [1\;2] + 0.5 \times [0.5\;1]) = [2.5\;5]$, and the bias's, $2 \times 1.5 = 3$
=#

# %% test
"""A trainer of the layer ŷ = [1 1] x + 0, with SGD(0.1) and the mean squared error, for the tests."""
line_trainer(; kwargs...) =
	Trainer(Linear(2 => 1), (weight = Float32[1 1], bias = Float32[0]), NamedTuple(), SGD(0.1), mse_loss; kwargs...)

function test_unit_batch_and_step()
	println("🧪 Unit Test: A Batch and a Step...")
	x, y = Float32[1 0.5; 2 1], Float32[2 1]
	trainer = line_trainer()
	loss, grads = batch_gradients!(trainer, x, y)
	@assert loss ≈ 1.25 "Two samples times their mean loss, 0.625"
	@assert grads.weight ≈ Float32[2.5 5] && grads.bias ≈ Float32[3] "The gradients, summed over the samples"
	@assert trainer.ps.weight == Float32[1 1] "A batch moves nothing"
	println("  ✓ The sums of a batch")
	step!(trainer, grads, 2)
	@assert trainer.ps.weight ≈ Float32[0.875 0.75] && trainer.ps.bias ≈ Float32[-0.15] && trainer.step == 1 "w - 0.1 × the mean"
	println("  ✓ A step from their mean")
	clipped = line_trainer(clip_norm = 1)
	step!(clipped, grads, 2)
	moved = sqrt(sum(abs2, clipped.ps.weight .- Float32[1 1]) + sum(abs2, clipped.ps.bias))
	@assert moved ≈ 0.1 "Clipped to a norm of 1, the step is the learning rate long"
	println("  ✓ A clipped step")
	println("✅ A batch and a step work correctly!")
end

test_unit_batch_and_step()

# %% [markdown]
#=
### An Epoch, With Gradient Accumulation

`train_epoch!` goes through the data once. With `accumulation_steps = K`, it gathers the gradients of $K$ batches
before each step: the memory of one batch, the step of $K$.

| Phase | What happens |
|:---|:---|
| **The start** | the state in training mode; the schedule's learning rate for this epoch, put in the rules and recorded |
| **Each batch** | `batch_gradients!`; its loss and samples added to the epoch's, its gradients and samples to the window's |
| **After $K$ batches** | `step!` with the window's gradients and samples, and a new window |
| **The end** | a step for a last, shorter window, so that no gradient is lost or carried into the next epoch; the epoch's mean loss recorded, the epoch counted |

A batch counter says *when* to step; a sample counter says *by how much to divide*, right for a last batch that is
smaller than the others.
=#

# %% export
"""
    train_epoch!(trainer, loader; accumulation_steps = 1)

One epoch of training over `loader`, which gives batches `(x, y)`, a step every `accumulation_steps` batches and one
for any batches left at the end: the epoch's mean loss over its samples, which is also recorded.

TODO: Write the loop of an epoch.

APPROACH:
1. `trainer.st = trainmode(trainer.st)`
2. With a schedule: `learning_rate = trainer.schedule(trainer.epoch)`, `adjust!(trainer.optimiser_state,
   learning_rate)`, and `push!` it to `trainer.history.learning_rates`
3. For each `(x, y)` in `loader`: `loss, grads = batch_gradients!(trainer, x, y)`; add `loss` and `numobs(x)` to the
   epoch's totals; add `grads` to the window, `window === nothing ? grads : map_gradients(+, window, grads)`, and
   `numobs(x)` and 1 to its samples and batches; after `accumulation_steps` batches, `step!` and an empty window
4. After the loop, `step!` for a window that is not empty
5. The mean, `total_loss / total_samples`, pushed to `trainer.history.train_loss`; `trainer.epoch += 1`; return it

HINT: `window, window_samples, pending = nothing, 0, 0` starts and empties a window in one line.
"""
function train_epoch!(trainer::Trainer, loader; accumulation_steps::Integer = 1)
	accumulation_steps >= 1 || throw(ArgumentError("accumulation_steps must be at least 1, not $accumulation_steps"))
	# BEGIN SOLUTION
	trainer.st = trainmode(trainer.st)
	if trainer.schedule !== nothing
		learning_rate = trainer.schedule(trainer.epoch)
		adjust!(trainer.optimiser_state, learning_rate)
		push!(trainer.history.learning_rates, learning_rate)
	end
	total_loss, total_samples = 0.0, 0
	window, window_samples, pending = nothing, 0, 0
	for (x, y) in loader
		loss, grads = batch_gradients!(trainer, x, y)
		total_loss += loss
		total_samples += numobs(x)
		window = window === nothing ? grads : map_gradients(+, window, grads)
		window_samples += numobs(x)
		pending += 1
		if pending == accumulation_steps
			step!(trainer, window, window_samples)
			window, window_samples, pending = nothing, 0, 0
		end
	end
	pending > 0 && step!(trainer, window, window_samples)
	mean_loss = total_loss / max(total_samples, 1)
	push!(trainer.history.train_loss, mean_loss)
	trainer.epoch += 1
	return mean_loss
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: An Epoch

**What we're testing**: the count of epochs and steps, the history, the schedule; a last window shorter than the
others; accumulation against one large batch
**Why it matters**: accumulation is only worth having if it is the large batch, exactly
**Expected**: TinyTorch's test of a short window: $w = 1$, one sample $x = 1$ with target 0 and 4 batches a step,
the step must divide by 1, not 4, so $w = 1 - 0.1 \times 2 = 0.8$; and eight samples in batches of 2, 4 a step, or
of 3, 3 and 2, 3 a step, move the weights as one batch of 8
=#

# %% test
function test_unit_train_epoch()
	println("🧪 Unit Test: An Epoch...")
	x, y = Float32[1 0.5; 2 1], Float32[2 1]
	trainer = line_trainer(schedule = CosineSchedule(max_lr = 0.1, min_lr = 0.01, total_epochs = 10))
	loss = train_epoch!(trainer, [(x[:, 1:1], y[:, 1:1]), (x[:, 2:2], y[:, 2:2])]; accumulation_steps = 2)
	@assert loss ≈ 0.625 && trainer.history.train_loss == [loss] "The mean loss over the samples, recorded"
	@assert trainer.epoch == 1 && trainer.step == 1 "One epoch, one step for its two batches"
	@assert trainer.history.learning_rates == [0.1] && trainer.optimiser_state.weight.rule.learning_rate == 0.1f0
	train_epoch!(trainer, [(x[:, 1:1], y[:, 1:1]), (x[:, 2:2], y[:, 2:2])])
	@assert trainer.step == 3 "A step for each batch without accumulation"
	@assert trainer.history.learning_rates[2] ≈ CosineSchedule(max_lr = 0.1, min_lr = 0.01, total_epochs = 10)(1)
	println("  ✓ Epochs, steps, history and schedule")
	tail = Trainer(Linear(1 => 1), (weight = Float32[1;;], bias = Float32[0]), NamedTuple(), SGD(0.1), mse_loss)
	tail_loss = train_epoch!(tail, [(Float32[1;;], Float32[0;;])]; accumulation_steps = 4)
	@assert tail.ps.weight ≈ Float32[0.8;;] && tail_loss ≈ 1 && tail.step == 1 "A window of one sample divides by one"
	println("  ✓ A short last window")
	inputs, targets = randn(Xoshiro(1), Float32, 2, 8), randn(Xoshiro(2), Float32, 1, 8)
	large = line_trainer()
	train_epoch!(large, [(inputs, targets)])
	for (sizes, steps) in (([2, 2, 2, 2], 4), ([3, 3, 2], 3))
		ends = cumsum(sizes)
		batches = [(inputs[:, e - s + 1:e], targets[:, e - s + 1:e]) for (s, e) in zip(sizes, ends)]
		accumulated = line_trainer()
		train_epoch!(accumulated, batches; accumulation_steps = steps)
		@assert accumulated.step == 1 && accumulated.ps.weight ≈ large.ps.weight && accumulated.ps.bias ≈ large.ps.bias "Batches of $sizes, one step"
	end
	println("  ✓ Accumulated batches step as one large batch")
	println("✅ An epoch works correctly!")
end

test_unit_train_epoch()

# %% [markdown]
#=
### Evaluation

`evaluate` measures the network on data it does not learn from: the forward pass only, on plain arrays, which record
nothing; no step; and the state in test mode, so dropout passes everything through. It takes a test-mode copy of the
state and leaves the trainer's alone: there is nothing to switch back.

| | `train_epoch!` | `evaluate` |
|:---|:---|:---|
| **The state** | `trainmode`: dropout drops | `testmode`: dropout passes everything |
| **Recording** | the parameters tracked by `value_and_gradient` | plain arrays: nothing recorded |
| **The weights** | moved at each step | unchanged |
| **Measured** | the training loss | the loss, and the accuracy of a classifier |

The accuracy depends on the loss: for `cross_entropy_loss`, the class of the largest logit of each sample against its
label; for `binary_cross_entropy_loss`, each probability at least 0.5 against each target at least 0.5; for any other
loss there is none, `nothing`.
=#

# %% export
"""
    evaluate(trainer, loader)

The model's mean loss over the samples of `loader`, in test mode and without a step, which is also recorded, and its
accuracy: the fraction of right classes for `cross_entropy_loss`, of right labels for `binary_cross_entropy_loss`,
else `nothing`.

TODO: Measure the loss and the accuracy, in test mode.

APPROACH:
1. `st = testmode(trainer.st)`, kept apart from the trainer's
2. For each `(x, y)`: `ŷ, _ = trainer.model(x, trainer.ps, st)`; add `numobs(x) * trainer.loss(ŷ, y)` and
   `numobs(x)` to the totals
3. If `trainer.loss === cross_entropy_loss`: count `map(argmax, eachcol(ŷ)) .== y`, and `length(y)` to the total;
   if `binary_cross_entropy_loss`: count `(ŷ .>= 0.5) .== (y .>= 0.5)`, and `length(ŷ)`
4. Push the mean loss to `trainer.history.eval_loss`; return it, and `correct / total`, or `nothing` if there was
   nothing to count
"""
function evaluate(trainer::Trainer, loader)
	# BEGIN SOLUTION
	st = testmode(trainer.st)
	total_loss, total_samples, correct, total = 0.0, 0, 0, 0
	for (x, y) in loader
		ŷ, _ = trainer.model(x, trainer.ps, st)
		total_loss += numobs(x) * Float64(trainer.loss(ŷ, y))
		total_samples += numobs(x)
		if trainer.loss === cross_entropy_loss
			correct += count(map(argmax, eachcol(ŷ)) .== y)
			total += length(y)
		elseif trainer.loss === binary_cross_entropy_loss
			correct += count((ŷ .>= 0.5) .== (y .>= 0.5))
			total += length(ŷ)
		end
	end
	mean_loss = total_loss / max(total_samples, 1)
	push!(trainer.history.eval_loss, mean_loss)
	return mean_loss, total > 0 ? correct / total : nothing
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Evaluation

**What we're testing**: the loss and the accuracy, the weights and the trainer's state untouched, dropout off
**Why it matters**: an evaluation that trains, or that drops units, measures the wrong network
**Expected**: logits that pick classes 1 and 2 against labels 1 and 3, an accuracy of 0.5; the same result twice
through a dropout layer; no accuracy for a regression
=#

# %% test
function test_unit_evaluate()
	println("🧪 Unit Test: Evaluation...")
	classifier = Trainer(Linear(2 => 3), (weight = Float32[1 0; 0 1; 0 0], bias = zeros(Float32, 3)), NamedTuple(),
		SGD(0.1), cross_entropy_loss)
	loss, accuracy = evaluate(classifier, [(Float32[1 0; 0 1], [1, 3])])
	@assert accuracy == 0.5 && classifier.history.eval_loss == [loss] "Classes 1 and 2 against labels 1 and 3"
	@assert classifier.ps.weight == Float32[1 0; 0 1; 0 0] && classifier.step == 0 "Nothing moved"
	println("  ✓ Loss and accuracy")
	model = Sequential(Linear(4 => 8, relu), Dropout(0.5), Linear(8 => 1))
	ps, st = setup(Xoshiro(3), model)
	trainer = Trainer(model, ps, st, SGD(0.1), mse_loss)
	data = [(randn(Xoshiro(4), Float32, 4, 16), randn(Xoshiro(5), Float32, 1, 16))]
	first_loss, accuracy = evaluate(trainer, data)
	@assert evaluate(trainer, data)[1] == first_loss && accuracy === nothing "Dropout off: the same loss twice; no accuracy"
	@assert trainer.st === st "The trainer's state left alone"
	println("  ✓ Test mode, and no accuracy for a regression")
	println("✅ Evaluation works correctly!")
end

test_unit_evaluate()

# %% [markdown]
#=
### Checkpoints: Saving a Run

A checkpoint is everything a run needs to go on as if it had not stopped:

| Field | What it holds | Without it |
|:---|:---|:---|
| `ps` | the weights | the run starts again |
| `st` | the layers' state, dropout's generator among it | other dropout masks |
| `optimiser_state` | the velocities or moments, the counts of steps, the rules | Module 07's checkpoint test: another run |
| `schedule`, `clip_norm` | how the learning rate falls, the cap on the gradient | another schedule |
| `epoch`, `step`, `history` | where the run is, and its curves | the schedule restarts at epoch 0 |

The model's description and the loss are code, not state: the program that resumes makes them again.

Julia's `Serialization` writes any value to a file, `serialize(io, value)`, and reads it back, `deserialize(io)`.
Its files are for the same version of Julia and of the packages, which suits a checkpoint; a model shared with others
is saved in a stable format instead, such as JLD2's. And as reading a file can make values of any type, read only
checkpoints you made.

**Writing atomically.** A run is killed most often while it writes: the machine is reclaimed, the disk fills. Writing
over the old checkpoint would leave half a file where a good one was. Write to a temporary file beside it instead, and
rename it onto the checkpoint only when it is complete: `mv(temporary, path; force = true)` renames, which the file
system does in one go, so `path` is always the old checkpoint or the new one. If the write fails, remove the
temporary file and let the error go on.
=#

# %% export
"""
    save_checkpoint(path, trainer)

Writes the state of the run `trainer` to the file `path` with `Serialization`, atomically: a temporary file beside it,
renamed onto `path` once complete, so that `path` is never half written. Returns `path`.

TODO: Write the checkpoint to a temporary file, then rename it.

APPROACH:
1. The checkpoint: the named tuple of `ps`, `st`, `optimiser_state`, `schedule`, `clip_norm`, `epoch`, `step` and
   `history` of `trainer`
2. Make the folder of `path` if it has one: `isempty(dirname(path)) || mkpath(dirname(path))`
3. `temporary = path * ".tmp"`; in a `try`: `open(io -> serialize(io, checkpoint), temporary, "w")`, then
   `mv(temporary, path; force = true)`
4. In its `catch`: `rm(temporary; force = true)` and `rethrow()`

HINT: `(; trainer.ps, trainer.st)` makes the named tuple `(ps = trainer.ps, st = trainer.st)`.
"""
function save_checkpoint(path::AbstractString, trainer::Trainer)
	# BEGIN SOLUTION
	checkpoint = (; trainer.ps, trainer.st, trainer.optimiser_state, trainer.schedule, trainer.clip_norm,
		trainer.epoch, trainer.step, trainer.history)
	isempty(dirname(path)) || mkpath(dirname(path))
	temporary = path * ".tmp"
	try
		open(io -> serialize(io, checkpoint), temporary, "w")
		mv(temporary, path; force = true)
	catch
		rm(temporary; force = true)
		rethrow()
	end
	# END SOLUTION
	return path
end

"""
    load_checkpoint!(trainer, path)

Restores the run `trainer` from the checkpoint `path` that `save_checkpoint` wrote: its parameters, state, optimiser,
schedule, clipping, counts and history. Throws, changing nothing, if the checkpoint's arrays do not have the sizes of
the trainer's. Returns `trainer`.

TODO: Set each field of the trainer from the checkpoint.

APPROACH: `trainer.ps = checkpoint.ps`, and the same for `st`, `optimiser_state`, `schedule`, `clip_norm`, `epoch`,
`step` and `history`.
"""
function load_checkpoint!(trainer::Trainer, path::AbstractString)
	checkpoint = open(deserialize, path)
	sizes(ps) = map(size, gradient_arrays(ps))
	sizes(checkpoint.ps) == sizes(trainer.ps) || throw(DimensionMismatch(
		"The checkpoint's parameters have sizes $(sizes(checkpoint.ps)), the trainer's $(sizes(trainer.ps))\n" *
		"  💡 The checkpoint was saved from another network\n" *
		"  🔧 Make the trainer with the model the checkpoint was saved from"))
	# BEGIN SOLUTION
	trainer.ps = checkpoint.ps
	trainer.st = checkpoint.st
	trainer.optimiser_state = checkpoint.optimiser_state
	trainer.schedule = checkpoint.schedule
	trainer.clip_norm = checkpoint.clip_norm
	trainer.epoch = checkpoint.epoch
	trainer.step = checkpoint.step
	trainer.history = checkpoint.history
	# END SOLUTION
	return trainer
end

# %% [markdown]
#=
### 🧪 Unit Test: Checkpoints

**What we're testing**: a checkpoint saved and loaded; no temporary file left; a checkpoint of another network
refused
**Why it matters**: a lost run, or a run resumed wrong, costs everything since its start
**Expected**: the weights, counts and history restored after they were changed; an error for the wrong sizes
=#

# %% test
function test_unit_checkpoint()
	println("🧪 Unit Test: Checkpoints...")
	folder = mktempdir()
	path = joinpath(folder, "runs", "line.jls")
	trainer = line_trainer()
	train_epoch!(trainer, [(Float32[1 0.5; 2 1], Float32[2 1])])
	weight = copy(trainer.ps.weight)
	@assert save_checkpoint(path, trainer) == path && isfile(path) && !isfile(path * ".tmp") "Written, and no temporary file"
	println("  ✓ Saved, in a new folder")
	trainer.ps.weight .= 0
	trainer.epoch, trainer.step = 999, 0
	empty!(trainer.history.train_loss)
	load_checkpoint!(trainer, path)
	@assert trainer.ps.weight == weight && trainer.epoch == 1 && trainer.step == 1 && length(trainer.history.train_loss) == 1
	println("  ✓ Restored")
	other = Trainer(Linear(3 => 1), (weight = Float32[1 1 1], bias = Float32[0]), NamedTuple(), SGD(0.1), mse_loss)
	@assert try load_checkpoint!(other, path); false catch error; error isa DimensionMismatch end "Another network refused"
	@assert other.ps.weight == Float32[1 1 1] "Nothing changed"
	println("  ✓ Another network's checkpoint refused")
	rm(folder; recursive = true)
	println("✅ Checkpoints work correctly!")
end

test_unit_checkpoint()

# %% [markdown]
#=
## 🔧 Integration: A Complete Run

Every module together: data from Module 05's loader, a network of Module 03's layers with dropout, Module 04's
cross-entropy, Module 06's gradients, Module 07's Adam, and this module's schedule, clipping and evaluation. The
task: points of the square $[-2, 2]^2$, the class 1 inside a circle of radius $\sqrt{1.6}$ and 2 outside, which no
straight line separates.
=#

# %%
function demonstrate_training()
	println("🏗️ A Complete Run...")
	rng = Xoshiro(70)
	x = rand(rng, Float32, 2, 768) .* 4 .- 2
	labels = [sum(abs2, point) < 1.6 ? 1 : 2 for point in eachcol(x)]
	train = DataLoader(TensorDataset(x[:, 1:512], labels[1:512]); batch_size = 32, shuffle = true, rng = Xoshiro(71))
	test = DataLoader(TensorDataset(x[:, 513:end], labels[513:end]); batch_size = 128)
	model = Sequential(Linear(2 => 32, relu), Dropout(0.1), Linear(32 => 2))
	ps, st = setup(Xoshiro(72), model)
	trainer = Trainer(model, ps, st, Adam(), cross_entropy_loss;
		schedule = CosineSchedule(max_lr = 0.02, min_lr = 0.001, total_epochs = 30), clip_norm = 1.0)
	println("Epoch   learning rate   training loss   test loss   test accuracy")
	for epoch in 1:30
		train_loss = train_epoch!(trainer, train)
		test_loss, accuracy = evaluate(trainer, test)
		if epoch in (1, 2, 5, 10, 20, 30)
			println(lpad(epoch, 5), lpad(round(trainer.history.learning_rates[end]; digits = 4), 16),
				lpad(round(train_loss; digits = 4), 16), lpad(round(test_loss; digits = 4), 12),
				lpad(string(round(100accuracy; digits = 1), "%"), 16))
		end
	end
	println("$(trainer.step) steps in $(trainer.epoch) epochs")
end

demonstrate_training()

# %% [markdown]
#=
## 📊 Systems Analysis: Accumulation and Checkpoints

### The Memory and the Time of Gradient Accumulation

A batch of 256 MNIST-sized samples, through a network of two layers: as one batch, then as four of 64 accumulated.
The *record* is what the walk back keeps alive besides the weights (Module 06): measured from the loss before the
walk, it is the memory a batch needs at its peak.
=#

# %%
"""The shortest of `n` timings of `f()`, in milliseconds."""
milliseconds(f; n = 5) = minimum(@elapsed(f()) for _ in 1:n) * 1000

function analyze_accumulation()
	println("📊 Analysis: The Memory and the Time of Gradient Accumulation...")
	model = Sequential(Linear(784 => 256, relu), Linear(256 => 10))
	ps, st = setup(Xoshiro(80), model)
	x, labels = randn(Xoshiro(81), Float32, 784, 256), rand(Xoshiro(82), 1:10, 256)
	trainer = Trainer(model, ps, st, SGD(0.01), cross_entropy_loss)
	recorded(xb, yb) = Base.summarysize(cross_entropy_loss(first(model(xb, track(ps), st)), yb)) - Base.summarysize(ps)
	one_batch() = batch_gradients!(trainer, x, labels)
	function four_batches()
		window = nothing
		for k in 1:4
			columns = (64k - 63):(64k)
			_, grads = batch_gradients!(trainer, x[:, columns], labels[columns])
			window = window === nothing ? grads : map_gradients(+, window, grads)
		end
		return 4 * 64 * 1.0, window
	end
	_, whole = one_batch()
	_, accumulated = four_batches()
	difference = maximum(maximum(abs.(a .- b)) for (a, b) in zip(gradient_arrays(whole), gradient_arrays(accumulated)))
	println("The weights:                           ", round(Base.summarysize(ps) / 1e6; digits = 2), " MB")
	println("The record of a batch of 256:          ", round(recorded(x, labels) / 1e6; digits = 2), " MB")
	println("The record of a batch of 64:           ", round(recorded(x[:, 1:64], labels[1:64]) / 1e6; digits = 2), " MB")
	println("One batch of 256:                      ", round(milliseconds(one_batch); digits = 1), " ms")
	println("Four batches of 64, accumulated:       ", round(milliseconds(four_batches); digits = 1), " ms")
	println("Largest difference between their summed gradients: ", difference)
end

analyze_accumulation()

# %% [markdown]
#=
**What the measurement shows.** The record grows with the batch: a quarter of the batch, about a quarter of the
memory (0.4 MB against 1.61 MB), while the weights, their gradients and the optimiser's state stay the same. Four
batches of 64 gave the gradients of one batch of 256 to the rounding of `Float32` (a largest difference of
6 × 10⁻⁶): the sums are added in another order. On the machine this was written on they were no slower either,
151 ms against 177 ms for the one batch, as the products of a batch of 64 still keep the processor busy; on an
accelerator, smaller batches use it less fully, and accumulation trades time for memory.

The equality is the textbook's, with its conditions (8.6.5.1): dropout draws other masks for four batches than for
one, and a layer that normalises over the batch sees other batches; neither is in this network.

### The Size and the Time of a Checkpoint

A layer of a million parameters, 4 MB, one step of each optimiser, then a checkpoint.
=#

# %%
function analyze_checkpoints()
	println("📊 Analysis: The Size and the Time of a Checkpoint...")
	folder = mktempdir()
	model = Linear(1000 => 1000)
	x, y = randn(Xoshiro(90), Float32, 1000, 8), randn(Xoshiro(91), Float32, 1000, 8)
	println(rpad("Optimiser", 18), lpad("weights", 10), lpad("checkpoint", 13), lpad("ratio", 8), lpad("written in", 13))
	for (name, rule) in (("SGD", SGD(0.01)), ("SGD + momentum", SGD(0.01; momentum = 0.9)), ("Adam", Adam()))
		ps, st = setup(Xoshiro(92), model)
		trainer = Trainer(model, ps, st, rule, mse_loss)
		train_epoch!(trainer, [(x, y)])
		path = joinpath(folder, "checkpoint.jls")
		time = milliseconds(() -> save_checkpoint(path, trainer); n = 10)
		weights = sum(sizeof, gradient_arrays(trainer.ps))
		println(rpad(name, 18), lpad(string(round(weights / 1e6; digits = 2), " MB"), 10),
			lpad(string(round(filesize(path) / 1e6; digits = 2), " MB"), 13), lpad(round(filesize(path) / weights; digits = 2), 8),
			lpad(string(round(time; digits = 1), " ms"), 13))
	end
	rm(folder; recursive = true)
end

analyze_checkpoints()

# %% [markdown]
#=
**What the measurement shows.** A checkpoint is the weights plus the optimiser's state: about once the weights with
SGD, twice with momentum, three times with Adam, whose two moments come with every weight. What `Serialization`
adds to describe the values is a few hundred bytes (514 with SGD, 693 with Adam), nothing beside the arrays. The
gradients are not in it: they are made again by the next step. The files were written at 0.6 to 0.8 GB per second on
the machine this was written on. For a model of 7 billion parameters trained with Adam in `Float32`, that is 84 GB to
write at each checkpoint, about two minutes at that speed; how often to save is a trade between that time and the
work a failure loses.
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again; then a whole run, which must classify held-out points; then a run stopped, saved, and resumed
from its checkpoint by another trainer, which must end where the run that went on ends, to the last bit.
=#

# %% test
function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_cosine_schedule()
	test_unit_clip_gradients()
	test_unit_batch_and_step()
	test_unit_train_epoch()
	test_unit_evaluate()
	test_unit_checkpoint()
	println("Running integration scenarios...")
	x = rand(Xoshiro(60), Float32, 2, 768) .* 4 .- 2
	labels = [sum(abs2, point) < 1.6 ? 1 : 2 for point in eachcol(x)]
	model = Sequential(Linear(2 => 32, relu), Dropout(0.1), Linear(32 => 2))
	schedule = CosineSchedule(max_lr = 0.02, min_lr = 0.001, total_epochs = 30)
	train = DataLoader(TensorDataset(x[:, 1:512], labels[1:512]); batch_size = 32, shuffle = true, rng = Xoshiro(61))
	test = DataLoader(TensorDataset(x[:, 513:end], labels[513:end]); batch_size = 128)
	ps, st = setup(Xoshiro(62), model)
	trainer = Trainer(model, ps, st, Adam(), cross_entropy_loss; schedule, clip_norm = 1.0)
	for _ in 1:30
		train_epoch!(trainer, train)
	end
	_, accuracy = evaluate(trainer, test)
	@assert accuracy > 0.9 "Held-out points classified: $accuracy"
	println("  ✓ A whole run: ", round(100accuracy; digits = 1), "% of held-out points right")
	in_order = DataLoader(TensorDataset(x[:, 1:512], labels[1:512]); batch_size = 32)
	ps, st = setup(Xoshiro(63), model)
	went_on = Trainer(model, ps, st, Adam(), cross_entropy_loss; schedule, clip_norm = 1.0)
	train_epoch!(went_on, in_order)
	train_epoch!(went_on, in_order)
	path = joinpath(mktempdir(), "run.jls")
	save_checkpoint(path, went_on)
	train_epoch!(went_on, in_order)
	ps, st = setup(Xoshiro(64), model)
	resumed = load_checkpoint!(Trainer(model, ps, st, Adam(), cross_entropy_loss), path)
	train_epoch!(resumed, in_order)
	@assert resumed.ps == went_on.ps && resumed.history == went_on.history && resumed.step == went_on.step "Bit for bit"
	println("  ✓ A run resumed from its checkpoint, bit for bit")
	rm(dirname(path); recursive = true)
	println("🎉 ALL TESTS PASSED! Module 08 is complete.")
end

test_module()

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: Memory and Accumulation

**Scenario**: a model of a million parameters, trained with Adam in `Float32`; you want batches of 128, and only 32
fit beside the record.

**Question**: how much memory do the weights, gradients and Adam's moments take, and how does accumulation give you
batches of 128?

**Consider**:
- 4 bytes for each weight, each gradient and each of two moments
- What grows with the batch, and what does not (📊 analysis)?
- `accumulation_steps = 4`: what is kept between the four batches, and what is freed after each?

### Question 2: Clipping by the Global Norm

**Question**: why clip by the norm of all the gradients together, rather than each element, or each array, to at
most 1?

**Consider**:
- Clipping each element of $[100, 1]$ to 1: what direction is left?
- What does a global norm that exceeds `clip_norm` at every step tell you about the run?
- PaLM's spikes came despite clipping (textbook, p. 390): what can clipping not prevent?

### Question 3: The Schedule

**Question**: why start with a large learning rate and end with a small one, and what does warmup add before it?

**Consider**:
- What the first steps, from random weights and with Adam's moments still near zero, can do with a large rate
- The schedule here changes once an epoch: what changes if it changes at every step?
- A run resumed at epoch 50: what must the checkpoint hold for the schedule to go on?

### Question 4: How Often to Save

**Scenario**: a run of 100 epochs, an epoch an hour, checkpoints of 1 GB written in 10 seconds.

**Question**: how often should it save?

**Consider**:
- The time saving costs against the work a failure loses: every epoch, every ten?
- Keeping every checkpoint, or only the last few: what is the disk for?
- What does a resumed run here not restore exactly (the 💡 introduction's list), and does that matter?

### Question 5: The Mode and the State

**Question**: what goes wrong if each of these is forgotten?

**Consider**:
- `evaluate` without `testmode`: what does dropout do to the test loss, and to two evaluations of the same network?
- `batch_gradients!` without storing the new state in `trainer.st`: which mask does dropout draw at each batch?
- A loop that adds `gradient`'s results into the same arrays across batches without emptying them at each step
- TinyTorch's trainer calls `zero_grad()`; why does this one not need to?

After these, consider: what surprised you most? Which trade-offs did you meet, memory or time, safety or speed?
=#

# %% [markdown]
#=
## ⭐ Aha Moment: Training Just Works

**What you built:** a training loop with a schedule, clipping, accumulation, evaluation and checkpoints.

**Why it matters:** every piece you have written comes together here: tensors, layers, losses, gradients, optimisers,
and the loop that runs them. Below, one layer of one weight and one bias learns the line $y = 2x + 1$ from 20 points,
by gradient descent you wrote from the arithmetic up.
=#

# %%
function demo_training()
	println("🎯 AHA MOMENT: Training Just Works")
	x = randn(Xoshiro(0), Float32, 1, 20)
	y = 2 .* x .+ 1
	trainer = Trainer(Linear(1 => 1), (weight = zeros(Float32, 1, 1), bias = zeros(Float32, 1)), NamedTuple(),
		SGD(0.2), mse_loss)
	println("Learning y = 2x + 1:")
	for epoch in 1:60
		loss = train_epoch!(trainer, [(x, y)])
		if epoch in (1, 10, 20, 30, 45, 60)
			println("  Epoch ", lpad(epoch, 2), ": w = ", round(trainer.ps.weight[]; digits = 4), ", b = ",
				round(trainer.ps.bias[]; digits = 4), ", loss = ", round(loss; sigdigits = 3))
		end
	end
	println("Learned: y = ", round(trainer.ps.weight[]; digits = 2), "x + ", round(trainer.ps.bias[]; digits = 2))
	println("✨ Your training loop learned the line!")
end

demo_training()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Training

Congratulations! You have built the loop that trains every network of the course.

### Key Accomplishments
- A cosine schedule, a callable value, and `adjust!`, which sets the rules' learning rate
- `clip_gradients`, by the global norm, summed in `Float64`, the gradients never changed in place
- A `Trainer` in Lux's style, with `batch_gradients!`, `step!` and `train_epoch!`, and gradient accumulation weighted by
  samples, which matches one large batch
- `evaluate`, in test mode, on plain arrays
- `save_checkpoint` and `load_checkpoint!`, atomic, and a run resumed bit for bit
- All tests pass (`test_module()`), up to a network that classifies held-out points

### Systems Insights Discovered
- **Accumulation saves memory**: the record grows with the batch, the static state does not; four batches of 64
  gave the gradients of one of 256, and on a processor took no longer
- **A checkpoint is the weights and the optimiser's state**: once, twice or three times the weights for SGD, momentum
  and Adam, the gradients left out
- **Writing atomically**: a temporary file and a rename keep a good checkpoint through a failed write
- **The training mode is state**: no `no_grad` and no `zero_grad`, because recording follows the types and
  gradients are returned

### Ready for Next Steps
The loop closes the circle: data in, gradients out, weights moved, again. Everything from here on makes that loop
faster, smaller, or fit for a new kind of data.

**Next**: Module 09 brings convolutions, the layers that see images.
=#
