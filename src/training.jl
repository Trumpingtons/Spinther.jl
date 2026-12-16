# Written by scripts/build_course.jl from course/08_training.jl: edit that file, not this one.

using Serialization: serialize, deserialize

export CosineSchedule, adjust!, map_gradients, gradient_arrays, clip_gradients
export Trainer, batch_gradients!, step!, train_epoch!, evaluate, save_checkpoint, load_checkpoint!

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
	epoch >= schedule.total_epochs && return schedule.min_lr
	factor = (1 + cos(π * epoch / schedule.total_epochs)) / 2
	return schedule.min_lr + (schedule.max_lr - schedule.min_lr) * factor
end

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
	norm = sqrt(sum(g -> sum(x -> Float64(x)^2, g), gradient_arrays(grads); init = 0.0))
	norm <= max_norm && return grads, norm
	factor = Float32(max_norm / norm)
	return map_gradients(g -> g .* factor, grads), norm
end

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
	n = numobs(x)
	new_state = Ref{Any}(trainer.st)
	function loss_of(ps)
		ŷ, new_state[] = trainer.model(x, ps, trainer.st)
		return trainer.loss(ŷ, y)
	end
	loss, (grads,) = value_and_gradient(loss_of, trainer.ps)
	trainer.st = new_state[]
	return n * Float64(loss), map_gradients(g -> n .* g, grads)
end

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
	mean = map_gradients(g -> g ./ samples, grads)
	if trainer.clip_norm !== nothing
		mean = first(clip_gradients(mean, trainer.clip_norm))
	end
	update!(trainer.optimiser_state, trainer.ps, mean)
	trainer.step += 1
	return trainer
end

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
end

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
end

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
	trainer.ps = checkpoint.ps
	trainer.st = checkpoint.st
	trainer.optimiser_state = checkpoint.optimiser_state
	trainer.schedule = checkpoint.schedule
	trainer.clip_norm = checkpoint.clip_norm
	trainer.epoch = checkpoint.epoch
	trainer.step = checkpoint.step
	trainer.history = checkpoint.history
	return trainer
end
