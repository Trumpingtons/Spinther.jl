# Written by scripts/build_course.jl from course/04_losses.jl: edit that file, not this one.

export log_softmax, mse_loss, cross_entropy_loss, binary_cross_entropy_loss, BCE_EPSILON

"""The clamp of the binary cross-entropy: predictions are kept in `[BCE_EPSILON, 1 - BCE_EPSILON]`."""
const BCE_EPSILON = 1.0f-7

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
	m = max_along(x; dims)
	shifted = subtract(x, m)
	log_sum = map(log, sum_along(map(exp, shifted); dims))
	return subtract(shifted, log_sum)
end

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
	return mean_along(map(abs2, subtract(predictions, targets)))
end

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
	log_probs = log_softmax(logits; dims = 1)
	total = 0.0f0
	for b in 1:batch
		total += log_probs[targets[b], b]
	end
	return -total / batch
end

cross_entropy_loss(logits::AbstractVector, target::Integer) = cross_entropy_loss(reshape(logits, :, 1), [target])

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
	clamped = map(p -> clamp(p, BCE_EPSILON, 1 - BCE_EPSILON), predictions)
	losses = map((p, y) -> -(y * log(p) + (1 - y) * log(1 - p)), clamped, targets)
	return mean_along(losses)
end
