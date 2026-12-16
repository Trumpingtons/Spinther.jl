# Written by scripts/build_course.jl from course/16_compression.jl: edit that file, not this one.

using LinearAlgebra: svd

export weight_arrays, sparsity, magnitude_prune!, weight_masks, apply_masks!, structured_prune
export low_rank, factorise, distillation_loss

"""
    weight_arrays(ps)

The arrays named `weight` in the parameters `ps`, nested `NamedTuple`s and tuples, in their order: the arrays
themselves, so that changing them changes `ps`.
"""
weight_arrays(ps) = collect_weights!(AbstractArray[], ps)

collect_weights!(arrays, x) = arrays
function collect_weights!(arrays, x::Union{NamedTuple, Tuple})
	for (key, value) in pairs(x)
		key === :weight && value isa AbstractArray ? push!(arrays, value) : collect_weights!(arrays, value)
	end
	return arrays
end

"""
    sparsity(x)

The fraction of zeros: of an array, or of the weights of the parameters `x`.
"""
sparsity(a::AbstractArray) = count(iszero, a) / length(a)
function sparsity(ps)
	arrays = weight_arrays(ps)
	return sum(a -> count(iszero, a), arrays; init = 0) / sum(length, arrays; init = 0)
end

"""
    magnitude_prune!(ps, fraction; scope = :global)

Sets to zero the `fraction` of the weights of `ps` with the smallest magnitudes, over all of them (`:global`) or in
each array (`:layer`), and returns `ps`. Weights tied at the threshold go together.
"""
function magnitude_prune!(ps, fraction::Real; scope::Symbol = :global)
	0 <= fraction <= 1 || throw(ArgumentError("the fraction to prune is between 0 and 1, not $(fraction)"))
	scope in (:global, :layer) || throw(ArgumentError("scope is :global or :layer, not :$(scope)"))
	# TODO: A threshold, over all the weights or for each array, and the zeros below it.
	#
	# APPROACH:
	# 1. `arrays = weight_arrays(ps)`
	# 2. A helper `threshold(magnitudes)`: sort them; `k = floor(Int, fraction * length(magnitudes) + 1e-9)`; the
	#    threshold is `sorted[k]` if `k > 0`, else `-Inf` (nothing pruned)
	# 3. `:global`: one threshold of `reduce(vcat, [abs.(vec(a)) for a in arrays])`, and in each array
	#    `a[abs.(a) .<= τ] .= 0`; `:layer`: a threshold for each array, the same zeros
	# 4. Return `ps`
	#
	# HINT: The 1e-9 keeps 0.7 × 10, which is 7.000000000000001, at 7
	arrays = weight_arrays(ps)
	function threshold(magnitudes)
		k = floor(Int, fraction * length(magnitudes) + 1e-9)
		return k > 0 ? sort(magnitudes)[k] : -Inf32
	end
	if scope == :global
		τ = threshold(reduce(vcat, [abs.(vec(a)) for a in arrays]))
		foreach(a -> a[abs.(a) .<= τ] .= 0, arrays)
	else
		for a in arrays
			τ = threshold(abs.(vec(a)))
			a[abs.(a) .<= τ] .= 0
		end
	end
	return ps
end

"""
    weight_masks(ps)

For each array of `weight_arrays(ps)`, a `BitArray` true where the weight is not zero.
"""
weight_masks(ps) = [a .!= 0 for a in weight_arrays(ps)]

"""
    apply_masks!(ps, masks)

Sets to zero, again, the weights of `ps` that `masks` (from `weight_masks`) marks as pruned; returns `ps`.
"""
function apply_masks!(ps, masks)
	arrays = weight_arrays(ps)
	length(arrays) == length(masks) || throw(DimensionMismatch(
		"$(length(masks)) masks for $(length(arrays)) weight arrays"))
	# TODO: Multiply each array by its mask, in place.
	for (a, mask) in zip(arrays, masks)
		size(a) == size(mask) || throw(DimensionMismatch("a mask of size $(size(mask)) for weights of $(size(a))"))
		a .*= mask
	end
	return ps
end

"""
    structured_prune(model::Sequential, ps, fraction) -> (model, ps)

`model` with the `fraction` of the neurons of each hidden `Linear` layer with the smallest weight-row norms removed,
and the matching columns of the next `Linear` layer: smaller matrices, fewer operations. The parameters returned are
new arrays: the original's are left as they were.
"""
function structured_prune(model::Sequential, ps, fraction::Real)
	0 <= fraction < 1 || throw(ArgumentError("the fraction of neurons to remove is in [0, 1), not $(fraction)"))
	all(layer -> layer isa Linear || layer isa Function, model.layers) || throw(ArgumentError(
		"structured_prune takes a Sequential of Linear layers and functions: removing a neuron must not change " *
		"what any other layer does"))
	indices = findall(layer -> layer isa Linear, collect(model.layers))
	length(indices) >= 2 || throw(ArgumentError("structured_prune needs a hidden Linear layer and the one after it"))
	# TODO: For each hidden Linear layer and the next one: the rows to keep, the smaller layers and parameters.
	#
	# APPROACH:
	# 1. `layers, params = collect(Any, model.layers), Any[deepcopy(p) for p in values(ps)]`: new arrays, so that
	#    training the pruned model leaves the original as it was
	# 2. For each `(n, i)` in `enumerate(indices[1:end-1])`, with `j = indices[n + 1]`:
	#    - `W = params[i].weight`; `norms = vec(sqrt.(sum(abs2, W; dims = 2)))`
	#    - `removed = min(floor(Int, fraction * size(W, 1) + 1e-9), size(W, 1) - 1)`
	#    - `keep = sort(sortperm(norms)[removed+1:end])`
	#    - layer `i`: `Linear(in => length(keep), activation; bias = use_bias)`, its rows `W[keep, :]` and bias
	#      `bias[keep]`
	#    - layer `j`: `Linear(length(keep) => out, activation; bias = use_bias)`, its weight's columns `[:, keep]`, with
	#      `merge(params[j], (; weight = ...))`
	# 3. Return `Sequential(layers...)` and `NamedTuple{keys(ps)}(Tuple(params))`
	#
	# HINT: Work on `layers[j]` and `params[j]` as already changed: the next round prunes the rows of that layer
	layers, params = collect(Any, model.layers), Any[deepcopy(p) for p in values(ps)]
	for (n, i) in enumerate(indices[1:(end - 1)])
		j = indices[n + 1]
		layer, W = layers[i], params[i].weight
		norms = vec(sqrt.(sum(abs2, W; dims = 2)))
		removed = min(floor(Int, fraction * size(W, 1) + 1e-9), size(W, 1) - 1)
		keep = sort(sortperm(norms)[(removed + 1):end])
		layers[i] = Linear(layer.in_features => length(keep), layer.activation; bias = layer.use_bias)
		params[i] = layer.use_bias ? (; weight = W[keep, :], bias = params[i].bias[keep]) : (; weight = W[keep, :])
		next = layers[j]
		layers[j] = Linear(length(keep) => next.out_features, next.activation; bias = next.use_bias)
		params[j] = merge(params[j], (; weight = params[j].weight[:, keep]))
	end
	return Sequential(layers...), NamedTuple{keys(ps)}(Tuple(params))
end

"""
    low_rank(W, rank) -> (A, B)

The factors `A` (m × rank) and `B` (rank × n) of the closest matrix of that rank to `W`, from its singular value
decomposition, the singular values shared between them as square roots.
"""
function low_rank(W::AbstractMatrix, rank::Integer)
	m, n = size(W)
	1 <= rank <= min(m, n) || throw(ArgumentError("a rank between 1 and $(min(m, n)) for a $(m) × $(n) matrix"))
	rank * (m + n) <= m * n || throw(ArgumentError(
		"a rank of $(rank) stores $(rank * (m + n)) numbers for the $(m * n) of the $(m) × $(n) matrix\n" *
		"  💡 Two factors pay only up to the break-even rank mn / (m + n) = $(round(m * n / (m + n); digits = 1))\n" *
		"  🔧 Choose a rank of at most $(fld(m * n, m + n))"))
	# TODO: The decomposition, and the square roots of the singular values in both factors.
	#
	# APPROACH:
	# 1. `F = svd(W)`: `F.U`, `F.S` (in decreasing order), `F.Vt`
	# 2. `root = sqrt.(F.S[1:rank])`
	# 3. `A = F.U[:, 1:rank] .* root'`, `B = root .* F.Vt[1:rank, :]`, both as `Matrix{Float32}`
	F = svd(W)
	root = sqrt.(F.S[1:rank])
	return Matrix{Float32}(F.U[:, 1:rank] .* root'), Matrix{Float32}(root .* F.Vt[1:rank, :])
end

"""
    factorise(layer::Linear, ps, rank) -> (Sequential, parameters)

The layer as two: `Linear(in => rank)` without a bias, then `Linear(rank => out)` with the layer's activation and bias.
"""
function factorise(layer::Linear, ps, rank::Integer)
	# TODO: The two factors, the two layers, and their parameters.
	A, B = low_rank(ps.weight, rank)
	model = Sequential(Linear(layer.in_features => rank; bias = false),
		Linear(rank => layer.out_features, layer.activation; bias = layer.use_bias))
	second = layer.use_bias ? (; weight = A, bias = copy(ps.bias)) : (; weight = A)
	return model, (layer_1 = (; weight = B), layer_2 = second)
end

"""
    distillation_loss(student, teacher, labels; temperature = 3, alpha = 0.7)

`alpha T² KL(softmax(teacher / T) ‖ softmax(student / T)) + (1 - alpha) cross_entropy(student, labels)`, the KL averaged
over the batch; `student` and `teacher` are logits `(classes, batch)`.
"""
function distillation_loss(student, teacher::AbstractMatrix, labels::AbstractVector{<:Integer};
		temperature::Real = 3, alpha::Real = 0.7)
	(temperature > 0 && 0 <= alpha <= 1) || throw(ArgumentError(
		"a positive temperature and alpha between 0 and 1, not $(temperature) and $(alpha)"))
	size(student) == size(teacher) || throw(DimensionMismatch(
		"student logits of size $(size(student)) against teacher logits of $(size(teacher))"))
	# TODO: The soft term, the hard term, and their mixture.
	#
	# APPROACH:
	# 1. `T = Float32(temperature)`; `teacher_log = log_softmax(teacher ./ T)`; `p = exp.(teacher_log)`
	# 2. `student_log = log_softmax(divide(student, T))`
	# 3. `soft = multiply(sum_along(multiply(p, subtract(teacher_log, student_log))), T^2 / size(student, 2))`
	# 4. `hard = cross_entropy_loss(student, labels)`
	# 5. `add(multiply(soft, Float32(alpha)), multiply(hard, Float32(1 - alpha)))`
	#
	# HINT: Use add, multiply, subtract and divide, not + and *: they record themselves when `student` is a Variable
	T = Float32(temperature)
	teacher_log = log_softmax(teacher ./ T)
	p = exp.(teacher_log)
	student_log = log_softmax(divide(student, T))
	soft = multiply(sum_along(multiply(p, subtract(teacher_log, student_log))), T^2 / size(student, 2))
	hard = cross_entropy_loss(student, labels)
	return add(multiply(soft, Float32(alpha)), multiply(hard, Float32(1 - alpha)))
end
