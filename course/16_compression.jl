# Module 16 of Spinther: Compression.
# The source of notebooks/16_compression.ipynb, src/compression.jl and test/modules/16_compression.jl, written from it
# by scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 16: Compression

Welcome to Module 16! Module 15 made each weight shorter. You are about to have fewer of them: weights set to zero by
their size, whole neurons removed, a matrix replaced by two thin ones, and a small network taught by a large one.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 16: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: Layers and training (Modules 03 to 08), the instruments of Module 14, and the quantisation of
Module 15.
**You'll Build**: `sparsity`, `magnitude_prune!` with masks that keep the zeros, `structured_prune`, which removes
neurons, `low_rank` and `factorise`, by the singular value decomposition, and `distillation_loss`.
**You'll Enable**: Models with fewer parameters and fewer operations; Module 19 compares these compressions with
quantisation on one benchmark.

**Connection Map**:
```
Quantisation (15) → Compression (16) → Acceleration (17)
fewer bits          fewer weights       faster operations
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Name the axis a compression moves: the parameters, the bits of each, or the operations
2. Prune weights by their magnitude, over the whole network or layer by layer, and keep the zeros through fine-tuning
3. Remove whole neurons, and measure the operations and the time that saves where scattered zeros save none
4. Replace a weight matrix by a product of two thin ones, and find where that stops paying
5. Train a small network on a large one's softened outputs, and measure what the teacher adds
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/16_compression.ipynb`.
**Building Side:** The same code is in the package, in `src/compression.jl`.

```julia
using Spinther   # magnitude_prune!, structured_prune, low_rank, factorise, distillation_loss, and Modules 01 to 15
```

**Why this matters:**
- **Learning:** each compression changes a different quantity, and a number of "times smaller" means nothing until its
  quantity is named
- **Building:** pruned and factorised models are ordinary `Sequential`s of `Linear` layers: Module 14 profiles them,
  Module 15 quantises them
- **Comparison:** TinyTorch's structured pruning sets whole channels to zero and leaves the arrays their size; here
  `structured_prune` cuts them out, so the operations fall and the time with them. Its distillation loss leaves out the
  factor $T^2$ of Hinton, Vinyals and Dean (2015); this one keeps it. PyTorch's `torch.nn.utils.prune` does the
  pruning with masks, as `weight_masks` does here
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: Modules 03 (Layers), 04 (Losses), 06 to 07 (Autograd, Optimisers), 14 (Profiling) and 15
(Quantisation).

**External Dependencies**: Julia's standard libraries `Random` and `LinearAlgebra` (the singular value decomposition).

**Spinther Dependencies**: `Linear`, `Sequential`, `setup`, `parameter_count`, `log_softmax`, `cross_entropy_loss`,
`add`, `subtract`, `multiply`, `divide`, `sum_along`, `value_and_gradient`, `Adam` and `update!` of Modules 01 to 07,
`count_flops`, `parameter_bytes` and `measure_latency` of Module 14, and `quantise_model` of Module 15. All from the
package.

**Dependency Flow**:
```
a trained network ─┬─→ magnitude_prune! ─→ zeros, same shapes ─→ weight_masks, apply_masks! (fine-tuning)
                   ├─→ structured_prune ─→ fewer neurons, smaller matrices
                   ├─→ low_rank, factorise ─→ two thin matrices for one
                   └─→ teacher logits ─→ distillation_loss ─→ a smaller student
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **10.2 Structural Optimisation: Changing What the Model Computes** (p. 537): **10.2.1 Pruning** (p. 537),
  unstructured and structured, by magnitude, and pruned networks fine-tuned; **10.2.2 Low-rank factorisation**
  (p. 546); **10.2.3 Knowledge distillation** (p. 549), the temperature and the soft targets.
- **10.4.2 Sparsity exploitation** (p. 583): why scattered zeros need sparse formats and kernels to save anything.
- **10.5 Choosing and Combining Techniques** (p. 586) and **10.6 Measuring Compression Gains** (p. 594): the
  accuracy-efficiency frontier, and the order in which compressions are combined.
=#

# %% [markdown]
#=
Your code uses earlier modules' functions; it imports them from the package, so that this module works whether or not
you finished those.
=#

# %%
using Spinther: Layer, Linear, Sequential, setup, parameter_count, relu
using Spinther: log_softmax, cross_entropy_loss, add, subtract, multiply, divide, sum_along
using Spinther: value_and_gradient, Adam, update!
using Spinther: count_flops, parameter_bytes, measure_latency, quantise_model
using Random

# %% export
using LinearAlgebra: svd

export weight_arrays, sparsity, magnitude_prune!, weight_masks, apply_masks!, structured_prune
export low_rank, factorise, distillation_loss

# %% [markdown]
#=
## 💡 Introduction: Three Quantities

"Compression" names three quantities, and most techniques move one:

| Technique | Parameters | Bits a parameter | Operations |
|:---|:---|:---|:---|
| **Magnitude pruning** (unstructured) | fewer that are not zero; the same arrays | the same | the same, on dense kernels |
| **Structured pruning** | fewer: rows and columns removed | the same | fewer, in proportion |
| **Low-rank factorisation** | $r(m + n)$ for $mn$ | the same | fewer, in proportion |
| **Quantisation** (Module 15) | the same | 32 to 8 | the same, each cheaper on 8-bit hardware |
| **Distillation** | those of a smaller network, chosen | the same | those of the smaller network |

A weight set to zero is still stored, and a dense product still multiplies it: 90% of zeros saves nothing until a
sparse format stops storing them and a sparse kernel stops multiplying them. Throughout this module a ratio is written
as the original over the compressed: above 1 means smaller.
=#

# %% [markdown]
#=
## 📐 Foundations

### Magnitude Pruning

The weights of smallest magnitude are taken to matter least. For a fraction $S$, the threshold $\tau$ is the
$S$-quantile of the magnitudes, and the mask keeps the rest:
$$\Omega_{ij} = [\,|W_{ij}| > \tau\,] \qquad W' = W \odot \Omega$$
**Global** pruning takes one threshold over all the network's weights, so a layer of small weights loses more of them;
**layer by layer**, each layer loses the same fraction. Fine-tuning a pruned network with an optimiser moves the zeros
away from zero, unless the mask is applied again after each step.

### Structured Pruning

A neuron of a hidden layer is a row of its weight $(out, in)$, its bias, and the column of the next layer's weight that
reads it. Ranked by the norm of its row, $\lVert W_{i,:} \rVert_2$, the weakest are removed: the matrices become
$(out', in)$ and $(next, out')$, and the operations fall by the same fraction, on any hardware.

### Low-Rank Factorisation

The singular value decomposition $W = U \Sigma V^\top$ gives, by keeping the $r$ largest singular values, the closest
matrix of rank $r$ (Eckart and Young, 1936):
$$W \approx A B, \qquad A = U_r \sqrt{\Sigma_r} \in \mathbb{R}^{m \times r}, \qquad B = \sqrt{\Sigma_r}\, V_r^\top \in \mathbb{R}^{r \times n}$$
$Wx$ becomes $A(Bx)$: two products of $r(m + n)$ multiply-adds for one of $mn$. It pays below the break-even rank
$$r^* = \frac{mn}{m + n} \qquad (r^* = n/2 \text{ for a square matrix})$$
The error is the energy of the singular values left out: $\lVert W - AB \rVert_F^2 = \sum_{k > r} \sigma_k^2$.

### Knowledge Distillation

A small **student** is trained on a large **teacher**'s outputs, softened by a temperature $T$:
$$p = \mathrm{softmax}(z / T)$$
At $T = 1$ the teacher's probabilities are close to its decision; at $T = 3$ to 5 its second and third choices show,
which classes it finds alike. The loss mixes the student's divergence from the softened teacher with its cross-entropy
on the labels:
$$\mathcal{L} = \alpha\, T^2\, \mathrm{KL}\!\left(p_\text{teacher}^{(T)} \,\Big\|\, p_\text{student}^{(T)}\right) + (1 - \alpha)\, \mathrm{CE}(z_\text{student}, y)$$
Dividing the logits by $T$ divides the gradient of the first term by $T^2$; the factor $T^2$ restores it, so that
$\alpha$ means the same at every temperature (Hinton, Vinyals and Dean, 2015).
=#

# %% [markdown]
#=
## 🏗️ Implementation: Sparsity and Magnitude Pruning

`weight_arrays(ps)` finds the arrays named `weight` in a network's parameters, however nested: biases and
normalisations are left alone, as they are few and pruning them gains nothing. `sparsity` is the fraction of zeros.
=#

# %% export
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
	# BEGIN SOLUTION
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
	# END SOLUTION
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
	# BEGIN SOLUTION
	for (a, mask) in zip(arrays, masks)
		size(a) == size(mask) || throw(DimensionMismatch("a mask of size $(size(mask)) for weights of $(size(a))"))
		a .*= mask
	end
	return ps
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Magnitude Pruning

**What we're testing**: the sparsity of nested parameters with their biases left out, global and layer-by-layer
pruning of known weights, the masks that restore zeros after an update, and the errors
**Why it matters**: the masks are what keep a pruned network pruned while it trains
**Expected**: globally, the three smallest of six weights go, all from where they are; by layer, half of each array
=#

# %% test
using Random: Xoshiro

function test_unit_magnitude_prune()
	println("🧪 Unit Test: Magnitude Pruning...")
	fresh() = (a = (; weight = Float32[1 -2; 3 -4]), b = (; weight = Float32[0.5 -6], bias = Float32[0.1]))
	@assert length(weight_arrays(fresh())) == 2 && sparsity(fresh()) == 0
	@assert sparsity(Float32[0 1; 0 0]) == 0.75
	ps = magnitude_prune!(fresh(), 0.5)
	@assert ps.a.weight == Float32[0 0; 3 -4] && ps.b.weight == Float32[0 -6] "The three smallest, from both layers"
	@assert ps.b.bias == Float32[0.1] && sparsity(ps) == 0.5 "The bias is left"
	println("  ✓ Global")
	ps = magnitude_prune!(fresh(), 0.5; scope = :layer)
	@assert ps.a.weight == Float32[0 0; 3 -4] && ps.b.weight == Float32[0 -6]
	ps = magnitude_prune!(fresh(), 0.75; scope = :layer)
	@assert ps.a.weight == Float32[0 0; 0 -4] && ps.b.weight == Float32[0 -6] "Three of four, one of two"
	@assert magnitude_prune!(fresh(), 0) == fresh() && sparsity(magnitude_prune!(fresh(), 1)) == 1
	println("  ✓ Layer by layer, none and all")
	ps = magnitude_prune!(fresh(), 0.5)
	masks = weight_masks(ps)
	foreach(a -> a .+= 1, weight_arrays(ps))
	@assert sparsity(ps) == 0 "An update moves the zeros"
	apply_masks!(ps, masks)
	@assert sparsity(ps) == 0.5 && ps.a.weight == Float32[0 0; 4 -3] "The masks put them back"
	println("  ✓ Masks")
	@assert try magnitude_prune!(fresh(), 1.5); false catch e; e isa ArgumentError end
	@assert try magnitude_prune!(fresh(), 0.5; scope = :row); false catch e; e isa ArgumentError end
	@assert try apply_masks!(fresh(), masks[1:1]); false catch e; e isa DimensionMismatch end
	println("✅ Magnitude pruning works correctly!")
end

test_unit_magnitude_prune()

# %% [markdown]
#=
## 🏗️ Implementation: Structured Pruning

`structured_prune(model, ps, fraction)` removes the `fraction` of the neurons of each hidden `Linear` layer of a
`Sequential` (every `Linear` but the last, whose outputs are the model's) with the smallest row norms, and the columns
of the next `Linear` that read them. Between the two there may be functions, such as activations, which act on each
neuron alone; any other layer is refused. At least one neuron of each layer is kept.
=#

# %% export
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
	# BEGIN SOLUTION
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
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Structured Pruning

**What we're testing**: a chain of three `Linear` layers whose neurons have known norms; the outputs of the pruned
chain against the original's with the same neurons silenced, computed apart; the sizes, the parameters, and the errors
**Why it matters**: a removed neuron must change nothing but its own contribution
**Expected**: the outputs of the two equal; the three weakest of six neurons gone, then two of five
=#

# %% test
function test_unit_structured_prune()
	println("🧪 Unit Test: Structured Pruning...")
	model = Sequential(Linear(4 => 6, relu), Linear(6 => 5, relu), Linear(5 => 3))
	ps, st = setup(Xoshiro(10), model)
	ps.layer_1.weight .*= reshape(Float32[6, 1, 5, 2, 4, 3], 6, 1) ./ sqrt.(sum(abs2, ps.layer_1.weight; dims = 2))
	ps.layer_1.bias .= Float32[1, 2, 3, 4, 5, 6] ./ 10
	pruned, pps = structured_prune(model, ps, 0.5)
	@assert size(pps.layer_1.weight) == (3, 4) && size(pps.layer_2.weight) == (3, 3) && size(pps.layer_3.weight) == (3, 3)
	@assert pps.layer_1.bias == Float32[0.1, 0.3, 0.5] "Neurons 1, 3 and 5, of norms 6, 5 and 4, kept"
	x = randn(Xoshiro(11), Float32, 4, 7)
	silenced = deepcopy(ps)
	silenced.layer_1.weight[[2, 4, 6], :] .= 0
	silenced.layer_1.bias[[2, 4, 6]] .= 0
	kept2 = sort(sortperm(vec(sum(abs2, silenced.layer_2.weight[:, [1, 3, 5]]; dims = 2)))[3:end])
	silenced.layer_2.weight[setdiff(1:5, kept2), :] .= 0
	silenced.layer_2.bias[setdiff(1:5, kept2)] .= 0
	@assert first(pruned(x, pps, st)) ≈ first(model(x, silenced, st)) "The same as silencing the neurons"
	println("  ✓ The outputs of the silenced neurons, and only theirs, removed")
	@assert parameter_count(pruned) == (4 * 3 + 3) + (3 * 3 + 3) + (3 * 3 + 3)
	@assert count_flops(pruned, (4, 7)).flops < count_flops(model, (4, 7)).flops
	same, sps = structured_prune(model, ps, 0)
	@assert first(same(x, sps, st)) ≈ first(model(x, ps, st)) "A fraction of 0 changes nothing"
	sps.layer_3.bias .+= 1
	@assert !(sps.layer_3.bias ≈ ps.layer_3.bias) "The pruned model's arrays are its own"
	@assert try structured_prune(Sequential(Linear(4 => 2)), (; layer_1 = ps.layer_3), 0.5); false catch e
		e isa ArgumentError end
	@assert try structured_prune(model, ps, 1); false catch e; e isa ArgumentError end
	println("  ✓ Sizes, parameters, operations, and the errors")
	println("✅ Structured pruning works correctly!")
end

test_unit_structured_prune()

# %% [markdown]
#=
## 🏗️ Implementation: Low-Rank Factorisation

`low_rank(W, rank)` gives the two factors of 📐, by `svd` of Julia's `LinearAlgebra`; a rank above the break-even is
refused, as it would store more than the matrix. `factorise(layer, ps, rank)` turns a `Linear` layer into a
`Sequential` of two: `Linear(in => rank)` without a bias, of weight $B$, then `Linear(rank => out)` with the layer's
activation and bias, of weight $A$.
=#

# %% export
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
	# BEGIN SOLUTION
	F = svd(W)
	root = sqrt.(F.S[1:rank])
	return Matrix{Float32}(F.U[:, 1:rank] .* root'), Matrix{Float32}(root .* F.Vt[1:rank, :])
	# END SOLUTION
end

"""
    factorise(layer::Linear, ps, rank) -> (Sequential, parameters)

The layer as two: `Linear(in => rank)` without a bias, then `Linear(rank => out)` with the layer's activation and bias.
"""
function factorise(layer::Linear, ps, rank::Integer)
	# TODO: The two factors, the two layers, and their parameters.
	# BEGIN SOLUTION
	A, B = low_rank(ps.weight, rank)
	model = Sequential(Linear(layer.in_features => rank; bias = false),
		Linear(rank => layer.out_features, layer.activation; bias = layer.use_bias))
	second = layer.use_bias ? (; weight = A, bias = copy(ps.bias)) : (; weight = A)
	return model, (layer_1 = (; weight = B), layer_2 = second)
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Low-Rank Factorisation

**What we're testing**: a matrix of rank 2 recovered exactly at rank 2; the error at rank 1, against the singular value
left out; the break-even refusal; a factorised layer against the product it stands for
**Why it matters**: a factorised layer must compute $A(Bx) + b$, with the parameters it claims
**Expected**: the rank-2 matrix back to rounding; at rank 1, an error equal to the second singular value
=#

# %% test
function test_unit_low_rank()
	println("🧪 Unit Test: Low-Rank Factorisation...")
	rng = Xoshiro(20)
	W = randn(rng, Float32, 8, 1) * randn(rng, Float32, 1, 6) .+ randn(rng, Float32, 8, 1) * randn(rng, Float32, 1, 6)
	A, B = low_rank(W, 2)
	@assert size(A) == (8, 2) && size(B) == (2, 6) && maximum(abs, A * B - W) < 1.0f-4 "Rank 2, recovered"
	A1, B1 = low_rank(W, 1)
	σ = sort(sqrt.(max.(eigen_values_of(W' * W), 0)); rev = true)
	@assert isapprox(sqrt(sum(abs2, W - A1 * B1)), σ[2]; rtol = 1.0e-3) "The error is the singular value left out"
	@assert try low_rank(W, 4); false catch e; e isa ArgumentError end "8 × 6: break-even at 3.4"
	@assert try low_rank(W, 0); false catch e; e isa ArgumentError end
	println("  ✓ The factors, their error, and the break-even")
	layer = Linear(20 => 16, relu)
	ps, st = setup(Xoshiro(21), layer)
	model, mps = factorise(layer, ps, 4)
	x = randn(Xoshiro(22), Float32, 20, 5)
	A, B = low_rank(ps.weight, 4)
	@assert first(model(x, mps, setup(Xoshiro(0), model)[2])) ≈ max.(A * (B * x) .+ ps.bias, 0)
	@assert parameter_count(model) == 4 * (20 + 16) + 16
	println("  ✓ A factorised layer")
	println("✅ Low-rank factorisation works correctly!")
end

# The singular values for the test, computed apart from svd: the square roots of the eigenvalues of WᵀW, by Jacobi
# rotations, so that the test does not check svd against itself.
function eigen_values_of(S)
	S = Float64.(S)
	n = size(S, 1)
	for _ in 1:100, p in 1:(n - 1), q in (p + 1):n
		abs(S[p, q]) < 1.0e-14 && continue
		θ = (S[q, q] - S[p, p]) / (2S[p, q])
		t = sign(θ) / (abs(θ) + sqrt(θ^2 + 1))
		θ == 0 && (t = 1.0)
		c = 1 / sqrt(t^2 + 1)
		s = t * c
		for k in 1:n
			Spk, Sqk = S[p, k], S[q, k]
			S[p, k], S[q, k] = c * Spk - s * Sqk, s * Spk + c * Sqk
		end
		for k in 1:n
			Skp, Skq = S[k, p], S[k, q]
			S[k, p], S[k, q] = c * Skp - s * Skq, s * Skp + c * Skq
		end
	end
	return [S[i, i] for i in 1:n]
end

test_unit_low_rank()

# %% [markdown]
#=
## 🏗️ Implementation: The Distillation Loss

`distillation_loss(student, teacher, labels)` is 📐's loss for logits `(classes, batch)`. The teacher's logits are
plain arrays: the teacher is not trained. The student's may be `Variable`s: the loss is built of Module 06's recorded
functions, so `value_and_gradient` differentiates it.
=#

# %% export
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
	# BEGIN SOLUTION
	T = Float32(temperature)
	teacher_log = log_softmax(teacher ./ T)
	p = exp.(teacher_log)
	student_log = log_softmax(divide(student, T))
	soft = multiply(sum_along(multiply(p, subtract(teacher_log, student_log))), T^2 / size(student, 2))
	hard = cross_entropy_loss(student, labels)
	return add(multiply(soft, Float32(alpha)), multiply(hard, Float32(1 - alpha)))
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: The Distillation Loss

**What we're testing**: the loss at `alpha = 0`, the cross-entropy alone; at `alpha = 1`, $T^2$ times the divergence,
computed apart in Float64; zero divergence when the student is the teacher; a gradient through it
**Why it matters**: a sign or a missing $T^2$ here changes what the student learns, without an error
**Expected**: equal to the cross-entropy, to the divergence computed apart, and to 0
=#

# %% test
function test_unit_distillation_loss()
	println("🧪 Unit Test: The Distillation Loss...")
	rng = Xoshiro(30)
	student, teacher = randn(rng, Float32, 5, 8), 3 .* randn(rng, Float32, 5, 8)
	labels = rand(rng, 1:5, 8)
	@assert distillation_loss(student, teacher, labels; alpha = 0)[] ≈ cross_entropy_loss(student, labels)[]
	soft(z, T) = (e = exp.(Float64.(z) ./ T .- maximum(Float64.(z) ./ T; dims = 1)); e ./ sum(e; dims = 1))
	for T in (1, 2, 5)
		p, q = soft(teacher, T), soft(student, T)
		expected = T^2 * sum(p .* log.(p ./ q)) / 8
		@assert isapprox(distillation_loss(student, teacher, labels; temperature = T, alpha = 1)[], expected; rtol = 1.0e-4)
	end
	@assert abs(distillation_loss(teacher, teacher, labels; alpha = 1)[]) < 1.0e-5 "The student is the teacher"
	println("  ✓ The two terms, and T²")
	loss, (gradient,) = value_and_gradient(z -> distillation_loss(z, teacher, labels), student)
	@assert size(gradient) == size(student) && all(isfinite, gradient) && loss[] > 0
	@assert try distillation_loss(student, teacher[:, 1:4], labels); false catch e; e isa DimensionMismatch end
	@assert try distillation_loss(student, teacher, labels; temperature = 0); false catch e; e isa ArgumentError end
	println("  ✓ A gradient, and the errors")
	println("✅ The distillation loss works correctly!")
end

test_unit_distillation_loss()

# %% [markdown]
#=
## 🔧 Integration: One Network, Every Compression

The network of Module 15: 10 classes of points in 32 dimensions, a `Sequential` of three `Linear` layers trained for
300 steps of Adam. The helpers make the data, train a network, and measure its accuracy. First, a pipeline of two
modules: half its neurons removed and 100 steps of fine-tuning, then its weights quantised to 8 bits by Module 15's
`quantise_model`.
=#

# %%
function make_clouds(rng, n; classes = 10, dimensions = 32, spread = 1.6f0)
	centres = randn(Xoshiro(100), Float32, dimensions, classes)
	labels = rand(rng, 1:classes, n)
	return centres[:, labels] .+ spread .* randn(rng, Float32, dimensions, n), labels
end

accuracy(logits, labels) = count(j -> argmax(view(logits, :, j)) == labels[j], eachindex(labels)) / length(labels)

function train!(model, ps, st; steps = 300, seed = 102, data = nothing, loss = nothing, masks = nothing)
	optimiser = setup(Adam(0.003f0), ps)
	rng = Xoshiro(seed)
	for _ in 1:steps
		x, labels = data === nothing ? make_clouds(rng, 64) : data(rng)
		objective = loss === nothing ? (p -> cross_entropy_loss(first(model(x, p, st)), labels)) :
			(p -> loss(first(model(x, p, st)), x, labels))
		_, (gradient,) = value_and_gradient(objective, ps)
		update!(optimiser, ps, gradient)
		masks === nothing || apply_masks!(ps, masks)
	end
	return ps
end

new_classifier() = Sequential(Linear(32 => 128, relu), Linear(128 => 128, relu), Linear(128 => 10))
classifier = new_classifier()
classifier_ps, classifier_st = setup(Xoshiro(101), classifier)
train!(classifier, classifier_ps, classifier_st)
test_x, test_labels = make_clouds(Xoshiro(103), 2000)
test_accuracy(model, ps) = accuracy(first(model(test_x, ps, classifier_st)), test_labels)

function compression_pipeline()
	println("Original:              accuracy ", round(100test_accuracy(classifier, classifier_ps); digits = 2), "%, ",
		parameter_count(classifier), " parameters, ", parameter_bytes(classifier_ps), " bytes")
	pruned, pps = structured_prune(classifier, classifier_ps, 0.5)
	train!(pruned, pps, classifier_st; steps = 100, seed = 120)
	println("Half the neurons:      accuracy ", round(100test_accuracy(pruned, pps); digits = 2), "%, ",
		parameter_count(pruned), " parameters, ", parameter_bytes(pps), " bytes")
	quantised, qps = quantise_model(pruned, pps, classifier_st; per_row = true)
	println("Then 8-bit weights:    accuracy ", round(100test_accuracy(quantised, qps); digits = 2), "%, ",
		parameter_count(quantised), " parameters, ", parameter_bytes(qps), " bytes, ",
		round(parameter_bytes(classifier_ps) / parameter_bytes(qps); digits = 1), " times smaller")
end

compression_pipeline()

# %% [markdown]
#=
## 📊 Systems Analysis: What Each Compression Buys

### Magnitude Pruning: Zeros That Save Nothing Yet

The trained network pruned from 50% to 99% of its weights, globally and layer by layer: its accuracy, and the bytes it
would take dense, as it is, and in a sparse format (CSR: each nonzero's value and column index, 4 bytes each, and a
pointer for each row), with the time of its dense forward pass on 2,000 points.
=#

# %%
function csr_bytes(ps)
	return sum(a -> 8count(!iszero, a) + 4(size(a, 1) + 1), weight_arrays(ps)) +
		parameter_bytes(ps) - sum(sizeof, weight_arrays(ps))
end

function analyze_magnitude_pruning()
	println("📊 Magnitude Pruning")
	println(rpad("Pruned", 8), lpad("Global", 9), lpad("By layer", 10), lpad("Dense bytes", 13), lpad("CSR bytes", 11),
		lpad("Time (ms)", 11))
	for fraction in (0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99)
		global_ps = magnitude_prune!(deepcopy(classifier_ps), fraction)
		layer_ps = magnitude_prune!(deepcopy(classifier_ps), fraction; scope = :layer)
		time = measure_latency(() -> classifier(test_x, global_ps, classifier_st); warmup = 1, iterations = 5).median
		println(rpad(string(round(Int, 100fraction), "%"), 8),
			lpad(string(round(100test_accuracy(classifier, global_ps); digits = 2), "%"), 9),
			lpad(string(round(100test_accuracy(classifier, layer_ps); digits = 2), "%"), 10),
			lpad(parameter_bytes(global_ps), 13), lpad(csr_bytes(global_ps), 11), lpad(round(time; digits = 1), 11))
	end
	pruned = magnitude_prune!(deepcopy(classifier_ps), 0.9)
	println("At 90% globally, each layer's share pruned: ",
		join([string(round(100sparsity(a); digits = 1), "%") for a in weight_arrays(pruned)], ", "))
end

analyze_magnitude_pruning()

# %% [markdown]
#=
**What the measurement shows**: up to half the weights went at a cost of 0.55 points (91.75% to 91.2%); 70% cost 3.7 points, 80% cost 11,
and 90% left 46.25%. A network of 22,000 parameters for a task of 32 dimensions has little to spare; large networks have
more. Global pruning beat pruning by layer up to 80%, and lost to it beyond: at 90% it took 68.6% of the first layer,
whose weights are larger (initialised at $1/\sqrt{32}$ against $1/\sqrt{128}$), and 95% of the others. The dense
bytes never moved from 88,104, nor did the time, 34.7 to 35.5 ms. In CSR the unpruned network took 176,220 bytes, twice
its dense size; the two met near 50%, and at 90% CSR took 19,548, 4.5 times fewer.
=#

# %% [markdown]
#=
### Fine-Tuning a Pruned Network

The trained network pruned globally by 80%, 90% and 95%, then trained for 150 more steps: with the masks applied after
each step, and without them.
=#

# %%
function analyze_fine_tuning()
	println("📊 Fine-Tuning After Pruning (150 steps)")
	println(rpad("Pruned", 8), lpad("Accuracy", 10), lpad("With masks", 12), lpad("Sparsity", 10),
		lpad("Without", 10), lpad("Sparsity", 10))
	for fraction in (0.8, 0.9, 0.95)
		pruned = magnitude_prune!(deepcopy(classifier_ps), fraction)
		masked, free = deepcopy(pruned), deepcopy(pruned)
		train!(classifier, masked, classifier_st; steps = 150, seed = 110, masks = weight_masks(masked))
		train!(classifier, free, classifier_st; steps = 150, seed = 110)
		percent(x) = string(round(100x; digits = 2), "%")
		println(rpad(percent(fraction), 8), lpad(percent(test_accuracy(classifier, pruned)), 10),
			lpad(percent(test_accuracy(classifier, masked)), 12), lpad(percent(sparsity(masked)), 10),
			lpad(percent(test_accuracy(classifier, free)), 10), lpad(percent(sparsity(free)), 10))
	end
end

analyze_fine_tuning()

# %% [markdown]
#=
**What the measurement shows**: with the masks, 150 steps took the network pruned by 80% to 92.65%, above the original
91.75%, and the one pruned by 90% from 46.25% back to 90.2%, still 90% sparse. At 95% they reached only 39.3%: too few
weights were left to learn back in 150 steps; pruning in several smaller steps, with training between, is the usual
remedy. Without the masks the accuracy came back as well, and the zeros went: 1.64%, 6.86% and 26.39% sparse after
training. Pruning without masks, followed by training, is not pruning.
=#

# %% [markdown]
#=
### Structured Pruning: Fewer Operations

The network with a fraction of each hidden layer's neurons removed: its parameters, its operations by Module 14's
`count_flops`, the time of a forward pass on 2,000 points, and its accuracy before and after 100 steps of fine-tuning.
=#

# %%
function analyze_structured_pruning()
	println("📊 Structured Pruning")
	println(rpad("Removed", 9), lpad("Parameters", 12), lpad("MFLOP", 8), lpad("Time (ms)", 11), lpad("Accuracy", 10),
		lpad("Fine-tuned", 12))
	for fraction in (0, 0.25, 0.5, 0.75, 0.9)
		model, ps = structured_prune(classifier, classifier_ps, fraction)
		time = measure_latency(() -> model(test_x, ps, classifier_st); warmup = 1, iterations = 5).median
		before = test_accuracy(model, ps)
		tuned = train!(model, deepcopy(ps), classifier_st; steps = 100, seed = 120)
		println(rpad(string(round(Int, 100fraction), "%"), 9), lpad(parameter_count(model), 12),
			lpad(round(count_flops(model, size(test_x)).flops / 1e6; digits = 1), 8), lpad(round(time; digits = 1), 11),
			lpad(string(round(100before; digits = 2), "%"), 10),
			lpad(string(round(100test_accuracy(model, tuned); digits = 2), "%"), 12))
	end
end

analyze_structured_pruning()

# %% [markdown]
#=
**What the measurement shows**: removing half the neurons of each hidden layer cut the parameters from 22,026 to 6,922 (the
matrix between the two hidden layers shrinks in both dimensions, to a quarter), the operations from 87.0 to 27.1 MFLOP,
and the time from 35.3 to 8.8 ms: 4.0 times faster, on the same dense product. The accuracy fell to 76.9%, and 100 steps
of fine-tuning brought it to 91.0%. With three quarters removed: 2,442 parameters, 2.8 ms, 12.6 times faster, and
90.15% after fine-tuning; with 90%, 81.1%. Where scattered zeros saved no time at any sparsity, removed neurons saved
it in proportion to the operations.
=#

# %% [markdown]
#=
### Low Rank: The Spectrum Decides

The middle layer's weight, $128 \times 128$, factorised at ranks from 4 to its break-even, 64: the share of its
singular values' energy kept, the layer's parameters, and the network's accuracy. Beside it, the share the same rank
keeps of the layer as initialised, before training.
=#

# %%
function analyze_low_rank()
	println("📊 Low Rank (the middle layer, 128 × 128)")
	trained = classifier_ps.layer_2.weight
	initial = first(setup(Xoshiro(101), new_classifier())).layer_2.weight
	energy(W, r) = (σ = svd(W).S; sum(abs2, σ[1:r]) / sum(abs2, σ))
	println(rpad("Rank", 6), lpad("Energy kept", 13), lpad("Untrained", 11), lpad("Parameters", 12),
		lpad("Accuracy", 10))
	println(rpad("full", 6), lpad("100%", 13), lpad("100%", 11), lpad(128 * 128 + 128, 12),
		lpad(string(round(100test_accuracy(classifier, classifier_ps); digits = 2), "%"), 10))
	for rank in (4, 8, 16, 32, 64)
		middle, mps = factorise(classifier.layers[2], classifier_ps.layer_2, rank)
		model = Sequential(classifier.layers[1], middle, classifier.layers[3])
		ps = (; layer_1 = classifier_ps.layer_1, layer_2 = mps, layer_3 = classifier_ps.layer_3)
		st = (; layer_1 = NamedTuple(), layer_2 = (; layer_1 = NamedTuple(), layer_2 = NamedTuple()),
			layer_3 = NamedTuple())
		println(rpad(rank, 6), lpad(string(round(100energy(trained, rank); digits = 1), "%"), 13),
			lpad(string(round(100energy(initial, rank); digits = 1), "%"), 11), lpad(parameter_count(middle), 12),
			lpad(string(round(100accuracy(first(model(test_x, ps, st)), test_labels); digits = 2), "%"), 10))
	end
end

analyze_low_rank()

# %% [markdown]
#=
**What the measurement shows**: at rank 16 the middle layer kept 43.7% of its singular values' energy and 4,224 of its 16,512
parameters, and the network kept its accuracy (91.65% against 91.75%); rank 8 gave 83.45%, rank 4, 49.5%. The energy
lost is not the accuracy lost: the directions left out carried little of what separates the classes. At rank 64, the
break-even, the two factors held the 16,512 parameters of the original. The untrained layer kept 37.7% at rank 16
against the trained one's 43.7%: 300 steps of training had concentrated its energy only a little.
=#

# %% [markdown]
#=
### Distillation: What the Teacher Adds

A student of 16 hidden neurons, $32 \to 16 \to 10$, 32 times fewer parameters than the trained network, trained for 400
steps on the same 128 points: from their labels alone, and from the teacher's logits at temperatures 1, 3 and 6
($\alpha = 0.7$). Few points make the case where a teacher has the most to give: it was trained on many.
=#

# %%
function analyze_distillation()
	println("📊 Distillation (a student of 16 hidden neurons, 128 training points)")
	points, labels = make_clouds(Xoshiro(130), 128)
	teacher_logits = first(classifier(points, classifier_ps, classifier_st))
	data(rng) = (points, labels)
	student = Sequential(Linear(32 => 16, relu), Linear(16 => 10))
	println("Teacher: ", parameter_count(classifier), " parameters, accuracy ",
		round(100test_accuracy(classifier, classifier_ps); digits = 2), "%; student: ", parameter_count(student),
		" parameters")
	for (name, loss) in (("Labels alone", nothing),
			("Teacher, T = 1", (z, x, y) -> distillation_loss(z, teacher_logits, y; temperature = 1)),
			("Teacher, T = 3", (z, x, y) -> distillation_loss(z, teacher_logits, y; temperature = 3)),
			("Teacher, T = 6", (z, x, y) -> distillation_loss(z, teacher_logits, y; temperature = 6)))
		results = map(131:133) do seed
			ps, st = setup(Xoshiro(seed), student)
			train!(student, ps, st; steps = 400, data, loss)
			accuracy(first(student(test_x, ps, st)), test_labels)
		end
		println(rpad(name, 18), "accuracy ", join([string(round(100a; digits = 2), "%") for a in results], ", "),
			" (three seeds), mean ", round(100sum(results) / 3; digits = 2), "%")
	end
end

analyze_distillation()

# %% [markdown]
#=
**What the measurement shows**: trained on the 128 points' labels alone, the student reached 78.6% on average over three
seeds (76.0% to 80.65%). The teacher's logits at $T = 1$ gave 83.07%; at $T = 3$, 88.12%; at $T = 6$, 88.67%, against
the teacher's 91.75%. The softened targets closed 10 of the 13 points between the student and the teacher, with 32
times fewer parameters, and without one more labelled point: what the teacher knew of the classes' likenesses, learned
from many points, reached the student through its second and third choices, which $T = 1$ mostly hides.
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again; then each compression on one trained chain: pruned by magnitude and fine-tuned with its masks,
its neurons removed, a layer factorised, and a student distilled, each run and measured.
=#

# %% test
function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_magnitude_prune()
	test_unit_structured_prune()
	test_unit_low_rank()
	test_unit_distillation_loss()
	println("Running integration scenarios...")
	model = Sequential(Linear(8 => 32, relu), Linear(32 => 32, relu), Linear(32 => 3))
	ps, st = setup(Xoshiro(40), model)
	x = randn(Xoshiro(41), Float32, 8, 64)
	labels = [argmax(view(x, 1:3, j)) for j in 1:64]
	optimiser = setup(Adam(0.01f0), ps)
	for _ in 1:150
		_, (gradient,) = value_and_gradient(p -> cross_entropy_loss(first(model(x, p, st)), labels), ps)
		update!(optimiser, ps, gradient)
	end
	trained = deepcopy(ps)
	magnitude_prune!(ps, 0.8)
	pruned_sparsity = sparsity(ps)
	masks = weight_masks(ps)
	for _ in 1:20
		_, (gradient,) = value_and_gradient(p -> cross_entropy_loss(first(model(x, p, st)), labels), ps)
		update!(optimiser, ps, gradient)
		apply_masks!(ps, masks)
	end
	@assert sparsity(ps) == pruned_sparsity >= 0.79 "Still pruned after fine-tuning"
	println("  ✓ Pruned by magnitude and fine-tuned, as sparse as when pruned")
	smaller, sps = structured_prune(model, trained, 0.5)
	@assert parameter_count(smaller) < 0.6 * parameter_count(model) && size(first(smaller(x, sps, st))) == (3, 64)
	middle, mps = factorise(model.layers[2], trained.layer_2, 8)
	@assert size(first(middle(randn(Float32, 32, 4), mps, setup(Xoshiro(0), middle)[2]))) == (32, 4)
	println("  ✓ Neurons removed, a layer factorised")
	teacher = first(model(x, trained, st))
	student = Sequential(Linear(8 => 4, relu), Linear(4 => 3))
	sps, sst = setup(Xoshiro(42), student)
	first_loss = distillation_loss(first(student(x, sps, sst)), teacher, labels)[]
	optimiser = setup(Adam(0.01f0), sps)
	for _ in 1:100
		_, (gradient,) = value_and_gradient(p -> distillation_loss(first(student(x, p, sst)), teacher, labels), sps)
		update!(optimiser, sps, gradient)
	end
	@assert distillation_loss(first(student(x, sps, sst)), teacher, labels)[] < first_loss "The student learns"
	println("  ✓ A student distilled")
	println("🎉 ALL TESTS PASSED! Module 16 is complete.")
end

test_module()

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: Which Axis?

**Question**: a paper reports "90% compression" of a model by magnitude pruning. What would you ask before believing
the model is smaller or faster?

**Consider**:
- Stored how? Dense, the zeros take their bytes; in CSR, 8 bytes a nonzero: 📊 measured where that pays
- Run how? A dense product multiplies zeros; sparse kernels win only at high sparsity, and on processors that support
  them (the textbook's 10.4.2: NVIDIA's 2:4 pattern, two zeros in every four)
- 📊's time of the dense forward pass did not move

### Question 2: Structured or Not

**Question**: at the same fraction of parameters removed, which kept more accuracy in 📊, and which saved time? Why the
difference?

**Consider**:
- Unstructured pruning chooses each weight; structured pruning must remove a whole neuron, good weights with bad
- Structured pruning's matrices are smaller: every dense kernel runs faster on them
- Fine-tuning recovers much of either; the masks keep the zeros, and nothing needs to keep removed neurons out

### Question 3: Low Rank

**Question**: the network kept its accuracy at rank 16 with 44% of the middle layer's energy. Why can so much energy
go, and what does the untrained column say about where low rank works?

**Consider**:
- A random matrix spreads its energy over all its singular values; training puts structure in a few directions, and
  300 steps had put little: compare the two columns
- The break-even rank of a square matrix is half its size: rank 64 of 128 saves nothing
- Large language models' updates are often of low rank: LoRA trains two thin matrices in place of the change to one

### Question 4: The Teacher

**Question**: when does distillation help most, and why does $T^2$ matter when the temperature changes?

**Consider**:
- Few labelled points, and a teacher trained on many: the soft targets carry what the points cannot
- Without $T^2$, the soft term's gradient falls as $1/T^2$: at $T = 10$, the teacher is a hundred times quieter
- A student cannot learn what it has no capacity to represent: 16 neurons are a bound

After these, consider: what surprised you most? Which trade-offs did you meet: sparsity or structure, rank or
accuracy, a teacher or more data?
=#

# %% [markdown]
#=
## ⭐ Aha Moment: Most Weights Can Go

**What you built:** pruning by magnitude and by neuron, low-rank factors, and distillation.

**Why it matters:** nine in ten of the trained network's weights set to zero, and 150 steps of training with the
masks, give back almost all it did.
=#

# %%
function demo_compression()
	println("🎯 AHA MOMENT: Most Weights Can Go")
	pruned = magnitude_prune!(deepcopy(classifier_ps), 0.9)
	println("All ", sum(length, weight_arrays(classifier_ps)), " weights:        accuracy ",
		round(100test_accuracy(classifier, classifier_ps); digits = 2), "%")
	println("A tenth of them, ", count(!iszero, reduce(vcat, vec.(weight_arrays(pruned)))), ": accuracy ",
		round(100test_accuracy(classifier, pruned); digits = 2), "%")
	train!(classifier, pruned, classifier_st; steps = 150, seed = 110, masks = weight_masks(pruned))
	full, kept = first(classifier(test_x, classifier_ps, classifier_st)), first(classifier(test_x, pruned, classifier_st))
	same = count(j -> argmax(view(full, :, j)) == argmax(view(kept, :, j)), axes(full, 2))
	println("The same tenth, trained:  accuracy ", round(100accuracy(kept, test_labels); digits = 2), "%; ", same, " of ",
		length(test_labels), " points given the class the full network gives")
	println("✨ Nine weights in ten set to zero, and a little training gave back what they did!")
end

demo_compression()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Compression

Congratulations! You have removed most of a network and kept what it does.

### Key Accomplishments
- `weight_arrays`, `sparsity` and `magnitude_prune!`, global or layer by layer; `weight_masks` and `apply_masks!`
- `structured_prune`, which removes neurons and the columns that read them
- `low_rank` and `factorise`, by the singular value decomposition, with the break-even rank enforced
- `distillation_loss`, with the factor $T^2$, differentiable through Module 06's autograd
- All tests pass (`test_module()`), up to each compression run on one trained chain

### Systems Insights Discovered
- **Magnitude pruning**: half the weights went for 0.55 points; 90% left 46.25%; the dense bytes and the time never moved, and CSR paid from about 50%
- **Fine-tuning**: with the masks, 90% sparse went back to 90.2% in 150 steps; without them, the zeros went
- **Structured pruning**: half the neurons removed: 4.0 times faster, and 91.0% after fine-tuning
- **Low rank**: rank 16 of 128 kept the accuracy with a quarter of the layer's parameters and 44% of its energy
- **Distillation**: a student 32 times smaller went from 78.6% to 88.67% with the teacher's softened logits

### Ready for Next Steps
You can now make a network smaller in three ways, and say which quantity each changed.

**Next**: Module 17 makes the products themselves fast, where Module 14 found your framework 200 times below the
machine's peak.
=#
