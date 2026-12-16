# Module 05 of Spinther: DataLoader.
# The source of notebooks/05_dataloader.ipynb, src/dataloader.jl and test/modules/05_dataloader.jl, written from it by
# scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 05: DataLoader

Welcome to Module 05! You are about to build what feeds a network during training: datasets that serve one sample at
a time, and a loader that gathers them into shuffled batches.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 05: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: Tensors (Module 01), activations (Module 02), layers (Module 03) and losses (Module 04).
**You'll Build**: The `Dataset` interface, `TensorDataset` for data in memory, a `DataLoader` that batches and
shuffles, and augmentations that flip and crop images.
**You'll Enable**: Training: Module 08's loop takes its batches from your loader, epoch after epoch.

**Connection Map**:
```
Losses (Module 04) → DataLoader → Autograd (Module 06) → Optimizers (Module 07) → Training (Module 08)
                     (batches)
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Understand the pipeline: one sample, then a batch, then training
2. Write the `Dataset` interface and `TensorDataset`, whose samples are views, not copies
3. Write a `DataLoader` that batches and shuffles, through Julia's iteration protocol
4. Write augmentations, a random flip and a random crop, and chain them with `∘`
5. Measure where the time and the memory of loading go
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/05_dataloader.ipynb`.
**Building Side:** The same code is in the package, in `src/dataloader.jl`.

```julia
using Spinther   # Dataset, TensorDataset, DataLoader, RandomHorizontalFlip, RandomCrop, and Modules 01 to 04
```

**Why this matters:**
- **Learning:** the whole of data loading in one module: what a sample is, what a batch is, what shuffling costs
- **Building:** Module 08's training loop is `for (x, y) in loader`, with your loader
- **Comparison:** the same design as Julia's libraries: MLUtils.jl's `DataLoader(data; batchsize, shuffle, rng)`, which
  Flux uses, and its `numobs` and `getobs`, whose names Spinther takes
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: Module 01 (Tensor): a sample is an array.

**External Dependencies**: `Random`, Julia's standard library of random numbers, for `randperm` and the random
generators that make shuffling reproducible.

**Spinther Dependencies**: `Linear`, `Sequential`, `setup` and `testmode` of Module 03, `relu` of Module 02 and
`cross_entropy_loss` of Module 04, which this module's tests feed with batches; all from the package, so that this
module works whether or not you finished those.

**Dependency Flow**:
```
Module 01 (Tensor) → Module 05 (DataLoader) → Module 08 (Training)
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **7.5.3 Data loading** (p. 338): the Dataset, which says what a sample is, apart from the DataLoader, which
  brings samples to the model in batches.
- **5.4.4.1 Mini-batch gradient updates** (p. 213): why a network learns from batches, not from one example at a
  time.
- **8.4.2 Data pipeline** (p. 382): the stages from storage to the accelerator, with augmentation and collation
  into batches in 8.4.2.2 (p. 383).
- **4.10.4 The dataloader** (p. 163) and **8.6.2 Data prefetching and overlapping** (p. 395): when preparing the
  data, not the model, sets the pace, and the worker processes and prefetching this module leaves out.
=#

# %%
using Spinther: Linear, Sequential, setup, testmode, relu, cross_entropy_loss
using Random

# %% export
using Random: AbstractRNG, Xoshiro, default_rng, randperm

export Dataset, numobs, getobs, TensorDataset, DataLoader, collate
export RandomHorizontalFlip, pad_image, random_crop_region, RandomCrop

# %% [markdown]
#=
## 💡 Introduction: Understanding the Data Pipeline

Before writing anything, follow what happens when a network "eats" data. Take 50,000 images of cats and dogs:

| Stage | Component | What it does | Memory and input/output |
|:---|:---|:---|:---|
| **1. One sample** | `Dataset` | gives sample $i$: `dataset[i]` | a view of memory, or a file read when asked |
| **2. An order** | `randperm` | an order of the indices $\pi = [\pi_1, \dots, \pi_N]$ | $N$ integers, 8 bytes each |
| **3. A batch** | `DataLoader` | takes $B$ samples in that order and stacks them | one new array a batch |

**One sample at a time (Dataset)**: a network cannot take 50,000 files at once; it needs "give me image 1,247".

**A batch at a time (DataLoader)**: a GPU is a parallel machine: 32 images at once take far less than 32 times one.

**Memory**: a dataset backed by files reads each sample when asked. `TensorDataset` instead holds its arrays in
memory, and the loader adds one batch at a time. Stacking a batch copies its samples: the batch is a new array.

**Variety**: shuffling changes the order of the samples, and which samples share a batch, each epoch. It removes the
effects of an order; it does not by itself prevent overfitting.
=#

# %% [markdown]
#=
## 📐 Foundations: The Dataset Abstraction

A dataset gives samples, however it keeps them: in memory, in files, in a database, or made when asked. In Julia an
interface is a set of functions that a type gives methods for: a dataset is a subtype of `Dataset` with two.

| Function | Returns | What it promises |
|:---|:---|:---|
| `length(dataset)` | the number of samples $N$ | the loader cuts $N$ into $\lceil N / B \rceil$ batches |
| `dataset[i]` | sample $i$, for $1 \le i \le N$ | any sample, in any order |

`dataset[i]` is Julia's `getindex(dataset, i)`. Samples are numbered from 1, as Julia's arrays are, and `dataset[end]`
is the last sample once a dataset says where it ends: `lastindex`. (TinyTorch's datasets take $-1$ for the last
sample, as Python's lists do; in Julia that is `end`.)

**Connection to systems**: the interface separates *how data is kept* from *how it is asked for*, so that the loader
works the same with an array in memory and with a million files, and caching, prefetching and parallel loading can
be added behind it.

### The Dataset Interface

Julia has no abstract methods: a subtype of `Dataset` that forgets `length` gets a `MethodError` when it is first
asked for it. What the abstract type gives every dataset is its indices: `firstindex` is 1, given, and `lastindex` is
yours, so that `dataset[end]` works for every dataset at once.
=#

# %% export
"""
    Dataset

A dataset: a subtype gives `Base.length(dataset)`, its number of samples, and `Base.getindex(dataset, i)`, its sample
`i`, for `i` from 1 to `length(dataset)`. Every dataset then has `dataset[end]`, its last sample.
"""
abstract type Dataset end

Base.firstindex(::Dataset) = 1

"""
    lastindex(dataset::Dataset)

The index of the last sample of `dataset`, which `dataset[end]` asks for.

TODO: Return the index of the last sample.

EXAMPLE:
```julia
julia> lastindex(dataset)   # a dataset of 100 samples
100
```

HINT: Samples are numbered from 1.
"""
function Base.lastindex(dataset::Dataset)
	# BEGIN SOLUTION
	return length(dataset)
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: The Dataset Interface

**What we're testing**: a dataset of its own gives its samples and its last one; one that forgets `length` fails
**Why it matters**: every dataset of this course, and the loader, rely on these two functions
**Expected**: `dataset[end]` is the last sample; a `MethodError` for a dataset with no `length`
=#

# %% test
using Random: Xoshiro

"""A dataset of `size` samples, each the string "item_i": the interface, and nothing else."""
struct ItemDataset <: Dataset
	size::Int
end

Base.length(dataset::ItemDataset) = dataset.size
Base.getindex(dataset::ItemDataset, i::Integer) = "item_$(i)"

"""A dataset that forgets its length."""
struct ForgetfulDataset <: Dataset end

function test_unit_dataset()
	println("🧪 Unit Test: The Dataset Interface...")
	dataset = ItemDataset(10)
	@assert length(dataset) == 10 && dataset[1] == "item_1" && dataset[10] == "item_10"
	@assert dataset[end] == "item_10" "dataset[end] is the last sample"
	@assert (firstindex(dataset), lastindex(dataset)) == (1, 10)
	forgot = try
		length(ForgetfulDataset())
		false
	catch error
		error isa MethodError
	end
	@assert forgot "A dataset with no length method has no length"
	println("✅ The Dataset interface works correctly!")
end

test_unit_dataset()

# %% [markdown]
#=
## 🏗️ TensorDataset: When Data Lives in Memory

Now the most common dataset: data already in arrays, such as MNIST, which fits in memory. `TensorDataset` takes
several arrays, features and labels, and serves sample $i$ of each together.

### The Batch Is the Last Dimension

In Spinther, as in Module 03's layers, the samples of an array are along its **last** dimension: features are a
$D \times N$ matrix, one column a sample; images $H \times W \times C \times N$; labels a vector of $N$.

| Sample $i$ | Features $\mathbf{X} \in \mathbb{R}^{3 \times N}$ | Labels $\mathbf{y}$ | `dataset[i]` |
|:---:|:---:|:---:|:---|
| **1** | column $[1.2, 3.4, 5.6]$ | $1$ (cat) | $(\mathbf{X}[:, 1], y_1)$ |
| **2** | column $[2.1, 4.3, 6.5]$ | $2$ (dog) | $(\mathbf{X}[:, 2], y_2)$ |
| $\vdots$ | $\vdots$ | $\vdots$ | $\vdots$ |
| **$N$** | column $N$ | $y_N$ | $(\mathbf{X}[:, N], y_N)$ |

Julia keeps an array column by column, so a sample, one column, is a block of memory of its own. (TinyTorch puts the
samples along the first dimension, NumPy's rows, which NumPy keeps row by row: the same idea, the other way round.)
Julia's datasets agree: MLDatasets.jl gives MNIST's training images as an array of $28 \times 28 \times 60{,}000$.

### A Sample Is a View

Two functions name what an array of samples is, as MLUtils.jl names them:
- `numobs(a)`, its number of samples: the size of its last dimension. Given.
- `getobs(a, i)`, its sample `i`: for a vector, its element; for any other array, the slice at `i` along its last
  dimension, `selectdim(a, ndims(a), i)`. Yours.

`selectdim` returns a **view**: an array that reads the memory of `a`, with nothing copied. A sample costs nothing to
take, however large; the copy is made once, when the loader stacks a batch. (TinyTorch's `TensorDataset` copies each
sample: NumPy can make views too, but its sample is then wrapped in a new `Tensor`.)

The checks are given: at least one array, and every array with the same number of samples. Write the rest.
=#

# %% export
"""
    numobs(a::AbstractArray)

The number of samples of `a`: the size of its last dimension, as the batch is last.
"""
numobs(a::AbstractArray) = size(a, ndims(a))

"""
    getobs(a::AbstractArray, i)

Sample `i` of `a`: for a vector, its element `a[i]`; otherwise the slice at `i` along the last dimension, a view of
`a`, with nothing copied.

TODO: Return sample `i` of `a`.

APPROACH:
1. A vector (`ndims(a) == 1`): return `a[i]`, a number
2. Otherwise: `selectdim(a, ndims(a), i)`

EXAMPLE:
```julia
julia> getobs(Float32[1 3 5; 2 4 6], 2)
2-element view(::Matrix{Float32}, :, 2) with eltype Float32:
 3.0
 4.0
```
"""
function getobs(a::AbstractArray, i::Integer)
	# BEGIN SOLUTION
	return ndims(a) == 1 ? a[i] : selectdim(a, ndims(a), i)
	# END SOLUTION
end

"""
    TensorDataset(arrays...)

A dataset of arrays with the same number of samples, along their last dimensions: sample `i` is the tuple of sample
`i` of each array, views of them.

EXAMPLE:
```julia
julia> dataset = TensorDataset(Float32[1 3 5; 2 4 6], [1, 2, 1]);

julia> length(dataset), dataset[2]
(3, (Float32[3.0, 4.0], 2))
```
"""
struct TensorDataset{T <: Tuple} <: Dataset
	arrays::T
	function TensorDataset(arrays::AbstractArray...)
		isempty(arrays) && throw(ArgumentError("TensorDataset needs at least one array"))
		n = numobs(first(arrays))
		for (k, a) in enumerate(arrays)
			numobs(a) == n || throw(DimensionMismatch(
				"TensorDataset needs arrays with the same number of samples\n" *
				"  ❌ Array 1 has $(n) samples, array $(k) has $(numobs(a))\n" *
				"  💡 The samples are along the last dimension: features are (features, samples), labels a vector\n" *
				"  🔧 Check the sizes: size(features) = $(size(first(arrays))), size(array $(k)) = $(size(a))"))
		end
		return new{typeof(arrays)}(arrays)
	end
end

"""
    length(dataset::TensorDataset)

The number of samples of `dataset`.

TODO: Return the number of samples of its first array, `dataset.arrays`: all have the same.
"""
function Base.length(dataset::TensorDataset)
	# BEGIN SOLUTION
	return numobs(first(dataset.arrays))
	# END SOLUTION
end

"""
    getindex(dataset::TensorDataset, i)

Sample `i` of `dataset`: a tuple with sample `i` of each of its arrays.

TODO: Check that `i` is a sample, then return the tuple.

APPROACH:
1. `1 <= i <= length(dataset)`, or `throw(BoundsError(dataset, i))`, Julia's error for an index out of range
2. `map(a -> getobs(a, i), dataset.arrays)`: `map` of a tuple gives a tuple

EXAMPLE:
```julia
julia> TensorDataset(Float32[1 3 5; 2 4 6], [1, 2, 1])[3]
(Float32[5.0, 6.0], 1)
```
"""
function Base.getindex(dataset::TensorDataset, i::Integer)
	# BEGIN SOLUTION
	1 <= i <= length(dataset) || throw(BoundsError(dataset, i))
	return map(a -> getobs(a, i), dataset.arrays)
	# END SOLUTION
end

Base.show(io::IO, dataset::TensorDataset) =
	print(io, "TensorDataset of ", length(dataset), " samples: ", join((summary(a) for a in dataset.arrays), ", "))

# %% [markdown]
#=
### 🧪 Unit Test: TensorDataset

**What we're testing**: the number of samples, a sample of each array, the last one, views, out of range, sizes that
differ
**Why it matters**: the dataset of all data held in memory
**Expected**: `(column 2, label 2)`; a view that copies nothing; a `BoundsError` for sample 10; an error for 2 against
3 samples
=#

# %% test
function test_unit_tensordataset()
	println("🧪 Unit Test: TensorDataset...")
	features = Float32[1 3 5; 2 4 6]   # 3 samples of 2 features, one column each
	labels = [1, 2, 1]
	dataset = TensorDataset(features, labels)
	@assert length(dataset) == 3
	x, y = dataset[2]
	@assert x == Float32[3, 4] && y == 2
	@assert dataset[end] == (Float32[5, 6], 1)
	@assert x isa SubArray && parent(x) === features "A sample is a view of the array, not a copy"
	images = rand(Xoshiro(1), Float32, 4, 4, 3, 5)
	@assert size(TensorDataset(images)[5][1]) == (4, 4, 3) && TensorDataset(images)[5][1] == images[:, :, :, 5]
	refused(f, kind) = try
		f()
		false
	catch error
		error isa kind
	end
	@assert refused(() -> dataset[10], BoundsError) && refused(() -> dataset[0], BoundsError)
	@assert refused(() -> TensorDataset(Float32[1 3; 2 4], [1, 2, 1]), DimensionMismatch)
	@assert refused(() -> TensorDataset(), ArgumentError)
	println("✅ TensorDataset works correctly!")
end

test_unit_tensordataset()

# %% [markdown]
#=
## 🏗️ DataLoader: The Batch Factory

Now the loader, which turns samples into the batches a network takes.

### From Samples to a Batch

A batch stacks its samples along a new last dimension, as Module 03's layers expect:

$$\text{samples } (\mathbf{x}_i, y_i) \in \mathbb{R}^{3} \times \{1, \dots, C\}, \qquad
\text{batch of } B = 2: \;
\mathbf{X} = \begin{bmatrix} \mathbf{x}_1 & \mathbf{x}_2 \end{bmatrix} \in \mathbb{R}^{3 \times 2},
\quad \mathbf{y} = [y_1, y_2]$$

| Step | Operation | In | Out |
|:---|:---|:---|:---|
| **1. Samples** | `[dataset[i] for i in indices]` | $B$ indices | $B$ tuples, of views |
| **2. Collation** | `stack(s[1] for s in samples)` | $B$ arrays of size $(D_1, \dots, D_k)$ | one array of $(D_1, \dots, D_k, B)$ |

Julia's `stack` puts the new dimension last, which is where Spinther wants the batch; it keeps the element type, so
`Float32` features stay `Float32` and integer labels stay integers, a vector of $B$ classes for `cross_entropy_loss`.

### Shuffling

| Order | Epoch 1 | Epoch 2 | Gradients |
|:---|:---|:---|:---|
| **In order** (`shuffle = false`) | $[s_1, s_2], [s_3, s_4], [s_5, s_6]$ | the same | the same batches, in the same order, each epoch |
| **Shuffled** (`shuffle = true`) | $[s_3, s_1], [s_4, s_2], [s_6, s_5]$ | $[s_2, s_5], [s_1, s_6], [s_3, s_4]$ | new batches each epoch |

Shuffling reorders **indices**, never the data: `randperm(rng, N)`, a random order of $1, \dots, N$, made by the
Fisher-Yates algorithm, which walks the indices once and swaps each with one chosen at random among those not yet
placed. In order, the indices are `1:N`, a range: Julia keeps it as two numbers, with no array at all.

**Reproducible.** The loader keeps its own random generator, `rng`: two loaders made with `Xoshiro(42)` give the same
batches, and one loader gives a new order each epoch, as its generator moves on. (TinyTorch shuffles with Python's
global generator, which every other part of a program also draws from.)

### The Iteration Protocol

`for batch in loader` is, in Julia, calls of `iterate`:

```julia
next = iterate(loader)               # the first batch, and a state
while next !== nothing
    batch, state = next
    # ... the body of the loop ...
    next = iterate(loader, state)    # the next batch, from the state
end
```

`iterate(loader)` starts an epoch, and is where the order is drawn; `iterate(loader, state)` gives the batch after
the one the state points to, or `nothing` when the epoch is over. Here the state is the order of the epoch and the
position of the next batch in it. Nothing is computed ahead: one batch exists at a time.

The constructor is given, with its check of `batch_size`. Write the number of batches, the collation and `iterate`.
=#

# %% export
"""
    DataLoader(dataset; batch_size = 1, shuffle = false, rng = Random.default_rng())

Batches of `dataset`, `batch_size` samples each but the last, which may be smaller, through `for batch in loader`:
each batch is a tuple of arrays, the samples stacked along a last dimension. With `shuffle`, each epoch takes the
samples in a new order, drawn from `rng`.

EXAMPLE:
```julia
julia> loader = DataLoader(TensorDataset(rand(Float32, 2, 5), [1, 2, 1, 2, 1]); batch_size = 2);

julia> [size(x) for (x, y) in loader]
3-element Vector{Tuple{Int64, Int64}}:
 (2, 2)
 (2, 2)
 (2, 1)
```
"""
struct DataLoader{D <: Dataset, R <: AbstractRNG}
	dataset::D
	batch_size::Int
	shuffle::Bool
	rng::R
	function DataLoader(dataset::Dataset; batch_size::Integer = 1, shuffle::Bool = false, rng::AbstractRNG = default_rng())
		(batch_size isa Bool || batch_size < 1) && throw(ArgumentError(
			"Invalid batch size: $(batch_size)\n" *
			"  ❌ batch_size must be a positive integer\n" *
			"  💡 It is the number of samples a batch takes\n" *
			"  🔧 Common values: 32, 64, 128"))
		return new{typeof(dataset), typeof(rng)}(dataset, batch_size, shuffle, rng)
	end
end

"""
    length(loader::DataLoader)

The number of batches of an epoch: the last, partial batch counts.

TODO: Divide the number of samples by the batch size, rounding up.

EXAMPLE:
```julia
julia> length(DataLoader(TensorDataset(Float32[1 2 3 4 5]); batch_size = 2))   # batches of 2, 2 and 1
3
```

HINT: Julia's `cld(a, b)` divides and rounds up: `cld(5, 2) == 3`.
"""
function Base.length(loader::DataLoader)
	# BEGIN SOLUTION
	return cld(length(loader.dataset), loader.batch_size)
	# END SOLUTION
end

"""
    collate(samples)

One batch from a vector of samples, each a tuple of arrays or numbers: a tuple whose element `j` stacks element `j` of
every sample along a new last dimension.

TODO: Stack the samples, element by element.

APPROACH:
1. No samples: return `()`
2. For each position `j` from 1 to `length(first(samples))`: `stack(s[j] for s in samples)`
3. Return them as a tuple: `ntuple(j -> ..., length(first(samples)))`

EXAMPLE:
```julia
julia> collate([(Float32[1, 2], 1), (Float32[3, 4], 2)])
(Float32[1.0 3.0; 2.0 4.0], [1, 2])
```
"""
function collate(samples::AbstractVector)
	# BEGIN SOLUTION
	isempty(samples) && return ()
	return ntuple(j -> stack(s[j] for s in samples), length(first(samples)))
	# END SOLUTION
end

"""
    iterate(loader::DataLoader[, state])

The first batch of an epoch and its state, or the batch after the one `state` points to; `nothing` when the epoch is
over. The state is `(order, start)`: the order of the samples of the epoch, and the position in it of the next batch.

TODO: Start an epoch, or go on with it, and give the next batch.

APPROACH:
1. With no state, a new epoch: its order is `randperm(loader.rng, n)` with `shuffle`, otherwise `1:n`, for `n`
   samples; it starts at 1
2. `start > length(order)`: the epoch is over, return `nothing`
3. `stop = min(start + loader.batch_size - 1, length(order))`
4. The batch: `collate([loader.dataset[i] for i in view(order, start:stop)])`
5. Return `(batch, (order, stop + 1))`

EXAMPLE:
```julia
julia> loader = DataLoader(TensorDataset(Float32[10 20 30]); batch_size = 2);

julia> first(loader)   # iterate(loader), without its state
(Float32[10.0 20.0],)
```
"""
function Base.iterate(loader::DataLoader, state = nothing)
	# BEGIN SOLUTION
	if state === nothing
		n = length(loader.dataset)
		order = loader.shuffle ? randperm(loader.rng, n) : (1:n)
		start = 1
	else
		order, start = state
	end
	start > length(order) && return nothing
	stop = min(start + loader.batch_size - 1, length(order))
	batch = collate([loader.dataset[i] for i in view(order, start:stop)])
	return batch, (order, stop + 1)
	# END SOLUTION
end

Base.show(io::IO, loader::DataLoader) =
	print(io, "DataLoader of ", length(loader.dataset), " samples: ", length(loader), " batches of ", loader.batch_size,
		loader.shuffle ? ", shuffled" : "")

# %% [markdown]
#=
### 🧪 Unit Test: DataLoader

**What we're testing**: the number of batches, their sizes, the last one smaller, the samples in order, all samples
in a shuffled epoch, sizes that are not batch sizes
**Why it matters**: every batch of training comes from here
**Expected**: 3 batches of 2, 2 and 1 samples; features $(2, 2)$ and labels $(2,)$; an error for a batch size of 0
=#

# %% test
function test_unit_dataloader()
	println("🧪 Unit Test: DataLoader...")
	features = Float32[1 3 5 7 9; 2 4 6 8 10]   # 5 samples
	labels = [1, 2, 1, 2, 1]
	dataset = TensorDataset(features, labels)
	loader = DataLoader(dataset; batch_size = 2)
	@assert length(loader) == 3 "cld(5, 2) = 3"
	batches = collect(loader)
	@assert length(batches) == 3
	@assert size(batches[1][1]) == (2, 2) && size(batches[1][2]) == (2,)
	@assert size(batches[3][1]) == (2, 1) && size(batches[3][2]) == (1,) "The last batch is smaller"
	@assert batches[1] == (Float32[1 3; 2 4], [1, 2]) "In order, the first batch is samples 1 and 2"
	@assert eltype(batches[1][1]) == Float32 && eltype(batches[1][2]) == Int
	shuffled = only(collect(DataLoader(dataset; batch_size = 5, shuffle = true, rng = Xoshiro(1))))
	@assert sort(collect(eachcol(shuffled[1]))) == collect(eachcol(features)) "A shuffled epoch has every sample once"
	@assert collate([]) == ()
	refused(batch_size) = try
		DataLoader(dataset; batch_size)
		false
	catch error
		error isa ArgumentError || error isa TypeError
	end
	@assert all(refused, (0, -1, true, 1.5)) "A batch size is a positive integer"
	println("✅ DataLoader works correctly!")
end

test_unit_dataloader()

# %% [markdown]
#=
### 🧪 Unit Test: Reproducible Shuffling

**What we're testing**: two loaders with the same seed, two with different seeds, two epochs of one loader
**Why it matters**: an experiment must give the same result when run again, and each epoch must still be new
**Expected**: the same batches with the same seed, different ones with another seed and in the next epoch
=#

# %% test
function test_unit_dataloader_deterministic()
	println("🧪 Unit Test: Reproducible Shuffling...")
	dataset = TensorDataset(Float32.(reshape(1:16, 2, 8)), collect(1:8))
	epoch(loader) = reduce(vcat, [y for (x, y) in loader])   # the order of the samples in an epoch
	@assert epoch(DataLoader(dataset; batch_size = 2, shuffle = true, rng = Xoshiro(42))) ==
		epoch(DataLoader(dataset; batch_size = 2, shuffle = true, rng = Xoshiro(42))) "The same seed gives the same batches"
	@assert epoch(DataLoader(dataset; batch_size = 2, shuffle = true, rng = Xoshiro(42))) !=
		epoch(DataLoader(dataset; batch_size = 2, shuffle = true, rng = Xoshiro(123)))
	loader = DataLoader(dataset; batch_size = 2, shuffle = true, rng = Xoshiro(7))
	first_epoch, second_epoch = epoch(loader), epoch(loader)
	@assert first_epoch != second_epoch "Each epoch takes a new order"
	@assert sort(first_epoch) == sort(second_epoch) == 1:8
	println("✅ Reproducible shuffling works correctly!")
end

test_unit_dataloader_deterministic()

# %% [markdown]
#=
## 🏗️ Data Augmentation: Variety From the Same Samples

Augmentation is one of the most effective ways to make a model generalise: random changes of each sample, each time
it is served, so that the model learns what does not change.

| Training | What the model sees of sample $i$ | What it learns | Result |
|:---|:---|:---|:---|
| **Without augmentation** | the same image every epoch | where each pixel is | high training accuracy, lower validation accuracy |
| **With augmentation** | flipped, shifted, cropped variants | what stays when they change | better on images it has not seen |

### One Layout for an Image

An image is a matrix $(H, W)$, grey, or an array $(H, W, C)$, with $C$ colour channels; a batch of them adds $N$
last: $(H, W, C, N)$. Height and width first, then channels, then the batch: one layout, which Flux's convolutions use
too. (TinyTorch accepts $(C, H, W)$ and $(H, W, C)$ and has to guess which from the size of the first dimension; with
one layout, nothing is guessed.)

| Transform | What happens to a pixel | Size | What the model learns to ignore |
|:---|:---|:---|:---|
| **Random horizontal flip** | column $x \mapsto W + 1 - x$ | unchanged | left and right: animals, vehicles, scenes |
| **Random crop** | $(y, x) \mapsto (y + \delta_y, x + \delta_x)$ | $(H + 2p, W + 2p) \to (H, W)$ | a small shift |

> **Important:** augmentation is for **training** only. Evaluation must give the same answer every time: no random
> transform.

### Random Horizontal Flip

With probability $p$, reverse the columns: `reverse(x; dims = 2)`, the width. It is right for cats and cars, wrong for
digits and text, where a reversed 2 is not a 2. The flip keeps its own random generator, as the loader does. The check
of $p$ is given; write the flip.
=#

# %% export
"""
    RandomHorizontalFlip(p = 0.5; rng = Random.default_rng())

A transform that reverses the columns of an image, `(H, W)` or `(H, W, C)`, with probability `p`.

EXAMPLE:
```julia
julia> RandomHorizontalFlip(1.0)([1 2 3; 4 5 6])   # p = 1: always
2×3 Matrix{Int64}:
 3  2  1
 6  5  4
```
"""
struct RandomHorizontalFlip{R <: AbstractRNG}
	p::Float32
	rng::R
	function RandomHorizontalFlip(p::Real = 0.5; rng::AbstractRNG = default_rng())
		0 <= p <= 1 || throw(ArgumentError(
			"Invalid flip probability: $(p)\n" *
			"  ❌ p must be between 0 and 1\n" *
			"  💡 p is the probability of flipping: 0.5 flips half the images\n" *
			"  🔧 Common values: 0 (never), 0.5 (the usual), 1 (always)"))
		return new{typeof(rng)}(Float32(p), rng)
	end
end

"""
    (flip::RandomHorizontalFlip)(x)

`x` with its columns reversed, with probability `flip.p`; otherwise `x` itself.

TODO: Draw a number in [0, 1) and flip when it is below `p`.

APPROACH:
1. `rand(flip.rng) < flip.p`: flip
2. Flipping is `reverse(x; dims = 2)`: the width is the second dimension
3. Otherwise return `x`

HINT: `rand(rng)` is in [0, 1), so `p = 0` never flips and `p = 1` always does.
"""
function (flip::RandomHorizontalFlip)(x::AbstractArray)
	ndims(x) in (2, 3) || throw(ArgumentError(
		"RandomHorizontalFlip takes one image, (H, W) or (H, W, C)\n" *
		"  ❌ An array of size $(size(x))\n" *
		"  💡 Transforms take one sample: the dataset applies them as it serves each sample\n" *
		"  🔧 Apply it to getobs(images, i), not to the batch"))
	# BEGIN SOLUTION
	return rand(flip.rng) < flip.p ? reverse(x; dims = 2) : x
	# END SOLUTION
end

# %% [markdown]
#=
### Padding an Image for Random Cropping

To crop at random and keep the size, first add $p$ rows and columns of zeros on each side; a crop of the original
size then falls a little shifted:

$$\mathbf{I} \in \mathbb{R}^{H \times W} \;\longrightarrow\; \mathbf{I}_{\text{pad}} \in \mathbb{R}^{(H + 2p) \times
(W + 2p)}, \qquad \mathbf{I}_{\text{pad}}[y, x] = \begin{cases} \mathbf{I}[y - p, x - p] & \text{if } p < y \le H + p
\text{ and } p < x \le W + p \\ 0 & \text{otherwise} \end{cases}$$

| Image | Size | Padded | Channels |
|:---|:---|:---|:---|
| **Grey** | $(H, W)$ | $(H + 2p, W + 2p)$ | none |
| **Colour** | $(H, W, C)$ | $(H + 2p, W + 2p, C)$ | unchanged: only height and width are padded |

One way: an array of zeros of the padded size, then the image copied into its middle. For a grey image and a colour
one alike, index the channels with whatever dimensions follow the first two: `rest = ntuple(_ -> Colon(), ndims(x) - 2)`
is `()` for a matrix and `(:,)` for an array of three dimensions, and `padded[rows, cols, rest...]` takes the middle
of either. The checks are given.
=#

# %% export
"""
    pad_image(x, padding)

`x`, an image `(H, W)` or `(H, W, C)`, with `padding` rows and columns of zeros added on each side: `(H + 2padding,
W + 2padding)`, the channels unchanged.

TODO: Make the padded array, and copy the image into its middle.

APPROACH:
1. `h, w = size(x, 1), size(x, 2)`
2. `padded = zeros(eltype(x), h + 2padding, w + 2padding, size(x)[3:end]...)`
3. `rest = ntuple(_ -> Colon(), ndims(x) - 2)`
4. `padded[padding+1:padding+h, padding+1:padding+w, rest...] .= x`
5. Return `padded`

EXAMPLE:
```julia
julia> size(pad_image(ones(Float32, 32, 32, 3), 4))
(40, 40, 3)
```
"""
function pad_image(x::AbstractArray, padding::Integer)
	ndims(x) in (2, 3) || throw(ArgumentError(
		"pad_image takes one image, (H, W) or (H, W, C)\n" *
		"  ❌ An array of size $(size(x))\n" *
		"  💡 Grey images are (H, W), colour images (H, W, C)\n" *
		"  🔧 For one grey image: reshape(x, height, width)"))
	padding >= 0 || throw(ArgumentError("pad_image: the padding must be at least 0, not $(padding)"))
	# BEGIN SOLUTION
	h, w = size(x, 1), size(x, 2)
	padded = zeros(eltype(x), h + 2padding, w + 2padding, size(x)[3:end]...)
	rest = ntuple(_ -> Colon(), ndims(x) - 2)
	padded[(padding + 1):(padding + h), (padding + 1):(padding + w), rest...] .= x
	return padded
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Padding

**What we're testing**: the padded sizes, zeros around, the image in the middle, the channels untouched, a vector
**Why it matters**: padding a channel would add a colour of zeros to every image
**Expected**: $(8, 8) \to (16, 16)$; $(8, 8, 3) \to (16, 16, 3)$; an error for a vector
=#

# %% test
function test_unit_pad_image()
	println("🧪 Unit Test: Padding...")
	grey = pad_image(ones(Float32, 8, 8), 4)
	@assert size(grey) == (16, 16) && grey[1, 1] == 0 && grey[5, 5] == 1 && grey[12, 12] == 1 && grey[13, 13] == 0
	@assert sum(grey) == 64 "The image is copied once, into the middle"
	colour = rand(Xoshiro(2), Float32, 8, 8, 3)
	padded = pad_image(colour, 4)
	@assert size(padded) == (16, 16, 3) && padded[5:12, 5:12, :] == colour
	@assert pad_image(colour, 0) == colour
	refused = try
		pad_image(ones(Float32, 10), 4)
		false
	catch error
		error isa ArgumentError
	end
	@assert refused "A vector is not an image"
	println("✅ Padding works correctly!")
end

test_unit_pad_image()

# %% [markdown]
#=
### Choosing Where to Crop

Once padded, the crop starts at a random row `top` and column `left`, from 1 to the padded size minus the crop's,
plus 1:

$$\text{top} \sim \mathcal{U}\{1, \dots, H_{\text{pad}} - H + 1\}, \qquad
\text{left} \sim \mathcal{U}\{1, \dots, W_{\text{pad}} - W + 1\}$$

| | How | $40 \times 40 \to 32 \times 32$ |
|:---|:---|:---|
| **Rows to start at** | $H_{\text{pad}} - H + 1$ | $40 - 32 + 1 = 9$: `top` in $1, \dots, 9$ |
| **Columns to start at** | $W_{\text{pad}} - W + 1$ | `left` in $1, \dots, 9$ |
| **The crop** | rows `top:top+H-1` | 32 rows |

Two random integers and nothing else: `rand(rng, 1:k)` draws one of `1, ..., k`. The check is given.
=#

# %% export
"""
    random_crop_region(rng, padded_h, padded_w, h, w)

A random corner `(top, left)` of a crop of `h × w` from an image of `padded_h × padded_w`, so that the crop is rows
`top:top+h-1` and columns `left:left+w-1`, inside the image.

TODO: Draw `top` and `left`, each uniformly among the positions where the crop fits.

EXAMPLE:
```julia
julia> random_crop_region(Xoshiro(1), 40, 40, 32, 32)   # each from 1 to 9
(1, 4)
```

HINT: `rand(rng, 1:k)` is uniform over `1, ..., k`.
"""
function random_crop_region(rng::AbstractRNG, padded_h::Integer, padded_w::Integer, h::Integer, w::Integer)
	(h <= padded_h && w <= padded_w) || throw(ArgumentError(
		"random_crop_region: a crop of $(h) × $(w) does not fit in $(padded_h) × $(padded_w)"))
	# BEGIN SOLUTION
	top = rand(rng, 1:(padded_h - h + 1))
	left = rand(rng, 1:(padded_w - w + 1))
	return top, left
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Where to Crop

**What we're testing**: every corner inside the image, both ends reached, one place when the sizes are equal
**Why it matters**: a corner outside the image is an error, or, worse, a crop smaller than the rest of the batch
**Expected**: `top` and `left` from 1 to 9, 1 and 9 both drawn; `(1, 1)` for $32 \times 32$ in $32 \times 32$
=#

# %% test
function test_unit_random_crop_region()
	println("🧪 Unit Test: Where to Crop...")
	rng = Xoshiro(3)
	corners = [random_crop_region(rng, 40, 40, 32, 32) for _ in 1:500]
	@assert all(((top, left),) -> 1 <= top <= 9 && 1 <= left <= 9, corners)
	@assert extrema(first.(corners)) == (1, 9) && extrema(last.(corners)) == (1, 9) "Both ends must be reached"
	@assert random_crop_region(rng, 32, 32, 32, 32) == (1, 1)
	@assert all(random_crop_region(rng, 30, 40, 28, 32)[1] <= 3 for _ in 1:100)
	println("✅ Choosing where to crop works correctly!")
end

test_unit_random_crop_region()

# %% [markdown]
#=
### RandomCrop: Pad, Choose, Cut

The random crop puts the two together:

$$\underbrace{\mathbf{I}}_{H \times W} \xrightarrow{\text{pad\_image}} \underbrace{\mathbf{I}_{\text{pad}}}_{(H + 2p)
\times (W + 2p)} \xrightarrow{\text{random\_crop\_region}} (\text{top}, \text{left}) \xrightarrow{\text{index}}
\underbrace{\mathbf{I}_{\text{crop}}}_{H \times W}$$

Each step does one thing; the crop only puts them in order. It is the usual augmentation of CIFAR-10: images of
$32 \times 32$, padded by 4, cropped back to $32 \times 32$.
=#

# %% export
"""
    RandomCrop(size; padding = 4, rng = Random.default_rng())

A transform that pads an image, `(H, W)` or `(H, W, C)`, by `padding` on each side, then cuts a crop of `size`, an
integer for a square or a tuple `(h, w)`, at a random place.

EXAMPLE:
```julia
julia> size(RandomCrop(32)(rand(Float32, 32, 32, 3)))
(32, 32, 3)
```
"""
struct RandomCrop{R <: AbstractRNG}
	size::Tuple{Int, Int}
	padding::Int
	rng::R
	function RandomCrop(size::Tuple{Integer, Integer}; padding::Integer = 4, rng::AbstractRNG = default_rng())
		(all(>(0), size) && padding >= 0) || throw(ArgumentError(
			"RandomCrop needs a size of at least 1 and a padding of at least 0, not $(size) and $(padding)"))
		return new{typeof(rng)}(Int.(size), padding, rng)
	end
end

RandomCrop(size::Integer; kwargs...) = RandomCrop((size, size); kwargs...)

"""
    (crop::RandomCrop)(x)

A crop of `crop.size` of `x` padded, at a random place.

TODO: Pad, choose the corner, cut.

APPROACH:
1. `padded = pad_image(x, crop.padding)`
2. `h, w = crop.size`
3. `top, left = random_crop_region(crop.rng, size(padded, 1), size(padded, 2), h, w)`
4. `rest = ntuple(_ -> Colon(), ndims(x) - 2)`, as in `pad_image`
5. Return `padded[top:top+h-1, left:left+w-1, rest...]`
"""
function (crop::RandomCrop)(x::AbstractArray)
	# BEGIN SOLUTION
	padded = pad_image(x, crop.padding)
	h, w = crop.size
	top, left = random_crop_region(crop.rng, size(padded, 1), size(padded, 2), h, w)
	rest = ntuple(_ -> Colon(), ndims(x) - 2)
	return padded[top:(top + h - 1), left:(left + w - 1), rest...]
	# END SOLUTION
end

# %% [markdown]
#=
### Chaining Transforms: `∘`

Augmentations are used together: flip, then crop. Julia composes functions already, with `∘` (typed `\circ` and Tab):
`(g ∘ f)(x)` is `g(f(x))`. So "flip, then crop" is

```julia
augment = RandomCrop(32; padding = 4) ∘ RandomHorizontalFlip(0.5)
```

read from right to left, as in mathematics. A transform is anything that can be called on an image, so a struct with
a call method, as yours, composes with any function. (TinyTorch writes a class for this, `Compose`, applying a list of
transforms in order; `∘` needs none.)

### 🧪 Unit Test: Augmentation

**What we're testing**: the flip always and never, the crop's size for grey and colour images, that a crop is part of
the padded image, `∘`, how often the flip flips
**Why it matters**: a transform that changes the size of a sample breaks the stacking of the batch
**Expected**: $[[3, 2, 1], [6, 5, 4]]$; the same size; between 20 and 80 flips in 100 with $p = 0.5$
=#

# %% test
function test_unit_augmentation()
	println("🧪 Unit Test: Augmentation...")
	image = [1 2 3; 4 5 6]
	@assert RandomHorizontalFlip(1.0)(image) == [3 2 1; 6 5 4]
	@assert RandomHorizontalFlip(0.0)(image) === image "p = 0 never flips"
	colour = rand(Xoshiro(4), Float32, 32, 32, 3)
	@assert RandomHorizontalFlip(1.0)(colour) == colour[:, end:-1:1, :] "The width is the second dimension"
	@assert size(RandomCrop(32; padding = 4, rng = Xoshiro(5))(colour)) == (32, 32, 3)
	@assert size(RandomCrop(28; rng = Xoshiro(6))(rand(Xoshiro(7), Float32, 28, 28))) == (28, 28)
	@assert size(RandomCrop((20, 24); padding = 2, rng = Xoshiro(8))(colour)) == (20, 24, 3)
	@assert RandomCrop(32; padding = 0)(colour) == colour "With no padding, a crop of the full size is the image"
	shifted = RandomCrop(8; padding = 1, rng = Xoshiro(9))(ones(Float32, 8, 8))
	@assert count(iszero, shifted) in (0, 8, 15) "A crop of a padded image: zeros on one or two sides, or none"
	augment = RandomCrop(32; rng = Xoshiro(10)) ∘ RandomHorizontalFlip(0.5; rng = Xoshiro(11))
	@assert size(augment(colour)) == (32, 32, 3)
	flip = RandomHorizontalFlip(0.5; rng = Xoshiro(12))
	flips = count(_ -> flip([1 2]) == [2 1], 1:100)
	@assert 20 < flips < 80 "With p = 0.5, about half: $(flips) flips in 100"
	refused = try
		RandomHorizontalFlip(1.5)
		false
	catch error
		error isa ArgumentError
	end
	@assert refused
	println("✅ Augmentation works correctly!")
end

test_unit_augmentation()

# %% [markdown]
#=
## 🔧 Integration: Working With Real Data

### What Image Data Looks Like

An image is a matrix of numbers, the intensity of each pixel. The digits of the UCI collection, $8 \times 8$, have
intensities from 0 to 16:

$$\text{a 5:} \;\; \begin{bmatrix}
0 & 0 & 12 & 13 & 5 & 0 & 0 & 0 \\
0 & 0 & 13 & 15 & 10 & 0 & 0 & 0 \\
0 & 3 & 15 & 13 & 16 & 7 & 0 & 0 \\
0 & 8 & 13 & 6 & 15 & 4 & 0 & 0 \\
0 & 0 & 0 & 6 & 16 & 5 & 0 & 0 \\
0 & 0 & 5 & 15 & 16 & 9 & 0 & 0 \\
0 & 0 & 9 & 16 & 9 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 & 0 & 0
\end{bmatrix}$$

A sample is $8 \times 8$ and a class; a batch of 32 is $8 \times 8 \times 32$ and a vector of 32 classes. That is
what the model sees in training.

### Real Datasets in Julia

MLDatasets.jl downloads the usual datasets, already in Spinther's layout, the batch last:

```julia
using MLDatasets                                   # not a dependency of Spinther: add it to try this
train = MNIST(split = :train)
size(train.features)                               # (28, 28, 60000): images of 28 × 28, Float32
dataset = TensorDataset(train.features, train.targets .+ 1)   # its classes are 0 to 9: Spinther's are 1 to 10
loader = DataLoader(dataset; batch_size = 32, shuffle = true)
x, y = first(loader)                               # x: (28, 28, 32), y: 32 classes
```

`.+ 1` is Module 04's rule: classes count from 1, and `cross_entropy_loss` refuses a class 0.

### Common Mistakes

**1. Not shuffling the training data**
```julia
train_loader = DataLoader(train_data; batch_size = 32, shuffle = true)    # training: shuffled
valid_loader = DataLoader(valid_data; batch_size = 32)                    # validation: in order
```
In order, every epoch sees the same batches in the same order, and data sorted by class trains on one class at a
time.

**2. A batch too large for the memory.** Its memory is $B$ times a sample's: start at 32, and double while it fits.

**3. Validation data in the training set.** Split first, then make the loaders: `TensorDataset(X[:, 1:800], y[1:800])`
for training, `TensorDataset(X[:, 801:end], y[801:end])` for validation. A model scored on data it trained on looks
better than it is.

**4. Assuming every batch is full.** 1,000 samples in batches of 128 are seven batches of 128 and one of 104. Spinther's
layers take any number of columns; code that writes 128 into a size breaks on the last batch: ask `size(x, ndims(x))`.

### Good Practice

| Step | What to do | How to decide | Why |
|:---:|:---|:---|:---|
| **1** | start at $B = 32$ | | safe on most machines |
| **2** | measure the memory of a step | the peak while training | how much is left |
| **3** | double $B$ | under 75% of the memory: $B \leftarrow 2B$; over 85%: keep or halve | more work a step, without running out |
| **4** | adjust the learning rate | in proportion to $B$, or to $\sqrt{B}$ | the optimisation stays stable |

**Where augmentation goes**: on one sample, in the dataset's `getindex`, as the test below does; on a whole batch, in
the training loop. **Shuffling**: training always, validation and testing never, so that their scores can be
compared. **Short of memory**: gradient accumulation adds up the gradients of several small batches before one step,
the gradient of a large batch with the memory of a small one.

### 🧪 Unit Test: A Training Workflow

**What we're testing**: a split into training and validation, loaders for each, a network of Module 03 and the loss
of Module 04 on every batch
**Why it matters**: this is the loop of Module 08, without the gradients, which Module 06 brings
**Expected**: 800 samples in 25 batches, 200 in 7; every sample once an epoch; a finite loss for every batch
=#

# %% test
function test_unit_training_integration()
	println("🧪 Unit Test: A Training Workflow...")
	features = randn(Xoshiro(13), Float32, 20, 1000)   # 1,000 samples of 20 features
	labels = rand(Xoshiro(14), 1:5, 1000)
	train = TensorDataset(features[:, 1:800], labels[1:800])
	valid = TensorDataset(features[:, 801:end], labels[801:end])
	train_loader = DataLoader(train; batch_size = 32, shuffle = true, rng = Xoshiro(15))
	valid_loader = DataLoader(valid; batch_size = 32)
	@assert (length(train), length(train_loader), length(valid), length(valid_loader)) == (800, 25, 200, 7)
	model = Sequential(Linear(20 => 16, relu), Linear(16 => 5))
	ps, st = setup(Xoshiro(16), model)
	st = testmode(st)
	seen = Int[]
	for (x, y) in train_loader
		@assert size(x, 1) == 20 && size(x, 2) == length(y) <= 32
		logits, _ = model(x, ps, st)
		@assert size(logits) == (5, length(y)) && isfinite(cross_entropy_loss(logits, y))
		append!(seen, y)
	end
	@assert length(seen) == 800 && sort(seen) == sort(labels[1:800]) "An epoch serves every sample once"
	@assert sum(length(y) for (_, y) in valid_loader) == 200
	println("✅ A training workflow works correctly!")
end

test_unit_training_integration()

# %% [markdown]
#=
## 📊 Systems Analysis: Data Pipeline Performance

### Where Does the Time Go?

A training step loads a batch, then computes with it:

$$T_{\text{step}} = T_{\text{load}} + T_{\text{compute}}$$

| Regime | When | What limits it | What helps |
|:---|:---|:---|:---|
| **Starved of data** | $T_{\text{load}} > T_{\text{compute}}$ | the processor, the disk | loading the next batch while computing; several workers; memory the accelerator can copy from directly |
| **Limited by computation** | $T_{\text{compute}} > T_{\text{load}}$ | the accelerator's arithmetic | smaller formats, `Float16` or `BFloat16`; fusing operations, as Module 04's loss |
| **Balanced** | $T_{\text{load}} \approx T_{\text{compute}}$ | both, overlapped | |

### The Memory of a Batch

$$\text{bytes of a batch} = B \times H \times W \times C \times 4 \;\text{(Float32)}$$

Sizes here are decimal: $1\text{ KB} = 10^3$ bytes, $1\text{ MB} = 10^6$ bytes. For MNIST, $28 \times 28 \times 4 = 3{,}136$
bytes a sample:

| Batch $B$ | Memory | Loop overhead | The accelerator |
|:---:|:---:|:---|:---|
| **8** | $25.1$ KB | high: many small batches | mostly idle |
| **64** | $200.7$ KB | moderate | busy |
| **512** | $1.61$ MB | low: few large products | at its peak |

### The Cost of Shuffling

| Step | Time | Memory | How |
|:---|:---:|:---:|:---|
| **1. The order** | $O(N)$ | $8N$ bytes | `randperm`, a `Vector{Int}`; in order, `1:N`, no memory |
| **2. Fisher-Yates** | $O(N)$ | none more | swaps in place, inside `randperm` |
| **3. A sample** | $O(1)$ | none | a view |
| **4. The batch** | $O(BD)$ | $4BD$ bytes | `stack` copies the samples into one array |

For 50,000 samples the order is $400$ KB, little beside the data. (TinyTorch's order is a Python list, about 36 bytes
an entry, $1.8$ MB.)

First, the time of an epoch, with batches of each size, and what shuffling adds.
=#

# %%
"""The time of `epochs` epochs of `loader`, the shortest."""
epoch_time(loader; epochs = 3) = minimum(@elapsed(foreach(identity, loader)) for _ in 1:epochs)

function analyze_dataloader_performance()
	println("📊 Analysis: Time of an Epoch...")
	for n in (1_000, 10_000)
		dataset = TensorDataset(randn(Xoshiro(17), Float32, 100, n), rand(Xoshiro(18), 1:10, n))
		println("\n$(n) samples of 100 features:")
		for batch_size in (1, 16, 64, 256)
			seconds = epoch_time(DataLoader(dataset; batch_size))
			println("  batch size ", lpad(batch_size, 3), ": ", lpad(round(seconds * 1000; digits = 2), 7), " ms, ",
				lpad(round(Int, n / seconds), 12), " samples a second")
		end
	end
	dataset = TensorDataset(randn(Xoshiro(19), Float32, 784, 10_000), rand(Xoshiro(20), 1:10, 10_000))
	in_order = epoch_time(DataLoader(dataset; batch_size = 64); epochs = 10)
	shuffled = epoch_time(DataLoader(dataset; batch_size = 64, shuffle = true, rng = Xoshiro(21)); epochs = 10)
	println("\nShuffling, 10,000 MNIST-sized samples, batches of 64: in order ", round(in_order * 1000; digits = 2), " ms, shuffled ",
		round(shuffled * 1000; digits = 2), " ms, of which drawing the order, randperm, ",
		round(minimum(@elapsed(randperm(Xoshiro(1), 10_000)) for _ in 1:5) * 1000; digits = 3), " ms")
end

analyze_dataloader_performance()

# %% [markdown]
#=
**What the measurement shows.** With batches of 1, the loop's own work, a vector of samples and a `stack` each batch,
is paid once a sample, and an epoch takes several times longer; with larger batches it is shared, and the samples a
second level off, when copying the data is what takes the time. Of what shuffling adds, drawing the order is very
little, a few hundredths of a millisecond: the rest is reading the samples scattered through memory, instead of one
column after the next, which the processor's caches serve less well. Timings move from run to run: run the cell again
to see how much.

Then the memory, of a batch and of the order:
=#

# %%
function analyze_memory_usage()
	println("📊 Analysis: The Memory of a Batch, in decimal MB...")
	println(rpad("", 24), join((lpad("B = $(b)", 11) for b in (1, 32, 128, 512))))
	for (name, sample) in (("MNIST, 28 × 28", 784), ("CIFAR-10, 32 × 32 × 3", 3072), ("ImageNet, 224 × 224 × 3", 150_528))
		println(rpad(name, 24), join((lpad(round(b * sample * 4 / 1_000_000; digits = 3), 11) for b in (1, 32, 128, 512))))
	end
	order(n) = @allocated randperm(Xoshiro(1), n)
	order(10)
	println("\nThe order of an epoch, randperm: ", round(order(50_000) / 1000; digits = 1), " KB for 50,000 samples, ",
		round(order(1_000_000) / 1_000_000; digits = 1), " MB for 1,000,000")
	stacked(dataset, indices) = @allocated collate([dataset[i] for i in indices])
	dataset = TensorDataset(randn(Xoshiro(22), Float32, 784, 512), collect(1:512))
	stacked(dataset, 1:2)
	for b in (32, 512)
		println("A batch of $(b) MNIST images: ", round(b * 784 * 4 / 1000; digits = 1), " KB of data, ",
			round(stacked(dataset, 1:b) / 1000; digits = 1), " KB allocated to make it")
	end
end

analyze_memory_usage()

# %% [markdown]
#=
**What the measurement shows.** A batch's memory grows as $B$ and as the size of a sample: a batch of 512 ImageNet
images is 308 MB before the network has done anything. The order of an epoch is 8 bytes a sample, as the table said. To
make a batch, your loader allocates the batch, and a little more: the vector of the samples, views that take no copy
of the data.

### Three Ways to Make the Same Batch

Your loader makes a batch sample by sample: $B$ views, then `stack`. For data in one array there are other ways, and
the comparison says where the time goes:
- **Sample by sample**, yours: works for any dataset, as it uses only `dataset[i]`.
- **One gather**: `X[:, indices]` copies the batch's columns in one operation, with no sample in between. This is what
  MLUtils.jl's `getobs` does for an array: a library can, as it knows the data is an array.
- **A view**: in order, a batch is consecutive columns, `view(X, :, i:j)`: no copy at all. A shuffled batch cannot be a
  view, as its columns are scattered: shuffling is what makes a copy necessary.
=#

# %%
"""One epoch of batches of `batch_size`, in `order`, made as `how` says: `:yours`, `:gather` or `:view`."""
function epoch_of(X, y, order, batch_size, how)
	dataset = TensorDataset(X, y)
	checksum = 0.0f0
	for start in 1:batch_size:length(order)
		indices = view(order, start:min(start + batch_size - 1, length(order)))
		x, _ = how === :yours ? collate([dataset[i] for i in indices]) :
			how === :gather ? (X[:, indices], y[indices]) :
			(view(X, :, first(indices):last(indices)), view(y, first(indices):last(indices)))
		checksum += x[1]
	end
	return checksum
end

function analyze_collation()
	println("📊 Analysis: Three Ways to Make the Batches of an Epoch...")
	n, batch_size = 10_000, 64
	X, y = randn(Xoshiro(23), Float32, 784, n), rand(Xoshiro(24), 1:10, n)
	println("$(n) MNIST-sized samples, $(round(sizeof(X) / 1_000_000; digits = 1)) MB, in batches of $(batch_size)")
	for (name, how, order) in (("sample by sample, shuffled", :yours, randperm(Xoshiro(25), n)),
		("one gather, shuffled", :gather, randperm(Xoshiro(25), n)), ("a view, in order", :view, collect(1:n)))
		epoch_of(X, y, order, batch_size, how)
		seconds = minimum(@elapsed(epoch_of(X, y, order, batch_size, how)) for _ in 1:3)
		bytes = @allocated epoch_of(X, y, order, batch_size, how)
		println("  ", rpad(name, 28), lpad(round(seconds * 1000; digits = 2), 8), " ms   ",
			lpad(round(bytes / 1_000_000; digits = 2), 7), " MB allocated")
	end
end

analyze_collation()

# %% [markdown]
#=
**What the measurement shows.** Sample by sample and one gather copy the same data, the whole dataset once an epoch,
and take about the same time, now one ahead, now the other, from run to run: a sample is a view, which costs nothing
to make, so the work is the copy, and both make it once. Yours allocates a little more, the vectors of samples. In
order, views copy nothing and take almost no time: the batch is the data itself. So the copy is the price of
shuffling, as a shuffled batch cannot be a view: its columns are scattered. Your loader asks only for `dataset[i]`, so
it works for a dataset of files as well as for an array, at no cost here; a library keeps a way of its own for the
data it knows, as MLUtils.jl gathers from an array.

At scale, what decides is whether the loader keeps up with the accelerator: a GPU that computes a step in 5 ms needs
a batch every 5 ms, and a loader that reads images from disk and decodes them one at a time, as files, will not. Hence
the techniques of production loaders: several workers in parallel, the next batch loaded during the step, and data
kept in formats that are read without decoding.
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again, then a dataset that augments each image as it serves it, through the loader.
=#

# %% test
"""Images `(H, W, C, N)` and their classes, each image transformed by `transform` each time it is served."""
struct AugmentedDataset{T, F} <: Dataset
	images::T
	labels::Vector{Int}
	transform::F
end

Base.length(dataset::AugmentedDataset) = length(dataset.labels)
Base.getindex(dataset::AugmentedDataset, i::Integer) = (dataset.transform(getobs(dataset.images, i)), dataset.labels[i])

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_dataset()
	test_unit_tensordataset()
	test_unit_dataloader()
	test_unit_dataloader_deterministic()
	test_unit_pad_image()
	test_unit_random_crop_region()
	test_unit_augmentation()
	println("Running integration scenarios...")
	test_unit_training_integration()
	augment = RandomCrop(8; padding = 2, rng = Xoshiro(26)) ∘ RandomHorizontalFlip(0.5; rng = Xoshiro(27))
	images = randn(Xoshiro(28), Float32, 8, 8, 3, 100)
	dataset = AugmentedDataset(images, rand(Xoshiro(29), 1:10, 100), augment)
	loader = DataLoader(dataset; batch_size = 16, shuffle = true, rng = Xoshiro(30))
	batches = collect(loader)
	@assert length(batches) == 7 && all(size(x)[1:3] == (8, 8, 3) for (x, _) in batches)
	@assert sum(size(x, 4) for (x, _) in batches) == 100
	@assert length(unique(dataset[1][1] for _ in 1:10)) > 1 "Each time a sample is served, it is augmented anew"
	println("🎉 ALL TESTS PASSED! Module 05 is complete.")
end

test_module()

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: The Memory of a Batch

Images of $224 \times 224$ with 3 channels, in `Float32`, in batches of 256.

**Compute**:
- One image: $224 \times 224 \times 3 \times 4$ = _____ bytes, about _____ KB
- One batch: $256 \times$ _____ KB = _____ MB
- With 16 GB of memory, and room needed for the model: a reasonable largest batch? _____
- From a disk that reads 500 MB a second, uncompressed: the time to read one batch? _____

**Insight**: choosing a batch size is budgeting memory: how much of it can the data have?

### Question 2: To Shuffle or Not

A medical dataset sorted by patient: samples 1 to 1,000 are patient A, 1,001 to 2,000 patient B, and so on.

| | Epoch 1 | Epoch 2 | The risk |
|:---|:---|:---|:---|
| `shuffle = true` | patients B, C, A, … mixed | D, A, C, … mixed | every batch represents the patients |
| `shuffle = false` | A, A, A, … then B, … | the same | each patient's batches undo what the last taught |

**Consider**: what the model learns in its first 30 batches without shuffling; why the last patient's batches can
erase what the first patient's taught (its name is catastrophic forgetting); what your loader's `randperm` does
about it.

### Question 3: Where Is the Bottleneck?

A profile of one step: loading 45 ms, 37.5% of it; computing 75 ms, 62.5%; the step 120 ms.

**Consider**:
- Which regime of the table above is this? Is loading the bottleneck?
- With loading perfectly overlapped with computing, how long is a step, and how much faster is that? Why can nothing
  done to loading do better?
- What makes up the 45 ms: reading, decoding, augmenting, stacking? Which of them does a `TensorDataset` skip?

### Question 4: A Dataset Too Large for Memory

100 GB of medical scans, and this code:

```julia
scans = read_all_scans("scans/")          # 100 GB into memory
loader = DataLoader(TensorDataset(scans, labels); batch_size = 32)
```

**Consider**: what happens before the first batch; a dataset that keeps only the names of its files and reads a
scan in `getindex`, as `AugmentedDataset` transforms one; how much memory that needs, and why your loader works with
it unchanged.

### Question 5: Shuffling Data, Not Indices

Another way to shuffle:

```julia
samples = [dataset[i] for i in 1:length(dataset)]   # every sample
shuffle!(samples)
```

**Compute**, for 50 million samples:
- The memory of your order, `randperm`, at 8 bytes an index: _____ MB; of TinyTorch's list, at about 36: _____ GB
- What the other way holds when the dataset reads its samples from files

**Insight**: shuffle indices, not data: work on light stand-ins for heavy objects.

### Bonus: Three Patterns in Your Loader

1. **Iteration**: `for batch in loader` makes one batch at a time; the last one can be freed before the next.
2. **On demand**: `dataset[i]` is computed when asked, never before.
3. **Separate concerns**: the dataset says how to get one sample, the loader how to make batches, the training loop
   what to do with them.

Nothing in the interface depends on the size of the data, as `Dataset` only ever promises one sample at a time.
=#

# %% [markdown]
#=
## ⭐ Aha Moment: Your Loader Batches Your Data

**What you built:** a pipeline that turns data in memory, or anywhere, into shuffled batches, sample by sample.

**Why it matters:** every training loop takes its batches from a loader like yours; the interface is that of Julia's
libraries.
=#

# %%
function demo_dataloader()
	println("🎯 AHA MOMENT: Your Loader Batches Your Data")
	dataset = TensorDataset(randn(Xoshiro(31), Float32, 64, 100), collect(1:100))
	loader = DataLoader(dataset; batch_size = 32, shuffle = true, rng = Xoshiro(32))
	println(dataset)
	println(loader)
	for (k, (x, y)) in enumerate(loader)
		println("  batch $(k): size $(size(x)), first samples $(y[1:3])")
	end
	println("✨ Your DataLoader organises data for training!")
end

demo_dataloader()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: DataLoader

Congratulations! You have built the input of every training loop.

### Key Accomplishments
- The `Dataset` interface, Julia's `length` and `getindex`, and `TensorDataset`, whose samples are views along the
  last dimension
- A `DataLoader` through Julia's iteration protocol: batches stacked along a last dimension, shuffled by a generator
  of its own, the same with the same seed
- Augmentations for images `(H, W, C)`, a random flip and a random crop, chained with `∘`
- All tests pass (`test_module()`)

### Systems Insights Discovered
- **A batch's memory grows as $B$** and as the size of a sample; choosing $B$ is budgeting memory
- **Shuffle indices, not data**: the order is 8 bytes a sample, the data never moves until the batch is made
- **The batch is the copy**: sample by sample or in one gather, the time is the same; in order a batch can be a view,
  which costs nothing, and shuffled it cannot
- **Shuffling costs the order of the reads**, not of the indices: scattered columns are read more slowly than
  consecutive ones

### Ready for Next Steps
Your loader gives batches; your network and your loss turn them into one number. What is missing is how to change the
weights to make it smaller.

**Next**: Module 06 brings automatic differentiation: the gradient of the loss, with respect to every weight.
=#
