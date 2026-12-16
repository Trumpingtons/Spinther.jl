# Written by scripts/build_course.jl from course/05_dataloader.jl: edit that file, not this one.

using Random: AbstractRNG, Xoshiro, default_rng, randperm

export Dataset, numobs, getobs, TensorDataset, DataLoader, collate
export RandomHorizontalFlip, pad_image, random_crop_region, RandomCrop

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
	return length(dataset)
end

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
	return ndims(a) == 1 ? a[i] : selectdim(a, ndims(a), i)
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
	return numobs(first(dataset.arrays))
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
	1 <= i <= length(dataset) || throw(BoundsError(dataset, i))
	return map(a -> getobs(a, i), dataset.arrays)
end

Base.show(io::IO, dataset::TensorDataset) =
	print(io, "TensorDataset of ", length(dataset), " samples: ", join((summary(a) for a in dataset.arrays), ", "))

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
	return cld(length(loader.dataset), loader.batch_size)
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
	isempty(samples) && return ()
	return ntuple(j -> stack(s[j] for s in samples), length(first(samples)))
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
end

Base.show(io::IO, loader::DataLoader) =
	print(io, "DataLoader of ", length(loader.dataset), " samples: ", length(loader), " batches of ", loader.batch_size,
		loader.shuffle ? ", shuffled" : "")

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
	return rand(flip.rng) < flip.p ? reverse(x; dims = 2) : x
end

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
	h, w = size(x, 1), size(x, 2)
	padded = zeros(eltype(x), h + 2padding, w + 2padding, size(x)[3:end]...)
	rest = ntuple(_ -> Colon(), ndims(x) - 2)
	padded[(padding + 1):(padding + h), (padding + 1):(padding + w), rest...] .= x
	return padded
end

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
	top = rand(rng, 1:(padded_h - h + 1))
	left = rand(rng, 1:(padded_w - w + 1))
	return top, left
end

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
	padded = pad_image(x, crop.padding)
	h, w = crop.size
	top, left = random_crop_region(crop.rng, size(padded, 1), size(padded, 2), h, w)
	rest = ntuple(_ -> Colon(), ndims(x) - 2)
	return padded[top:(top + h - 1), left:(left + w - 1), rest...]
end
