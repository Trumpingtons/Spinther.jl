# Written by scripts/build_course.jl from course/01_tensor.jl: edit that file, not this one.

export tensor, memory_footprint, numel, as_tensor, BYTES_PER_FLOAT32, MB_TO_BYTES
export broadcast_shape, source_index, elementwise, add, subtract, multiply, divide
export check_matmul_shapes, matmul
export infer_shape, reshape_to, permute, transpose_dims, masked_fill
export sum_along, mean_along, max_along

"""The bytes of one `Float32`."""
const BYTES_PER_FLOAT32 = 4

"""A megabyte, 10^6 bytes, the unit used throughout Kindling."""
const MB_TO_BYTES = 1_000_000

"""
    tensor(data)

Make a tensor, an `Array{Float32}`, from a number, an array, or a vector of arrays of one size, stacked along a new
last dimension. The result is always a new array, never `data` itself.

TODO: Convert `data` to a new `Array{Float32}`.

APPROACH:
1. A number becomes a 0-dimensional array: `fill(Float32(data))`
2. A vector whose elements are arrays: make an array of size `(size(first)..., n)` and copy the k-th array into
   `selectdim(result, ndims(first) + 1, k)`; check first that all have one size
3. Any other array: `Array{Float32}(data)`, which copies it

EXAMPLE:
```julia
julia> size(tensor([1, 2, 3]))
(3,)
julia> size(tensor([[1, 2], [3, 4], [5, 6]]))
(2, 3)
```

HINT: `x isa Number` and `eltype(data) <: AbstractArray` tell the three cases apart.
"""
function tensor(data)
	if data isa Number
		return fill(Float32(data))
	elseif data isa AbstractVector && !isempty(data) && eltype(data) <: AbstractArray
		first_size = size(first(data))
		if any(item -> size(item) != first_size, data)
			throw(DimensionMismatch(
				"Cannot stack arrays of different sizes\n" *
				"  ❌ Sizes: $(unique(size.(data)))\n" *
				"  💡 Stacking puts the arrays side by side along a new last dimension, so they must have one size\n" *
				"  🔧 Reshape or pad the arrays to one size first"))
		end
		result = Array{Float32}(undef, first_size..., length(data))
		for (k, item) in enumerate(data)
			selectdim(result, length(first_size) + 1, k) .= item
		end
		return result
	else
		return Array{Float32}(data)
	end
end

"""
    memory_footprint(t)

The bytes the elements of tensor `t` occupy: a 1000 × 1000 tensor of `Float32` takes 4 MB.
"""
memory_footprint(t::AbstractArray) = sizeof(eltype(t)) * length(t)

"""
    numel(t)

The number of elements of tensor `t`.
"""
numel(t::AbstractArray) = length(t)

"""
    as_tensor(x)

A tensor as it is; a number as a 0-dimensional tensor.
"""
as_tensor(x::AbstractArray) = x
as_tensor(x::Number) = tensor(x)

"""
    broadcast_shape(size_a, size_b)

The size of the result of an element-wise operation on tensors of sizes `size_a` and `size_b`, by Julia's rule:
dimensions are matched from the first, a missing trailing dimension counts as 1, and two sizes agree when they are
equal or one of them is 1.

TODO: Compute the broadcast size, or throw a `DimensionMismatch`.

APPROACH:
1. The result has `n = max(length(size_a), length(size_b))` dimensions
2. For each dimension `d`, take the sizes `p` and `q` of `a` and `b`, 1 where `d` is past an input's length
3. If `p == q` or `q == 1`, the size is `p`; if `p == 1`, it is `q`; otherwise throw `DimensionMismatch`
4. Return the sizes as a tuple

EXAMPLE:
```julia
julia> broadcast_shape((2, 3), (2,))
(2, 3)
```

HINT: `get(size_a, d, 1)` is the size of dimension `d`, or 1 when there is none.
"""
function broadcast_shape(size_a::Tuple, size_b::Tuple)
	n = max(length(size_a), length(size_b))
	return ntuple(n) do d
		p, q = get(size_a, d, 1), get(size_b, d, 1)
		if p == q || q == 1
			p
		elseif p == 1
			q
		else
			throw(DimensionMismatch(
				"Cannot broadcast sizes $(size_a) and $(size_b)\n" *
				"  ❌ Dimension $(d): $(p) and $(q) differ, and neither is 1\n" *
				"  💡 Julia matches dimensions from the first: a vector is a column, a row is a 1×N matrix\n" *
				"  🔧 Reshape one of them, for example to (1, $(q)) to make a row"))
		end
	end
end

"""
    source_index(I, x)

The position in `x` of the element that broadcasting places at position `I` of the result: `I` itself, but 1 in
every dimension where `x` has size 1.
"""
source_index(I::CartesianIndex, x::AbstractArray) = CartesianIndex(ntuple(d -> size(x, d) == 1 ? 1 : I[d], ndims(x)))

"""
    elementwise(op, a, b)

Apply `op` to each pair of elements of `a` and `b`, broadcast to one size: a new tensor of `Float32`. Either may be
a number.

TODO: Write the loop of broadcasting.

APPROACH:
1. Make `a` and `b` tensors with `as_tensor`
2. Allocate the result: `Array{Float32}(undef, broadcast_shape(size(a), size(b)))`
3. For each position `I` in `CartesianIndices(result)`, set
   `result[I] = op(a[source_index(I, a)], b[source_index(I, b)])`
4. Return the result

EXAMPLE:
```julia
julia> elementwise(+, Float32[1 2; 3 4], Float32[10, 20])
2×2 Matrix{Float32}:
 11.0  12.0
 23.0  24.0
```
"""
function elementwise(op, a, b)
	a, b = as_tensor(a), as_tensor(b)
	result = Array{Float32}(undef, broadcast_shape(size(a), size(b)))
	for I in CartesianIndices(result)
		result[I] = op(a[source_index(I, a)], b[source_index(I, b)])
	end
	return result
end

"""
    add(a, b)

Element-wise sum of `a` and `b`, broadcast.

TODO: Return the element-wise sum.

EXAMPLE:
```julia
julia> add(Float32[1, 2, 3], Float32[4, 5, 6])
3-element Vector{Float32}:
 5.0
 7.0
 9.0
```
"""
function add(a, b)
	return elementwise(+, a, b)
end

"""
    subtract(a, b)

Element-wise difference `a - b`, broadcast.

TODO: Return the element-wise difference.
"""
function subtract(a, b)
	return elementwise(-, a, b)
end

"""
    multiply(a, b)

Element-wise product of `a` and `b`, broadcast: not the matrix product, which is `matmul`.

TODO: Return the element-wise product.
"""
function multiply(a, b)
	return elementwise(*, a, b)
end

"""
    divide(a, b)

Element-wise quotient `a / b`, broadcast.

TODO: Return the element-wise quotient.

HINT: Do not guard against zero: a `Float32` divided by zero is `Inf`, which is the honest answer.
"""
function divide(a, b)
	return elementwise(/, a, b)
end

"""
    check_matmul_shapes(a, b)

Check that `a` and `b` can be multiplied by `matmul`, and throw an error that says why when they cannot.

TODO: Check the sizes for the four cases of the table above.

APPROACH:
1. A 0-dimensional tensor cannot be multiplied: `ArgumentError`, use `multiply`
2. Two vectors: their lengths must be equal
3. A matrix and a vector or a matrix: `size(a, 2) == size(b, 1)`
4. Two 3-dimensional tensors: `size(a, 2) == size(b, 1)` and `size(a, 3) == size(b, 3)`
5. Any other pair: `ArgumentError`
Throw a `DimensionMismatch` with both sizes in the message when the sizes disagree.

EXAMPLE:
```julia
julia> check_matmul_shapes(ones(Float32, 2, 3), ones(Float32, 3, 4))   # nothing: they agree
julia> check_matmul_shapes(ones(Float32, 2, 3), ones(Float32, 2, 4))   # DimensionMismatch: 3 and 2
```
"""
function check_matmul_shapes(a::AbstractArray, b::AbstractArray)
	if ndims(a) == 0 || ndims(b) == 0
		throw(ArgumentError(
			"Matrix multiplication needs tensors of at least one dimension\n" *
			"  ❌ Got sizes $(size(a)) and $(size(b))\n" *
			"  💡 A 0-dimensional tensor is a scalar\n" *
			"  🔧 Use multiply(a, b) instead"))
	end
	inner(x, y) = throw(DimensionMismatch(
		"Matrix multiplication size mismatch: $(size(a)) × $(size(b))\n" *
		"  ❌ Inner dimensions differ: $(x) and $(y)\n" *
		"  💡 The second dimension of a must equal the first of b\n" *
		"  🔧 Try transpose_dims on one of them, or check which is the batch"))
	if ndims(a) == 1 && ndims(b) == 1
		length(a) == length(b) || inner(length(a), length(b))
	elseif ndims(a) == 2 && ndims(b) <= 2
		size(a, 2) == size(b, 1) || inner(size(a, 2), size(b, 1))
	elseif ndims(a) == 3 && ndims(b) == 3
		size(a, 2) == size(b, 1) || inner(size(a, 2), size(b, 1))
		size(a, 3) == size(b, 3) || throw(DimensionMismatch(
			"Batched matrix multiplication needs batches of one length\n" *
			"  ❌ Batches of $(size(a, 3)) and $(size(b, 3))\n" *
			"  💡 The batch is the last dimension\n" *
			"  🔧 Make both batches the same length"))
	else
		throw(ArgumentError(
			"Matrix multiplication of sizes $(size(a)) × $(size(b)) is not defined\n" *
			"  ❌ $(ndims(a)) and $(ndims(b)) dimensions\n" *
			"  💡 A vector is a column: a vector times a matrix needs the vector as a row\n" *
			"  🔧 Try reshape_to(a, 1, :) for a row"))
	end
	return nothing
end

"""
    matmul(a, b)

The matrix product of `a` and `b`, written with loops, after `check_matmul_shapes`: matrix × matrix, matrix × vector,
vector · vector (a 0-dimensional tensor) and a batch of products, the batch last.

TODO: Compute the product with explicit loops.

APPROACH:
1. `check_matmul_shapes(a, b)`
2. Two vectors: the sum of `a[k] * b[k]`, as `fill(s)`
3. A matrix and a matrix or a vector: for each `j` of `b`'s columns (1 for a vector) and each `i` of `a`'s rows,
   `c[i, j] = sum over k of a[i, k] * b[k, j]`
4. Two 3-dimensional tensors: the same, for each `t` of the batch, `c[i, j, t] = sum over k of a[i, k, t] * b[k, j, t]`
5. Accumulate in a `Float32` and return a new `Float32` array

EXAMPLE:
```julia
julia> matmul(Float32[1 2; 3 4], Float32[5 6; 7 8])
2×2 Matrix{Float32}:
 19.0  22.0
 43.0  50.0
```

HINT: `b[k, j]` works for a vector `b` too when `j` is 1.
"""
function matmul(a::AbstractArray, b::AbstractArray)
	check_matmul_shapes(a, b)
	if ndims(a) == 1
		s = 0.0f0
		for k in eachindex(a)
			s += a[k] * b[k]
		end
		return fill(s)
	elseif ndims(a) == 2
		m, n = size(a, 1), size(b, 2)
		c = Array{Float32}(undef, ndims(b) == 1 ? (m,) : (m, n))
		for j in 1:n, i in 1:m
			s = 0.0f0
			for k in 1:size(a, 2)
				s += a[i, k] * b[k, j]
			end
			c[i, j] = s
		end
		return c
	else
		m, n, batch = size(a, 1), size(b, 2), size(a, 3)
		c = Array{Float32}(undef, m, n, batch)
		for t in 1:batch, j in 1:n, i in 1:m
			s = 0.0f0
			for k in 1:size(a, 2)
				s += a[i, k, t] * b[k, j, t]
			end
			c[i, j, t] = s
		end
		return c
	end
end

"""
    infer_shape(n, dims)

The size of a reshape of `n` elements into `dims`, in which one size may be `-1` (or `:`), whatever is left.

TODO: Check `dims` and infer the size given as `-1`.

APPROACH:
1. Turn `:` into `-1`
2. Refuse a size of 0, or below -1, and more than one -1, with an `ArgumentError`
3. Replace the -1 by `n ÷ (product of the other sizes)`, which must divide `n` exactly
4. Check that the product of the sizes is `n`, else `DimensionMismatch`
5. Return the sizes as a tuple

EXAMPLE:
```julia
julia> infer_shape(6, (2, -1))
(2, 3)
```
"""
function infer_shape(n::Integer, dims::Tuple)
	dims = map(d -> d isa Colon ? -1 : d, dims)
	bad = filter(d -> d == 0 || d < -1, collect(dims))
	isempty(bad) || throw(ArgumentError(
		"Cannot reshape to $(dims)\n" *
		"  ❌ Size $(first(bad)): sizes must be positive, or -1 to infer one\n" *
		"  🔧 Replace $(first(bad)) by a positive size or -1"))
	unknown = count(==(-1), dims)
	unknown <= 1 || throw(ArgumentError(
		"Cannot reshape to $(dims): only one size can be inferred\n" *
		"  ❌ $(unknown) sizes are -1\n" *
		"  🔧 Give all but one of them ($(n) elements in all)"))
	known = prod(d for d in dims if d != -1; init = 1)
	if unknown == 1
		n % known == 0 || throw(DimensionMismatch(
			"Cannot infer the size given as -1: $(n) elements do not divide by $(known)\n" *
			"  ❌ $(n) % $(known) = $(n % known)"))
		dims = map(d -> d == -1 ? n ÷ known : d, dims)
	end
	prod(dims; init = 1) == n || throw(DimensionMismatch(
		"Cannot reshape $(n) elements to $(dims)\n" *
		"  ❌ $(prod(dims; init = 1)) elements in the new size\n" *
		"  💡 A reshape keeps every element\n" *
		"  🔧 Use -1 for one size to let it be inferred"))
	return Tuple(dims)
end

"""
    reshape_to(a, dims...)

`a` reshaped to `dims`, one of which may be `-1` or `:`, sharing the memory of `a`, as Julia's `reshape` does.
"""
reshape_to(a::AbstractArray, dims...) = reshape(a, infer_shape(length(a), dims))

"""
    permute(a, order)

A new tensor whose dimension `d` is dimension `order[d]` of `a`, as Julia's `permutedims`: the element at position
`I` of `a` lands at position `(I[order[1]], …, I[order[n]])`.

TODO: Check `order` and copy each element of `a` to its new position.

APPROACH:
1. `order` must hold each of `1:ndims(a)` once: else `ArgumentError`
2. The size of the result: `ntuple(d -> size(a, order[d]), ndims(a))`
3. For each position `I` in `CartesianIndices(a)`, set `result[CartesianIndex(ntuple(d -> I[order[d]], ndims(a)))] = a[I]`
4. Return the result

EXAMPLE:
```julia
julia> size(permute(ones(Float32, 2, 3, 4), (3, 1, 2)))
(4, 2, 3)
```
"""
function permute(a::AbstractArray, order)
	n = ndims(a)
	sort(collect(order)) == collect(1:n) || throw(ArgumentError(
		"Cannot permute $(n) dimensions by $(Tuple(order))\n" *
		"  ❌ The order must hold each of 1 to $(n) once\n" *
		"  🔧 For a matrix, use (2, 1)"))
	result = Array{Float32}(undef, ntuple(d -> size(a, order[d]), n))
	for I in CartesianIndices(a)
		result[CartesianIndex(ntuple(d -> I[order[d]], n))] = a[I]
	end
	return result
end

"""
    transpose_dims(a, d1 = 1, d2 = 2)

A new tensor with dimensions `d1` and `d2` of `a` swapped: by default the first two, the rows and columns of each
matrix of a batch. A vector is returned as a copy.

TODO: Build the order of the dimensions and call `permute`.

APPROACH:
1. A vector (one dimension): return `copy(a)` as `Float32`
2. Start from `order = collect(1:ndims(a))` and swap its elements `d1` and `d2`
3. Return `permute(a, order)`
"""
function transpose_dims(a::AbstractArray, d1::Integer = 1, d2::Integer = 2)
	ndims(a) < 2 && return Array{Float32}(a)
	order = collect(1:ndims(a))
	order[d1], order[d2] = order[d2], order[d1]
	return permute(a, order)
end

"""
    masked_fill(a, mask, value)

A copy of `a` with `value` wherever `mask`, of the size of `a` or broadcast to it, is `true`. Module 12 uses it to
hide from attention the positions a token must not see, with `value = -Inf32`.

TODO: Copy `a` and write `value` where the mask is true.

APPROACH:
1. `broadcast_shape(size(a), size(mask))` must be `size(a)`: else `DimensionMismatch`
2. `result = Array{Float32}(a)`
3. For each `I` in `CartesianIndices(result)`, if `mask[source_index(I, mask)]`, set `result[I] = value`
"""
function masked_fill(a::AbstractArray, mask::AbstractArray, value)
	broadcast_shape(size(a), size(mask)) == size(a) || throw(DimensionMismatch(
		"The mask, of size $(size(mask)), does not broadcast to $(size(a))"))
	result = Array{Float32}(a)
	for I in CartesianIndices(result)
		if mask[source_index(I, mask)]
			result[I] = value
		end
	end
	return result
end

"""
    sum_along(a; dims = nothing)

The sum of all elements of `a`, a `Float32`, or, with `dims` (a dimension or a tuple of them), the sums along those
dimensions, kept with size 1.

TODO: Sum with one loop over the elements of `a`.

APPROACH:
1. Without `dims`: add up every element into a `Float32` and return it
2. With `dims`: the size of the result is that of `a`, with 1 in each dimension of `dims`; start from zeros
3. For each `I` in `CartesianIndices(a)`, add `a[I]` to the result at `I` with 1 in the dimensions of `dims`
4. Return the result

EXAMPLE:
```julia
julia> sum_along(Float32[1 2 3; 4 5 6]; dims = 1)
1×3 Matrix{Float32}:
 5.0  7.0  9.0
```
"""
function sum_along(a::AbstractArray; dims = nothing)
	if dims === nothing
		s = 0.0f0
		for x in a
			s += x
		end
		return s
	end
	reduced = Tuple(dims)
	n = ndims(a)
	result = zeros(Float32, ntuple(d -> d in reduced ? 1 : size(a, d), n))
	for I in CartesianIndices(a)
		result[CartesianIndex(ntuple(d -> d in reduced ? 1 : I[d], n))] += a[I]
	end
	return result
end

"""
    mean_along(a; dims = nothing)

The mean of all elements of `a`, or the means along `dims`, kept with size 1.

TODO: Divide the sums by the number of elements in each.

HINT: Along `dims`, each sum has `prod(size(a, d) for d in dims)` elements.
"""
function mean_along(a::AbstractArray; dims = nothing)
	dims === nothing && return sum_along(a) / length(a)
	count = prod(size(a, d) for d in Tuple(dims))
	return divide(sum_along(a; dims), count)
end

"""
    max_along(a; dims = nothing)

The largest element of `a`, or the largest along `dims`, kept with size 1.

TODO: As `sum_along`, with `max` in place of `+`, starting from `-Inf32`.
"""
function max_along(a::AbstractArray; dims = nothing)
	if dims === nothing
		m = -Inf32
		for x in a
			m = max(m, x)
		end
		return m
	end
	reduced = Tuple(dims)
	n = ndims(a)
	result = fill(-Inf32, ntuple(d -> d in reduced ? 1 : size(a, d), n))
	for I in CartesianIndices(a)
		J = CartesianIndex(ntuple(d -> d in reduced ? 1 : I[d], n))
		result[J] = max(result[J], a[I])
	end
	return result
end
