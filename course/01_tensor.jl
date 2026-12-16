# Module 01 of Spinther: Tensor Foundation.
# The source of the notebook notebooks/01_tensor.ipynb, of src/tensor.jl and of test/modules/01_tensor.jl, which
# scripts/build_course.jl writes from it: edit this file, never those. Cells begin with a line `# %%`:
# `# %% [markdown]` a text cell, its text between `#=` and `=#`; `# %% export` code that is also in the package, in
# whose student version the lines between `# BEGIN SOLUTION` and `# END SOLUTION` are left for the learner to write;
# `# %% test` a test, also run by the package's tests; `# %%` code of the notebook alone.

# %% [markdown]
#=
# Module 01: Tensor Foundation

Welcome to Module 01! You are about to build the arrays that every other module of Spinther computes with: their
arithmetic, broadcasting, matrix multiplication, shapes and reductions, each written by you, in Julia, with nothing
imported.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 01: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: Nothing yet: this is the foundation.
**You'll Build**: Tensors with element-wise arithmetic and broadcasting, matrix multiplication, reshaping, permuting
and reductions.
**You'll Enable**: Activations, layers and every later component of the framework.

**Connection Map**:
```
Julia arrays → Tensor operations → Activations (Module 02)
(raw memory)   (written by you)    (non-linearity)
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Make tensors, Julia arrays of `Float32`, from numbers, arrays and lists of arrays
2. Write broadcasting yourself, and know how Julia's rule differs from NumPy's
3. Write matrix multiplication with loops, and check its shapes first
4. Reshape and permute tensors, and know when the memory is shared and when it is copied
5. Measure how column-major memory makes one loop order much faster than the other
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/01_tensor.ipynb`.
**Building Side:** The same functions, as Spinther's authors wrote them, are in the package, in `src/tensor.jl`.

```julia
using Spinther   # every later module starts here: tensor, add, matmul, sum_along, ...
```

**Why this matters:**
- **Learning:** every operation on tensors in one module, so that you see them together
- **Building:** later modules use these functions from the package, so a module you have not finished never blocks
  the next one
- **Comparison:** each function can be checked against Julia's own, which you will do at the end
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: None: this is the foundation module.

**External Dependencies**: None. Julia's `Array` is the memory a tensor lives in, as NumPy's array is in TinyTorch;
every operation on it is written here, not taken from Julia's library.

**Spinther Dependencies**: None. Every other module uses this one.

**Dependency Flow**:
```
Module 01 (Tensor) → every other module
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **7.5.1 Tensors** (p. 333): what a tensor carries besides its numbers, its shape, data type and strides, and in
  7.5.1.2 how its axes are laid out in memory. The book's frameworks store rows together; Julia stores columns
  together, which is why the batch is the last dimension here.
- **7.5.4.2 Basic numerical operations** (p. 340): the matrix product (GEMM), to which nearly all of a network's
  arithmetic reduces.
- **5.4.2.2 Matrix multiplication formulation** (p. 205): a layer's forward pass over a batch as one matrix product.
=#

# %% export
export tensor, memory_footprint, numel, as_tensor, BYTES_PER_FLOAT32, MB_TO_BYTES
export broadcast_shape, source_index, elementwise, add, subtract, multiply, divide
export check_matmul_shapes, matmul
export infer_shape, reshape_to, permute, transpose_dims, masked_fill
export sum_along, mean_along, max_along

"""The bytes of one `Float32`."""
const BYTES_PER_FLOAT32 = 4

"""A megabyte, 10^6 bytes, the unit used throughout Spinther."""
const MB_TO_BYTES = 1_000_000

# %% [markdown]
#=
## 💡 Introduction: What Is a Tensor?

A tensor is an array of numbers with any number of dimensions, the container of all data in machine learning:

| Dimensions | Name | Size in Julia | Example | Role in a model |
| :--- | :--- | :--- | :--- | :--- |
| **0** | Scalar | `()` | `5.0` | a loss, a learning rate |
| **1** | Vector | `(D,)` | `[1.0, 2.0, 3.0]` | a bias, a sequence of tokens |
| **2** | Matrix | `(D, N)` | `[1 2; 3 4]` | a layer's weights, a batch of feature vectors |
| **3** | 3-tensor | `(D, S, N)` | features × sequence × batch | a batch of token sequences in a transformer |
| **4** | 4-tensor | `(W, H, C, N)` | width × height × channels × batch | a batch of images in a convolutional network |

Look at the last column of sizes: in Julia **the batch is the last dimension**, where PyTorch and TinyTorch put it
first. That is not a taste. It follows from how Julia lays an array out in memory, which you will measure at the end
of this module, and Julia's machine-learning libraries, Flux and Lux, do the same.

A model is a chain of operations on tensors:

$$\underbrace{\mathbf{X}}_{(D_0, N)} \xrightarrow{\mathbf{W}_1} \underbrace{\mathbf{H}_1}_{(D_1, N)}
\xrightarrow{\mathbf{W}_2} \underbrace{\mathbf{H}_2}_{(D_2, N)} \xrightarrow{\mathbf{W}_3}
\underbrace{\hat{\mathbf{Y}}}_{(C, N)}$$

### Why Tensors Matter in ML Systems

How a tensor sits in memory decides how fast every operation on it runs. A framework is, first of all, a careful
owner of memory: what is copied, what is shared, in which order it is read.
=#

# %% [markdown]
#=
## 📐 Foundations: Mathematical Background

### Core Operations We'll Implement

| Category | Operations | Spinther | Size of the result |
| :--- | :--- | :--- | :--- |
| **Element-wise** | addition, subtraction, multiplication, division | `add(a, b)`, `subtract`, `multiply`, `divide` | broadcast from both sizes |
| **Linear algebra** | matrix product | `matmul(a, b)` | $(M, K) \times (K, N) \to (M, N)$ |
| **Shape** | reshape, permute, transpose, mask | `reshape_to`, `permute`, `transpose_dims`, `masked_fill` | the same elements, grouped anew |
| **Reductions** | sum, mean, maximum | `sum_along(a; dims)`, `mean_along`, `max_along` | size 1 in the dimensions reduced |

### Broadcasting: Making Tensors Work Together

Broadcasting lets tensors of different sizes meet in one operation, by repeating a tensor along a dimension where
its size is 1. Julia **aligns sizes from the first dimension**, and treats missing trailing dimensions as 1. NumPy
aligns them from the last. So in Julia a vector is a *column*:

$$\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} + \begin{bmatrix} 10 \\ 20 \end{bmatrix} =
\begin{bmatrix} 11 & 12 \\ 23 & 24 \end{bmatrix}
\qquad \text{sizes } (2, 2) \text{ and } (2,) \to (2, 2)$$

and a row is a $1 \times N$ matrix, written `[10 20]`:

$$\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} + \begin{bmatrix} 10 & 20 \end{bmatrix} =
\begin{bmatrix} 11 & 22 \\ 13 & 24 \end{bmatrix}
\qquad \text{sizes } (2, 2) \text{ and } (1, 2) \to (2, 2)$$

The rule, one dimension at a time: two sizes agree when they are equal or one of them is 1, and the result takes the
larger. Sizes $(3, 2)$ and $(4,)$ do not agree: $3 \neq 4$.

**Memory Layout**: Julia stores an array **column by column** (column-major, as Fortran and MATLAB do); NumPy stores
it row by row. The matrix

$$\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}$$

lies in memory as `1 4 2 5 3 6`. Walking down a column reads neighbouring bytes; walking along a row jumps over a
whole column at each step:

| Traversal | Memory read | Cache |
| :--- | :--- | :--- |
| **Down a column** | `1 4`: consecutive | 🟢 each 64-byte cache line is used in full |
| **Along a row** | `1 2 3`: a column's length apart | 🔴 a new cache line at each step, once columns are long |

A $2 \times 3$ matrix fits in one cache line, so here it makes no difference; with columns longer than a cache line,
which every real matrix has, it does. The Systems Analysis section measures it on a $4000 \times 4000$ matrix.
=#

# %% [markdown]
#=
## 🏗️ Implementation: Building Tensor Foundation

A tensor in Spinther is a Julia `Array{Float32}`: Julia's arrays already know their size and own their memory, as
NumPy's do for TinyTorch. What Spinther adds are the operations, as plain functions that take tensors and return new
ones. This is Julia's own style: functions and methods for each kind of argument, not methods attached to an object.
When Module 06 adds automatic differentiation, each of these functions gets its rule for the gradient, beside it.

### Tensor Creation and Initialisation

`tensor(data)` turns what it is given into a tensor of `Float32`:

```
5             →  a 0-dimensional tensor, size ()
[1, 2, 3]     →  size (3,)
[1 2 3; 4 5 6] → size (2, 3)
[t1, t2, t3]  →  the tensors stacked along a new last dimension: three of size (2,) make (2, 3)
```

Why `Float32`? A literal such as `1.5` is a `Float64` in Julia, eight bytes. Machine learning works in four, or
fewer: half the memory, and twice the numbers in each cache line. And why stack along a new *last* dimension? Because
the batch is last: three samples of size $(2,)$ make a batch of size $(2, 3)$, each sample a column.
=#

# %% export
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
	# BEGIN SOLUTION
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
	# END SOLUTION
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

# %% [markdown]
#=
### 🧪 Unit Test: Tensor Creation

This test checks that `tensor` makes `Float32` arrays of the right size from every kind of input.

**What we're testing**: tensors made from numbers, vectors, matrices and vectors of arrays
**Why it matters**: every other operation starts from a tensor
**Expected**: the sizes `()`, `(3,)`, `(2, 3)` and, for three stacked vectors of 2, `(2, 3)`; always `Float32`; a
new array, never the one given
=#

# %% test
function test_unit_tensor_creation()
	println("🧪 Unit Test: Tensor Creation...")
	scalar = tensor(5.0)
	@assert size(scalar) == () && scalar[] == 5.0f0 && eltype(scalar) == Float32
	vector = tensor([1, 2, 3])
	@assert size(vector) == (3,) && vector == Float32[1, 2, 3] && eltype(vector) == Float32
	matrix = tensor([1 2 3; 4 5 6])
	@assert size(matrix) == (2, 3) && matrix[2, 1] == 4.0f0
	stacked = tensor([[1, 2], [3, 4], [5, 6]])
	@assert size(stacked) == (2, 3) && stacked[:, 2] == Float32[3, 4]
	original = Float32[1, 2, 3]
	copied = tensor(original)
	copied[1] = 100
	@assert original[1] == 1.0f0 "tensor must copy its input, not share it"
	@assert memory_footprint(tensor(zeros(1000, 1000))) == 4_000_000
	@assert numel(matrix) == 6
	failed = try
		tensor([[1, 2], [3, 4, 5]])
		false
	catch error
		error isa DimensionMismatch
	end
	@assert failed "stacking arrays of different sizes must throw a DimensionMismatch"
	println("✅ Tensor creation works correctly!")
end

test_unit_tensor_creation()

# %% [markdown]
#=
## 🏗️ Element-wise Arithmetic Operations

### Why Element-wise Operations Matter

Adding a bias, scaling by a learning rate, multiplying by a mask: most of the arithmetic of a network is done one
element at a time, between tensors whose sizes broadcast.

### Broadcasting, Written by You

Two steps. First the size of the result, from the two sizes, dimension by dimension:

```
broadcast_shape((2, 3), (2,))   → (2, 3)      the vector is a column, repeated along dimension 2
broadcast_shape((2, 3), (1, 3)) → (2, 3)      the row is repeated along dimension 1
broadcast_shape((), (2, 2))     → (2, 2)      a scalar is repeated everywhere
broadcast_shape((3, 2), (4,))   → DimensionMismatch: 3 and 4
```

Then each element of the result, from the elements of the inputs. An element of the result at position `I` comes
from the element of an input at the same position, except in the dimensions where that input has size 1, where it
comes from position 1. That is `source_index(I, x)`, given below. With it, one loop over the positions of the result
computes any element-wise operation, `elementwise(op, a, b)`: you write that loop.
=#

# %% export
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
	# BEGIN SOLUTION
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
	# END SOLUTION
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
	# BEGIN SOLUTION
	a, b = as_tensor(a), as_tensor(b)
	result = Array{Float32}(undef, broadcast_shape(size(a), size(b)))
	for I in CartesianIndices(result)
		result[I] = op(a[source_index(I, a)], b[source_index(I, b)])
	end
	return result
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Broadcasting

This test checks `broadcast_shape` and `elementwise` against Julia's own broadcasting, `.+`, which you are not
allowed to use but may compare with.

**What we're testing**: the sizes and the values of broadcast operations
**Why it matters**: a bias added to a batch, a mask applied to scores: all of it is broadcasting
**Expected**: the same sizes and values as Julia's `.+`, and a `DimensionMismatch` for sizes that do not agree
=#

# %% test
function test_unit_broadcasting()
	println("🧪 Unit Test: Broadcasting...")
	@assert broadcast_shape((2, 3), (2,)) == (2, 3)
	@assert broadcast_shape((2, 3), (1, 3)) == (2, 3)
	@assert broadcast_shape((), (2, 2)) == (2, 2)
	@assert broadcast_shape((4, 1, 3), (1, 5)) == (4, 5, 3)
	mismatch = try
		broadcast_shape((3, 2), (4,))
		false
	catch error
		error isa DimensionMismatch
	end
	@assert mismatch "sizes (3, 2) and (4,) must not broadcast"
	m = Float32[1 2; 3 4]
	for other in (Float32[10, 20], Float32[10 20], 5.0f0, Float32[1 1; 2 2])
		@assert elementwise(+, m, other) == (m .+ other)
		@assert elementwise(+, other, m) == (other .+ m)
	end
	@assert size(elementwise(*, ones(Float32, 4, 1, 3), ones(Float32, 1, 5))) == (4, 5, 3)
	println("✅ Broadcasting works correctly!")
end

test_unit_broadcasting()

# %% [markdown]
#=
### Implement: Add, Subtract, Multiply, Divide

Each is one line now: `elementwise` with the right operation. They are functions of their own, not just
`elementwise(+, ...)`, because Module 06 gives each its own rule for the gradient.
=#

# %% export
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
	# BEGIN SOLUTION
	return elementwise(+, a, b)
	# END SOLUTION
end

"""
    subtract(a, b)

Element-wise difference `a - b`, broadcast.

TODO: Return the element-wise difference.
"""
function subtract(a, b)
	# BEGIN SOLUTION
	return elementwise(-, a, b)
	# END SOLUTION
end

"""
    multiply(a, b)

Element-wise product of `a` and `b`, broadcast: not the matrix product, which is `matmul`.

TODO: Return the element-wise product.
"""
function multiply(a, b)
	# BEGIN SOLUTION
	return elementwise(*, a, b)
	# END SOLUTION
end

"""
    divide(a, b)

Element-wise quotient `a / b`, broadcast.

TODO: Return the element-wise quotient.

HINT: Do not guard against zero: a `Float32` divided by zero is `Inf`, which is the honest answer.
"""
function divide(a, b)
	# BEGIN SOLUTION
	return elementwise(/, a, b)
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Arithmetic Operations

**What we're testing**: the four operations, between tensors and with numbers
**Why it matters**: every layer is built from them
**Expected**: the values of Julia's `.+`, `.-`, `.*` and `./`, and inputs left unchanged
=#

# %% test
function test_unit_arithmetic_operations()
	println("🧪 Unit Test: Arithmetic Operations...")
	a, b = Float32[1 2; 3 4], Float32[5 6; 7 8]
	@assert add(a, b) == a .+ b
	@assert subtract(a, b) == a .- b
	@assert multiply(a, b) == a .* b
	@assert divide(a, b) ≈ a ./ b
	@assert add(a, 1) == a .+ 1 && subtract(10, a) == 10 .- a
	@assert multiply(2, a) == 2 .* a && divide(a, 2) == a ./ 2
	@assert divide(Float32[1], Float32[0]) == Float32[Inf]
	@assert a == Float32[1 2; 3 4] "an operation must not change its inputs"
	@assert eltype(add(a, b)) == Float32
	println("✅ Arithmetic operations work correctly!")
end

test_unit_arithmetic_operations()

# %% [markdown]
#=
## 🏗️ Matrix Multiplication: The Core Computational Operation

### Why Matrix Multiplication Matters

A layer of a network is a matrix product: weights of size $(D_{out}, D_{in})$ times a batch of size $(D_{in}, N)$
gives $(D_{out}, N)$. Most of the arithmetic of training and inference is in matrix products.

### Matrix Multiplication Visualization

Each element of the result is the dot product of a row of $A$ and a column of $B$:

$$C_{ij} = \sum_{k=1}^{K} A_{ik} B_{kj}, \qquad
\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix} =
\begin{bmatrix} 1 \cdot 5 + 2 \cdot 7 & 1 \cdot 6 + 2 \cdot 8 \\ 3 \cdot 5 + 4 \cdot 7 & 3 \cdot 6 + 4 \cdot 8
\end{bmatrix} = \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}$$

### Computational Complexity and Performance

An $(M, K) \times (K, N)$ product takes $M \cdot N \cdot K$ multiplications and as many additions: two $1000 \times
1000$ matrices, two billion operations. Your loops will be slow beside Julia's `*`, which calls a BLAS library tuned
for the processor; Module 17 (Acceleration) closes part of that gap.

### Shape Validation for Matrix Multiplication

In Julia a vector is a column, so the cases are:

| `a` | `b` | Result | Condition |
| :--- | :--- | :--- | :--- |
| $(M, K)$ | $(K, N)$ | $(M, N)$ | matrix × matrix |
| $(M, K)$ | $(K,)$ | $(M,)$ | matrix × vector |
| $(K,)$ | $(K,)$ | $()$ | the dot product of two vectors |
| $(M, K, B)$ | $(K, N, B)$ | $(M, N, B)$ | a batch of $B$ products, the batch last |

Anything else is an error, with a message that says why. A vector times a matrix is one of them: a vector is a
column, so turn it into a row first, `reshape_to(v, 1, :)`.
=#

# %% export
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
	# BEGIN SOLUTION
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
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Validate Matmul Shapes

**What we're testing**: the sizes `check_matmul_shapes` accepts and those it refuses
**Why it matters**: a clear error at the multiplication saves hours of looking for a wrong size later
**Expected**: nothing for sizes that agree, `DimensionMismatch` or `ArgumentError` otherwise
=#

# %% test
function test_unit_validate_matmul_shapes()
	println("🧪 Unit Test: Validate Matmul Shapes...")
	accepted(a, b) = (check_matmul_shapes(a, b); true)
	refused(a, b, kind) = try
		check_matmul_shapes(a, b)
		false
	catch error
		error isa kind
	end
	@assert accepted(ones(Float32, 2, 3), ones(Float32, 3, 4))
	@assert accepted(ones(Float32, 2, 3), ones(Float32, 3))
	@assert accepted(ones(Float32, 3), ones(Float32, 3))
	@assert accepted(ones(Float32, 2, 3, 5), ones(Float32, 3, 4, 5))
	@assert refused(ones(Float32, 2, 3), ones(Float32, 2, 4), DimensionMismatch)
	@assert refused(ones(Float32, 3), ones(Float32, 4), DimensionMismatch)
	@assert refused(ones(Float32, 2, 3, 5), ones(Float32, 3, 4, 6), DimensionMismatch)
	@assert refused(fill(1.0f0), ones(Float32, 2), ArgumentError)
	@assert refused(ones(Float32, 3), ones(Float32, 3, 4), ArgumentError)
	println("✅ Matmul shape validation works correctly!")
end

test_unit_validate_matmul_shapes()

# %% [markdown]
#=
### Implement: MatMul

Write the product with loops, one dot product for each element of the result. The order of the loops matters for
speed: Julia reads a column fastest, so let the row index `i` change in the innermost loop over the result and keep
the sum over `k` inside it, or the other way round; you will measure such orders in the Systems Analysis section.
=#

# %% export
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
	# BEGIN SOLUTION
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
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Matrix Multiplication

**What we're testing**: products of every kind, against Julia's `*`, which calls BLAS
**Why it matters**: the matrix product is the heart of every layer
**Expected**: the values of Julia's `*`, to the rounding of `Float32`
=#

# %% test
function test_unit_matrix_multiplication()
	println("🧪 Unit Test: Matrix Multiplication...")
	@assert matmul(Float32[1 2; 3 4], Float32[5 6; 7 8]) == Float32[19 22; 43 50]
	a, b = Float32.(reshape(1:12, 3, 4)) ./ 7, Float32.(reshape(1:20, 4, 5)) ./ 11
	@assert size(matmul(a, b)) == (3, 5) && matmul(a, b) ≈ a * b
	v = Float32[1, -2, 3, 0.5]
	@assert size(matmul(a, v)) == (3,) && matmul(a, v) ≈ a * v
	@assert size(matmul(v, v)) == () && matmul(v, v)[] ≈ v' * v
	batch_a, batch_b = cat(a, 2a; dims = 3), cat(b, -b; dims = 3)
	product = matmul(batch_a, batch_b)
	@assert size(product) == (3, 5, 2) && product[:, :, 1] ≈ a * b && product[:, :, 2] ≈ (2a) * (-b)
	println("✅ Matrix multiplication works correctly!")
end

test_unit_matrix_multiplication()

# %% [markdown]
#=
## 🏗️ Shape Manipulation: Reshape and Permute

### Why Shape Manipulation Matters

Data change shape all along a network: images flattened before a dense layer, heads split and merged in attention,
a batch dimension added to a single sample.

$$\underbrace{\mathbf{X}_{(224, 224, 3, 32)}}_{\text{a batch of images}} \xrightarrow{\text{convolutions}}
\underbrace{\mathbf{F}_{(7, 7, 512, 32)}}_{\text{feature maps}} \xrightarrow{\text{pooling}}
\underbrace{\mathbf{H}_{(512, 32)}}_{\text{embeddings}} \xrightarrow{\text{dense}}
\underbrace{\hat{\mathbf{Y}}_{(10, 32)}}_{\text{class scores}}$$

### Reshape: The Same Memory, Grouped Anew

A reshape keeps the elements in memory where they are and changes only how they are grouped. In Julia, column by
column:

```
[1, 2, 3, 4, 5, 6]  →  reshape to (2, 3)  →  1 3 5
                                              2 4 6
```

Julia's `reshape` returns an array that **shares the memory** of the original, at no cost: change an element of one
and the other changes too. TinyTorch copies instead, so that each tensor owns its memory. Spinther follows Julia, and
the test below shows the sharing: know it, and `copy` when you need a tensor of your own. One size may be given as
`-1` (or `:`), "whatever is left": six elements reshaped to `(2, -1)` are `(2, 3)`. You write that inference.

### Permute and Transpose: Moving the Elements

Permuting the dimensions of a tensor, or transposing the two first, does move elements: the result is a new array in
which `result[j, i] = a[i, j]`. Julia's `transpose` and `PermutedDimsArray` avoid the copy by reading the same memory
in another order, a *view*, at the price of slower reads later. Your `permute` copies, so that the result is laid out
in the order it will be read.

| Operation | Julia | Spinther | Memory |
| :--- | :--- | :--- | :--- |
| **reshape** | shares the memory | `reshape_to`: shares, as Julia | O(1) |
| **permute** | `permutedims` copies; `PermutedDimsArray` is a view | `permute`: copies | O(N) |
| **transpose** | `transpose` is a view | `transpose_dims`: copies | O(N) |
=#

# %% export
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
	# BEGIN SOLUTION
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
	# END SOLUTION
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
	# BEGIN SOLUTION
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
	# END SOLUTION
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
	# BEGIN SOLUTION
	ndims(a) < 2 && return Array{Float32}(a)
	order = collect(1:ndims(a))
	order[d1], order[d2] = order[d2], order[d1]
	return permute(a, order)
	# END SOLUTION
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
	# BEGIN SOLUTION
	broadcast_shape(size(a), size(mask)) == size(a) || throw(DimensionMismatch(
		"The mask, of size $(size(mask)), does not broadcast to $(size(a))"))
	result = Array{Float32}(a)
	for I in CartesianIndices(result)
		if mask[source_index(I, mask)]
			result[I] = value
		end
	end
	return result
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Shape Manipulation

**What we're testing**: reshapes with inferred sizes and their shared memory, permutations and transposes against
Julia's `permutedims`, and masks
**Why it matters**: a wrong reshape gives no error, only wrong results
**Expected**: Julia's results, a reshape that shares memory, a permute that does not
=#

# %% test
function test_unit_shape_manipulation()
	println("🧪 Unit Test: Shape Manipulation...")
	@assert infer_shape(6, (2, -1)) == (2, 3) && infer_shape(6, (:, 3)) == (2, 3) && infer_shape(24, (2, 3, 4)) == (2, 3, 4)
	refused(dims, kind) = try
		infer_shape(6, dims)
		false
	catch error
		error isa kind
	end
	@assert refused((2, 4), DimensionMismatch) && refused((4, -1), DimensionMismatch)
	@assert refused((-1, -1), ArgumentError) && refused((0, 6), ArgumentError) && refused((-2, 3), ArgumentError)
	v = Float32[1, 2, 3, 4, 5, 6]
	m = reshape_to(v, 2, -1)
	@assert m == Float32[1 3 5; 2 4 6]
	m[1, 1] = 100
	@assert v[1] == 100 "reshape_to must share the memory of its input, as Julia's reshape does"
	x = Float32.(reshape(1:24, 2, 3, 4))
	@assert permute(x, (3, 1, 2)) == permutedims(x, (3, 1, 2))
	@assert transpose_dims(Float32[1 2 3; 4 5 6]) == Float32[1 4; 2 5; 3 6]
	@assert transpose_dims(x) == permutedims(x, (2, 1, 3)) && transpose_dims(x, 1, 3) == permutedims(x, (3, 2, 1))
	p = permute(x, (2, 1, 3))
	p[1] = -1
	@assert x[1] == 1 "permute must copy"
	@assert transpose_dims(Float32[1, 2]) == Float32[1, 2]
	scores = Float32[1 2; 3 4]
	@assert masked_fill(scores, [true false; false true], -Inf32) == Float32[-Inf 2; 3 -Inf]
	@assert masked_fill(scores, [false true], 0) == Float32[1 0; 3 0]
	@assert scores == Float32[1 2; 3 4] "masked_fill must not change its input"
	println("✅ Shape manipulation works correctly!")
end

test_unit_shape_manipulation()

# %% [markdown]
#=
## 🏗️ Reduction Operations: Aggregating Information

### Why Reductions Are Crucial in ML

| Reduction | Spinther | Size | Use |
| :--- | :--- | :--- | :--- |
| **one value per feature** | `mean_along(x; dims = 2)` | $(D, N) \to (D, 1)$ | the means of batch normalisation |
| **one value per sample** | `sum_along(x; dims = 1)` | $(D, N) \to (1, N)$ | the norm of each sample |
| **over the image** | `mean_along(x; dims = (1, 2))` | $(W, H, C, N) \to (1, 1, C, N)$ | global average pooling |
| **everything** | `sum_along(x)` | a number | a loss |

### Understanding Dimension Operations

As Julia's `sum(x; dims = d)`, a reduction along dimension `d` **keeps that dimension, with size 1**, so that the
result still broadcasts against `x`: `subtract(x, mean_along(x; dims = 2))` centres each feature. Given

$$\mathbf{X} = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}:\quad
\text{sum}(\mathbf{X}) = 21, \quad
\text{sum}(\mathbf{X}; \text{dims}=1) = \begin{bmatrix} 5 & 7 & 9 \end{bmatrix}, \quad
\text{sum}(\mathbf{X}; \text{dims}=2) = \begin{bmatrix} 6 \\ 15 \end{bmatrix}$$

### Memory and Performance Considerations

All reductions read each element once, $O(N)$. In which order is up to you: the loop over `CartesianIndices(x)` reads
memory in order, column by column, whatever the dimensions reduced, which is the fast way in Julia.
=#

# %% export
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
	# BEGIN SOLUTION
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
	# END SOLUTION
end

"""
    mean_along(a; dims = nothing)

The mean of all elements of `a`, or the means along `dims`, kept with size 1.

TODO: Divide the sums by the number of elements in each.

HINT: Along `dims`, each sum has `prod(size(a, d) for d in dims)` elements.
"""
function mean_along(a::AbstractArray; dims = nothing)
	# BEGIN SOLUTION
	dims === nothing && return sum_along(a) / length(a)
	count = prod(size(a, d) for d in Tuple(dims))
	return divide(sum_along(a; dims), count)
	# END SOLUTION
end

"""
    max_along(a; dims = nothing)

The largest element of `a`, or the largest along `dims`, kept with size 1.

TODO: As `sum_along`, with `max` in place of `+`, starting from `-Inf32`.
"""
function max_along(a::AbstractArray; dims = nothing)
	# BEGIN SOLUTION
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
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Reduction Operations

**What we're testing**: sums, means and maxima over everything and along dimensions, against Julia's `sum`, `mean`
and `maximum` with `dims`
**Why it matters**: losses, normalisation and pooling are reductions
**Expected**: Julia's values and sizes, the dimensions reduced kept with size 1
=#

# %% test
function test_unit_reduction_operations()
	println("🧪 Unit Test: Reduction Operations...")
	x = Float32[1 2 3; 4 5 6]
	@assert sum_along(x) == 21 && mean_along(x) == 3.5 && max_along(x) == 6
	@assert sum_along(x; dims = 1) == Float32[5 7 9] && sum_along(x; dims = 2) == reshape(Float32[6, 15], 2, 1)
	@assert mean_along(x; dims = 2) == reshape(Float32[2, 5], 2, 1)
	@assert max_along(x; dims = 1) == Float32[4 5 6]
	y = Float32.(reshape(1:24, 2, 3, 4)) .- 12
	for dims in (1, 2, 3, (1, 2), (2, 3), (1, 3))
		@assert sum_along(y; dims) == sum(y; dims)
		@assert mean_along(y; dims) ≈ sum(y; dims) ./ prod(size(y, d) for d in dims)
		@assert max_along(y; dims) == maximum(y; dims)
	end
	@assert subtract(x, mean_along(x; dims = 2)) == Float32[-1 0 1; -1 0 1]
	println("✅ Reduction operations work correctly!")
end

test_unit_reduction_operations()

# %% [markdown]
#=
## 🔧 Integration: Bringing It Together

### Linear Transformation Simulation

A dense layer computes $\mathbf{Y} = \mathbf{W}\mathbf{X} + \mathbf{b}$, with the batch last:

$$\underbrace{\mathbf{X}}_{(D_{in}, N)} \xrightarrow{\mathbf{W} \in \mathbb{R}^{D_{out} \times D_{in}}}
\underbrace{\mathbf{W}\mathbf{X}}_{(D_{out}, N)} \xrightarrow{+\,\mathbf{b} \in \mathbb{R}^{D_{out}}}
\underbrace{\mathbf{Y}}_{(D_{out}, N)}$$

Because a vector is a column in Julia, the bias of size $(D_{out},)$ broadcasts across the columns, one per sample,
with nothing to reshape. With two samples as the columns of $\mathbf{X}$:

$$\mathbf{W} = \begin{bmatrix} 0.1 & 0.3 & 0.5 \\ 0.2 & 0.4 & 0.6 \end{bmatrix}, \quad
\mathbf{X} = \begin{bmatrix} 1 & 4 \\ 2 & 5 \\ 3 & 6 \end{bmatrix}, \quad
\mathbf{b} = \begin{bmatrix} 0.1 \\ 0.2 \end{bmatrix}$$

$$\mathbf{W}\mathbf{X} = \begin{bmatrix} 2.2 & 4.9 \\ 2.8 & 6.4 \end{bmatrix}, \qquad
\mathbf{Y} = \begin{bmatrix} 2.3 & 5.0 \\ 3.0 & 6.6 \end{bmatrix}$$

This is the layer of Module 03, of every multilayer perceptron, of the projections of a transformer.
=#

# %%
W = tensor([0.1 0.3 0.5; 0.2 0.4 0.6])
X = tensor([1 4; 2 5; 3 6])
b = tensor([0.1, 0.2])
Y = add(matmul(W, X), b)

# %% [markdown]
#=
### Why This Integration Matters

- **The matrix product** maps each sample's features into a new space
- **Broadcasting** adds one bias to every sample of the batch
- **Sizes** carry the batch through unchanged, last
- **Memory**: each step makes a new tensor and leaves its inputs as they were
=#

# %% [markdown]
#=
## 📊 Systems Analysis: Memory Layout and Performance

One measurement: the same sums, read in two orders. A $4000 \times 4000$ matrix of `Float32` is 64 MB, more than
the caches of a processor hold. Summing each column reads memory in order; summing each row jumps 16,000 bytes at
each step. Both functions do the same 16 million additions. Try a smaller matrix too: at $2000 \times 2000$, 16 MB,
the matrix may fit in the large caches of a recent processor, and the two orders come out close.
=#

# %%
using Random

"""Sum each column, the inner loop down the column: memory read in order."""
function column_sums(m)
	sums = zeros(Float32, size(m, 2))
	for j in axes(m, 2), i in axes(m, 1)
		sums[j] += m[i, j]
	end
	return sums
end

"""Sum each row, the inner loop along the row: a column's length between reads."""
function row_sums(m)
	sums = zeros(Float32, size(m, 1))
	for i in axes(m, 1), j in axes(m, 2)
		sums[i] += m[i, j]
	end
	return sums
end

function analyze_memory_layout(n = 4000)
	println("📊 Analyzing Memory Access Patterns...")
	m = tensor(rand(Xoshiro(7), Float32, n, n))
	column_sums(m), row_sums(m)   # compiled before they are timed
	println("Matrix $(n)×$(n), $(round(memory_footprint(m) / MB_TO_BYTES; digits = 1)) MB")
	column_time = minimum(@elapsed(column_sums(m)) for _ in 1:5)
	row_time = minimum(@elapsed(row_sums(m)) for _ in 1:5)
	println("Down the columns (in memory order): $(round(column_time * 1000; digits = 2)) ms")
	println("Along the rows ($(n * BYTES_PER_FLOAT32) bytes per step): $(round(row_time * 1000; digits = 2)) ms")
	println("Along the rows is $(round(row_time / column_time; digits = 1)) times slower, for the same additions.")
	return row_time / column_time
end

analyze_memory_layout()

# %% [markdown]
#=
**What the measurement shows.** In Julia the fast order is down the columns; in NumPy it would be along the rows. The
rule is the same in both: read memory in the order it is laid out. That is why Spinther, as Flux and Lux, keeps the
batch last: the features of one sample are a column, contiguous in memory, and each sample is read in one sweep.
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again, then the operations working together.
=#

# %% test
function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_tensor_creation()
	test_unit_broadcasting()
	test_unit_arithmetic_operations()
	test_unit_validate_matmul_shapes()
	test_unit_matrix_multiplication()
	test_unit_shape_manipulation()
	test_unit_reduction_operations()
	println("Running integration scenarios...")
	W = tensor([0.1 0.3 0.5; 0.2 0.4 0.6])
	X = tensor([1 4; 2 5; 3 6])
	b = tensor([0.1, 0.2])
	Y = add(matmul(W, X), b)
	@assert size(Y) == (2, 2) && Y ≈ Float32[2.3 5.0; 3.0 6.6]
	@assert W == tensor([0.1 0.3 0.5; 0.2 0.4 0.6]) "the layer must not change its weights"
	batch = tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
	centred = subtract(batch, mean_along(batch; dims = 2))
	@assert size(centred) == (3, 4) && all(abs.(sum_along(centred; dims = 2)) .< 1.0f-5)
	flat = reshape_to(permute(tensor(reshape(1:24, 2, 3, 4)), (2, 1, 3)), :, 4)
	@assert size(flat) == (6, 4) && flat[:, 1] == Float32[1, 3, 5, 2, 4, 6]
	scores = matmul(transpose_dims(X), X)
	@assert scores ≈ X' * X
	println("🎉 ALL TESTS PASSED! Module 01 is complete.")
end

test_module()

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: Memory Layout and Cache Performance

How does column-major storage decide the order of the loops of a matrix product?

**Consider**:
- In `matmul`, which of `i`, `j` and `k` changes fastest, and which memory does each read?
- Rewrite the loops of `row_sums` so that it is as fast as `column_sums` and still returns the sums of the rows.
- Why would an image library written for Julia store a batch as width × height × channels × batch?

**Key Insight**: a framework chooses its layout so that the dimension read most often is the one adjacent in memory.

### Question 2: Batch Processing and Scaling

A layer with weights of size $(256, 784)$ gets a batch of $(784, 32)$. What happens to memory and time when the batch
grows to 64?

**Consider**: the memory of the input, of the weights and of the output; the number of multiplications.

**Key Insight**: the input and output grow with the batch; the weights do not. The work of the product grows with it
too, but each weight read from memory now serves twice as many samples.

### Question 3: Data Type Precision and Memory

`tensor(zeros(1000, 1000))` takes 4 MB. How much did `zeros(1000, 1000)` take before it was converted, and why?

**Key Insight**: Julia's default number type is `Float64`, eight bytes. Models are trained in `Float32`, `Float16` or
`BFloat16`, two bytes, which halves the memory again, at the cost of precision.

### Question 4: Production Scale Memory

A model has 175 billion parameters. How much memory do its weights take in `Float32`? In `Float16`?

**Key Insight**: 700 GB and 350 GB: far more than one accelerator holds. Later modules show the memory that training
adds on top of the weights.

### Question 5: Hardware Awareness

Why is one batched product of size $(10, 10, 1000)$ faster than a thousand products of $(10, 10)$?

**Key Insight**: each call has a fixed cost, to start it, to check its sizes, on a GPU to launch a kernel. For small
products that cost is most of the time; one call for the whole batch pays it once.
=#

# %% [markdown]
#=
## ⭐ Aha Moment: Your Tensor Works Like Julia's

**What you built:** arrays with your own broadcasting, matrix product, reshapes, permutations and reductions.

**Why it matters:** each gives the same answer as Julia's own, which you may now use with an understanding of what it
does. Yours are slower, on purpose: your matrix product is a loop where Julia calls BLAS. Later modules replace that
one choice at a time; what the functions do will not change.
=#

# %%
function demo_tensor()
	println("🎯 AHA MOMENT: Your Tensor Works Like Julia's")
	a, b = tensor([1, 2, 3]), tensor([4 5; 6 7; 8 9])
	println("Yours:   add(a, b)  = ", add(a, b))
	println("Julia's: a .+ b     = ", a .+ b)
	println("Match: ", add(a, b) == a .+ b)
	println("Yours:   matmul(transpose_dims(b), a) = ", matmul(transpose_dims(b), a))
	println("Julia's: b' * a                      = ", b' * a)
	println("Match: ", matmul(transpose_dims(b), a) ≈ b' * a)
	println("✨ Your tensors give Julia's answers, written by you.")
end

demo_tensor()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Tensor Foundation

Congratulations! You have built the tensors the rest of Spinther computes with.

### Key Accomplishments
- Tensors of `Float32` from numbers, arrays and lists of samples, stacked with the batch last
- Broadcasting, written by you, by Julia's rule: dimensions matched from the first
- The matrix product with loops, its sizes checked first, batched with the batch last
- Reshapes that share memory, permutations that copy, masks, and reductions that keep their dimensions
- All tests pass (`test_module()`)

### Systems Insights Discovered
- Julia stores arrays column by column: reading down a column was several times faster than along a row, for the
  same additions
- The batch is last in Julia for that reason: each sample is a column, contiguous in memory
- A reshape can be free, because it moves nothing; a permute moves every element
- A literal such as `1.5` is a `Float64`, eight bytes: converting to `Float32` halves the memory

### Ready for Next Steps
Your functions are also those of the package: later modules start with `using Spinther`.

**Next**: Module 02 adds activations, the non-linear functions between layers.
=#
