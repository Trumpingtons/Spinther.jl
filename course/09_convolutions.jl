# Module 09 of Spinther: Convolutions.
# The source of notebooks/09_convolutions.ipynb, src/convolutions.jl and test/modules/09_convolutions.jl, written from
# it by scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 09: Convolutions

Welcome to Module 09! You are about to build the operations that let a network see images: convolution, which
slides small learned filters across an image, pooling, which summarises its windows, and batch normalisation, which
keeps the values of a deep network in range.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 09: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: Tensors, activations, layers, losses, the data loader, autograd, optimisers and the training loop
(Modules 01 to 08).
**You'll Build**: `conv2d`, `maxpool2d` and `avgpool2d`, written as loops, and the layers `Conv2d`, `MaxPool2d`,
`AvgPool2d` and `BatchNorm2d`, which compose into a convolutional network.
**You'll Enable**: Convolutional neural networks (CNNs), for images and for any data laid out on a grid.

**Connection Map**:
```
Layers (Module 03) ┐
Autograd (Module 06) ├→ Convolutions → Tokenisation (Module 10), the second kind of input
Training (Module 08) ┘
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Write a convolution as seven nested loops, and count its cost, $B \cdot C_{\text{out}} \cdot H_{\text{out}} \cdot W_{\text{out}} \cdot K_h \cdot K_w \cdot C_{\text{in}}$ multiply-adds
2. Write max and average pooling, which shrink an image's grid and make a network tolerant of small shifts
3. Write batch normalisation, with batch statistics in training and running statistics in inference
4. Compose a CNN, and see it recognise a pattern at positions it never saw in training
5. Measure what the order of the loops, a lowering to one matrix product, and the values kept for the walk back cost
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/09_convolutions.ipynb`.
**Building Side:** The same code is in the package, in `src/convolutions.jl`.

```julia
using Spinther   # Conv2d, MaxPool2d, AvgPool2d, BatchNorm2d, flatten, simple_cnn, and Modules 01 to 08
```

**Why this matters:**
- **Learning:** the arithmetic of computer vision, every loop of it in front of you
- **Building:** `Conv2d` and its companions are layers like `Linear`: they go into `Sequential` and train with
  Module 08's `Trainer`
- **Comparison:** TinyTorch's layers follow PyTorch: they hold their weights, and images are `(N, C, H, W)`. Here
  they follow Lux, whose layers are `Conv`, `MaxPool`, `MeanPool`, `BatchNorm` and `FlattenLayer`: a layer is a
  description, its parameters come from `setup`, batch normalisation's running statistics are in its state beside
  `training`, and the batch is the last dimension. One difference to know: Lux's `Conv` flips its kernel, a true
  convolution, unless given `cross_correlation = true`; PyTorch's, TinyTorch's and this module's do not
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: Modules 01 (Tensor), 02 (Activations), 03 (Layers), 06 (Autograd) and 08 (Training).

**External Dependencies**: Julia's standard library `Random`.

**Spinther Dependencies**: `add` and `reshape_to` of Module 01, `relu` of Module 02, `Layer`, `setup`, `Linear` and
`Sequential` of Module 03, `Variable`, `value`, `record` and `rrule` of Module 06, and the `Trainer` of Module 08,
which trains the network at the end. All from the package, so that this module works whether or not you finished
those.

**Dependency Flow**:
```
x (H, W, C, N) → conv2d → batchnorm → relu → maxpool2d → … → flatten → Linear (Module 03) → loss (Module 04)
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **6.3 CNNs: Spatial Pattern Processing** (p. 245): weight sharing, which keeps a layer's parameters the same
  whatever the size of the image, about 5,575 times fewer than a dense layer's in its example (p. 246).
- **6.3.2 Algorithmic structure** (p. 247): the four-dimensional weight, $K \times K \times C_{\text{in}} \times C_{\text{out}}$,
  the layout of this module; stride, padding and pooling; and translation equivariance, with an edge detector
  (Example 6.3, p. 249) that the ⭐ Aha moment repeats.
- **6.3.3 Computational mapping** (p. 250): the seven nested loops, and im2col, which lowers a convolution to one
  matrix product at the cost of copying the input up to $K^2$ times.
- **6.3.4 System implications** (p. 252): few weights, many multiply-adds for each, and memory taken by the feature
  maps rather than the filters.
- **6.3.5 Depthwise separable convolutions** (p. 254): the factorisation of Reflection Question 5, and why fewer
  operations do not make it as much faster.
- **6.4.2 Normalisation and activation stability** (p. 258): batch normalisation's statistics over the batch and the
  positions, and why sequence models use layer normalisation instead.
- **7.4.3.2 Saved tensors and the memory-compute trade-off** (p. 328): what a backward pass keeps alive, the question
  max pooling answers by recomputing.

In *Speech and Language Processing* (Jurafsky and Martin), draft of 2026-08-19,
[web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/):

- **16.2 Convolutional Neural Networks** (p. 360): kernels and padding in one dimension, over speech, and why
  libraries skip the flip and compute cross-correlation.
=#

# %%
using Spinther: Layer, setup, parameter_arrays, apply, Sequential, Linear, relu, add, reshape_to, sum_along
using Spinther: Variable, value, record, value_and_gradient, track, trainmode, testmode
using Spinther: cross_entropy_loss, TensorDataset, DataLoader, Adam, Trainer, train_epoch!, evaluate
import Spinther: rrule, initial_parameters, initial_states, parameter_count
using Random

# %% export
export check_image_batch, spatial_pair, output_size, pad_spatial
export conv2d, Conv2d, maxpool2d, MaxPool2d, avgpool2d, AvgPool2d
export channel_statistics, batchnorm, BatchNorm2d, flatten, simple_cnn

# %% [markdown]
#=
## 💡 Introduction: What Are Spatial Operations?

A dense layer treats an image as a list of numbers: it would learn the same edge again at every place it can appear.
Spatial operations keep the image a grid and use its structure.

- **Convolution (`Conv2d`)** slides small learned filters across the grid: the same filter at every position, so
  that a pattern learned in one place is recognised in all.
- **Pooling (`MaxPool2d`, `AvgPool2d`)** summarises each small window by its largest value or its mean: a smaller
  grid, and tolerance to small shifts.

### A Filter Slides Across the Image

For a channel $\mathbf{X}$ and a $K \times K$ kernel $\mathbf{W}$, each output is the dot product of the kernel and
the window under it, counted from 1 as in Julia:
$$Y[i, j] = \sum_{p=1}^{K} \sum_{q=1}^{K} X[i + p - 1,\; j + q - 1] \cdot W[p, q]$$

### Why Spatial Operations Matter

| | Dense (`Linear`) | Convolution (`Conv2d`) | What it buys |
|:---|:---|:---|:---|
| **Input** | a vector of 3,072 | a $32 \times 32$ image of 3 channels | the grid kept |
| **Weights** | $3{,}072 \times 14{,}400 \approx 44.2$ million | $3 \times 3 \times 3 \times 16 = 432$ | about 100,000 times fewer, by sharing |
| **Connections** | every input to every output | a $3 \times 3$ neighbourhood | nearby pixels belong together |
| **A shifted pattern** | must be learned again | found by the same filter | translation equivariance |

### Images in Julia: $(H, W, C, N)$

Module 05 laid an image out as $(H, W)$, or $(H, W, C)$ with channels, and stacked a batch along a new last
dimension: a batch of images is an array $(H, W, C, N)$, height, width, channels and batch, the batch last as
everywhere in Spinther. Julia stores it column by column (Module 01), so one image's column of pixels lies together
in memory, then the next column, then the next channel. PyTorch's images are $(N, C, H, W)$, stored row by row;
Lux's documentation writes WHCN, PyTorch's order read backwards, which is the same bytes. A filter bank is
$(K_h, K_w, C_{\text{in}}, C_{\text{out}})$, the order of the textbook's weight tensor.
=#

# %% [markdown]
#=
## 📐 Foundations: Convolution, Step by Step

A $3 \times 4$ input and a $2 \times 2$ kernel:
$$\mathbf{X} = \begin{bmatrix} 1 & 2 & 3 & 4 \\ 5 & 6 & 7 & 8 \\ 9 & 0 & 1 & 2 \end{bmatrix}, \qquad \mathbf{W} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$$

- **Position $(1, 1)$**: $1 \cdot 1 + 2 \cdot 0 + 5 \cdot 0 + 6 \cdot 1 = 7$
- **Position $(1, 2)$**: $2 \cdot 1 + 3 \cdot 0 + 6 \cdot 0 + 7 \cdot 1 = 9$
- **Position $(1, 3)$**: $3 \cdot 1 + 4 \cdot 0 + 7 \cdot 0 + 8 \cdot 1 = 11$
- **Position $(2, 1)$**: $5 \cdot 1 + 6 \cdot 0 + 9 \cdot 0 + 0 \cdot 1 = 5$
- **Position $(2, 2)$**: $6 \cdot 1 + 7 \cdot 0 + 0 \cdot 0 + 1 \cdot 1 = 7$
- **Position $(2, 3)$**: $7 \cdot 1 + 8 \cdot 0 + 1 \cdot 0 + 2 \cdot 1 = 9$

$$\mathbf{Y} = \begin{bmatrix} 7 & 9 & 11 \\ 5 & 7 & 9 \end{bmatrix}$$

### The Whole Formula

With a batch, channels, a stride $S$ (how far the window moves) and the input padded:
$$Y[i, j, o, b] = \text{bias}[o] + \sum_{c=1}^{C_{\text{in}}} \sum_{p=1}^{K_h} \sum_{q=1}^{K_w} X_{\text{pad}}[(i-1) S_h + p,\; (j-1) S_w + q,\; c,\; b] \cdot W[p, q, c, o]$$

#### A Naming Confession: This Is Cross-Correlation

The sum above is *cross-correlation*: a true convolution flips the kernel first, reading $W[K_h + 1 - p, K_w + 1 - q]$.
PyTorch, TensorFlow and JAX skip the flip, and so do TinyTorch and this module: a learned kernel simply learns
itself flipped, and the two reach the same solutions. Lux and Flux keep the flip by default, so a kernel copied from
PyTorch into Lux needs `cross_correlation = true`. The flip matters when a filter is designed rather than learned:
an edge detector from a signal-processing book.

### Pooling: Summarising Windows

$$\mathbf{X} = \begin{bmatrix} 1 & 3 & 2 & 4 \\ 5 & 6 & 7 & 8 \\ 2 & 9 & 1 & 3 \\ 0 & 1 & 9 & 3 \end{bmatrix}$$

- **Max pooling**, $2 \times 2$ windows, stride 2: $\begin{bmatrix} \max\{1, 3, 5, 6\} & \max\{2, 4, 7, 8\} \\ \max\{2, 9, 0, 1\} & \max\{1, 3, 9, 3\} \end{bmatrix} = \begin{bmatrix} 6 & 8 \\ 9 & 9 \end{bmatrix}$
- **Average pooling**: $\begin{bmatrix} 3.75 & 5.25 \\ 3.00 & 4.00 \end{bmatrix}$

### What One Layer Costs

A first layer of a network for $224 \times 224$ colour images: 64 filters of $3 \times 3 \times 3$, stride 1,
padding 1.

| | Size | Values | Memory |
|:---|:---|---:|---:|
| **Input** | $(224, 224, 3, 1)$ | 150,528 | 602.1 KB |
| **Filters** | $(3, 3, 3, 64)$ | 1,728 | 6.9 KB |
| **Bias** | $(64,)$ | 64 | 256 B |
| **Output** | $(224, 224, 64, 1)$ | 3,211,264 | 12.85 MB |
| **Multiply-adds** | $224 \cdot 224 \cdot 64 \cdot 3 \cdot 3 \cdot 3$ | 86.7 million | |

Memory here is decimal: a KB is $10^3$ bytes and an MB $10^6$. The kernel's size enters squared: from $3 \times 3$
to $7 \times 7$ is $49 / 9 \approx 5.44$ times the work.

### Properties That Make Deep Learning Work
- **Translation equivariance**: shift the input, and the feature map shifts with it, $f(T(x)) = T(f(x))$
- **Weight sharing**: one detector, applied at every position
- **Local connectivity**: nearby pixels carry most of each other's information
- **Hierarchy**: the first layers find edges, later ones combine them into motifs, parts and objects
=#

# %% [markdown]
#=
## 🏗️ Implementation: Building Spatial Operations

Each operation is a function, as in Module 01, with its rule, as in Module 06; each layer calls its function, as
`Linear` calls `matmul`. You write the forward loops: in Julia they are compiled, so a loop written plainly runs at
the speed of the machine, and you will see where that speed goes. The rules, the backward loops, are given, as in
TinyTorch.

### The Seven Loops

```julia
for b in 1:N, o in 1:C_out, j in 1:W_out, i in 1:H_out     # each output: sample, filter, column, row
    total = 0
    for c in 1:C_in, q in 1:K_w, p in 1:K_h                # the window: channel, kernel column, kernel row
        total += X_pad[top + p, left + q, c, b] * W[p, q, c, o]
    end
    Y[i, j, o, b] = total
end
```

Julia lists nested loops in one `for`, the last of them innermost. The outputs are visited in the order Julia stores
them, column by column (Module 01), and each window row by row. TinyTorch's order is another, with the input channel
innermost; 📊 measures what the order costs, and finds that what matters most is something else.

$$\text{multiply-adds} = N \cdot C_{\text{out}} \cdot H_{\text{out}} \cdot W_{\text{out}} \cdot K_h \cdot K_w \cdot C_{\text{in}}$$

A batch of 32 such images through the layer above: $32 \times 64 \times 224 \times 224 \times 27 \approx 2.8$ billion.

### Shared Pieces

Every spatial operation takes a batch of images, and takes a stride, a padding or a window as an integer or as a
pair, `(height, width)`. These two helpers are given.
=#

# %% export
"""
    spatial_pair(n)

`n` as a pair `(height, width)`: `(n, n)` for an integer, the pair itself for a tuple of two integers.
"""
spatial_pair(n::Integer) = (Int(n), Int(n))
spatial_pair(n::Tuple{Integer, Integer}) = (Int(n[1]), Int(n[2]))

"""
    check_image_batch(x, name)

Throws an `ArgumentError` unless `x` is a batch of images, an array `(H, W, C, N)`, saying how to reshape the
commonest mistakes.
"""
function check_image_batch(x, name)
	ndims(x) == 4 && return nothing
	h, w = size(x, 1), ndims(x) >= 2 ? size(x, 2) : 1
	hint = if ndims(x) == 3
		"  💡 One dimension is missing; which one depends on what x holds\n" *
		"  🔧 One image of $(size(x, 3)) channels: reshape(x, $h, $w, $(size(x, 3)), 1); " *
		"a batch of $(size(x, 3)) grey images: reshape(x, $h, $w, 1, $(size(x, 3)))"
	elseif ndims(x) == 2
		"  💡 A matrix is one grey image, without its channel and batch dimensions\n" *
		"  🔧 One grey image: reshape(x, $h, $w, 1, 1)"
	else
		"  💡 $(name) takes (height, width, channels, batch)\n" *
		"  🔧 Reshape the input to four dimensions"
	end
	throw(ArgumentError(
		"$(name) expects a batch of images (H, W, C, N), got $(ndims(x)) dimensions: $(size(x))\n" * hint))
end

# %% [markdown]
#=
### Step 1: The Output's Size

Before the loops, the size of what they fill. Along each dimension:
$$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2P - K}{S} \right\rfloor + 1$$

| Input | Kernel | Padding $P$ | Stride $S$ | Output | |
|:---|:---|:---:|:---:|:---|:---|
| $32 \times 32$ | $3 \times 3$ | 0 | 1 | $30 \times 30$ | valid: smaller by $K - 1$ |
| $32 \times 32$ | $3 \times 3$ | 1 | 1 | $32 \times 32$ | same: the size kept |
| $32 \times 32$ | $3 \times 3$ | 0 | 2 | $15 \times 15$ | strided |
| $32 \times 32$ | $3 \times 3$ | 1 | 2 | $16 \times 16$ | halved, the usual downsampling |
=#

# %% export
"""
    output_size(input, kernel, stride, padding)

The length, along one dimension, of the output of a convolution or a pooling: `⌊(input + 2padding - kernel) / stride⌋
+ 1`; 0 or less when the kernel does not fit in the padded input.

TODO: Apply the formula.

EXAMPLE:
```julia
julia> output_size(32, 3, 1, 1), output_size(32, 3, 1, 0), output_size(32, 3, 2, 0)
(32, 30, 15)
```

HINT: `fld(a, b)` rounds the quotient down, as Python's `//`. Julia's `÷` rounds towards zero: for a kernel of 5 on
an input of 4 with stride 2, `(4 - 5) ÷ 2 + 1` is 1, as if the kernel fitted, where `fld` gives 0.
"""
function output_size(input::Integer, kernel::Integer, stride::Integer, padding::Integer)
	# BEGIN SOLUTION
	return fld(input + 2padding - kernel, stride) + 1
	# END SOLUTION
end

# %% [markdown]
#=
### Step 2: Padding

Padding puts a border of zeros around the image, so that a filter centred on an edge pixel still has a whole window:

$$\begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ 7 & 8 & 9 \end{bmatrix} \quad \xrightarrow{P = 1} \quad \begin{bmatrix} 0 & 0 & 0 & 0 & 0 \\ 0 & 1 & 2 & 3 & 0 \\ 0 & 4 & 5 & 6 & 0 \\ 0 & 7 & 8 & 9 & 0 \\ 0 & 0 & 0 & 0 & 0 \end{bmatrix}$$

Only the first two dimensions, height and width, are padded; channels and batch are not. Module 05's `pad_image`
pads one image; `pad_spatial` pads a batch, each dimension by its own amount, with any value: max pooling pads with
$-\infty$, which never wins a maximum.
=#

# %% export
"""
    pad_spatial(x, padding, value = 0)

`x` with `padding = (ph, pw)` rows of `value` above and below and `pw` columns left and right, along its first two
dimensions, the others unchanged; `x` itself when there is no padding. An integer pads both dimensions alike.

TODO: Make the padded array and copy `x` into its middle.

APPROACH:
1. For `(0, 0)`, return `x` itself: nothing to copy
2. `padded = fill(convert(eltype(x), value), h + 2ph, w + 2pw, size(x)[3:end]...)`
3. Copy `x` into `padded[(ph + 1):(ph + h), (pw + 1):(pw + w), :, …]`, a colon for each other dimension

EXAMPLE:
```julia
julia> size(pad_spatial(ones(Float32, 3, 3, 1, 1), (1, 1)))
(5, 5, 1, 1)
```

HINT: `ntuple(_ -> Colon(), ndims(x) - 2)...` gives the colons, whatever the number of dimensions.
"""
function pad_spatial(x::AbstractArray, padding::Tuple{Integer, Integer}, value = 0)
	all(>=(0), padding) || throw(ArgumentError("pad_spatial: the padding must be at least 0, not $(padding)"))
	# BEGIN SOLUTION
	padding == (0, 0) && return x
	ph, pw = padding
	h, w = size(x, 1), size(x, 2)
	padded = fill(convert(eltype(x), value), h + 2ph, w + 2pw, size(x)[3:end]...)
	padded[(ph + 1):(ph + h), (pw + 1):(pw + w), ntuple(_ -> Colon(), ndims(x) - 2)...] .= x
	return padded
	# END SOLUTION
end

pad_spatial(x::AbstractArray, padding::Integer, value = 0) = pad_spatial(x, spatial_pair(padding), value)

# %% [markdown]
#=
### Step 3: The Convolution

The seven loops, over the padded input. For each output `(i, j)` the window starts below row
`top = (i - 1) * stride[1]` and right of column `left = (j - 1) * stride[2]`; the loops over the window add up
`padded[top + p, left + q, c, b] * weight[p, q, c, o]`. The checks before the loops, and the output's size, are
given.
=#

# %% export
"""
    conv2d(x, weight; stride = 1, padding = 0)

The convolution, without flipping the kernel (cross-correlation), of a batch of images `x`, `(H, W, C_in, N)`, with
the filters `weight`, `(K_h, K_w, C_in, C_out)`: an array `(H_out, W_out, C_out, N)` of `Float32`. `stride` and
`padding` are integers or pairs `(height, width)`; the input is padded with zeros.

TODO: Pad the input and run the seven loops.

APPROACH:
1. `padded = pad_spatial(x, padding)`
2. `y = zeros(Float32, out_h, out_w, out_channels, batch)`
3. For each sample `b`, filter `o`, column `j` and row `i`: `top = (i - 1) * stride[1]`, `left = (j - 1) * stride[2]`
4. Add up `padded[top + p, left + q, c, b] * weight[p, q, c, o]` over `c`, `q` and `p`, into `y[i, j, o, b]`
5. Return `y`

EXAMPLE:
```julia
julia> x = reshape(Float32[1 2 3; 4 5 6; 7 8 9], 3, 3, 1, 1);
julia> conv2d(x, reshape(Float32[1 0; 0 1], 2, 2, 1, 1))[:, :, 1, 1]
2×2 Matrix{Float32}:
  6.0   8.0
 12.0  14.0
```

HINT: Write the loops in the order of the code above, `for b in 1:batch, o in 1:out_channels, j in 1:out_w, i in
1:out_h`: in one `for`, the last is innermost.
"""
function conv2d(x::AbstractArray, weight::AbstractArray; stride = 1, padding = 0)
	check_image_batch(x, "conv2d")
	ndims(weight) == 4 || throw(ArgumentError(
		"conv2d: the filters must be an array (K_h, K_w, C_in, C_out), got $(size(weight))"))
	stride, padding = spatial_pair(stride), spatial_pair(padding)
	all(>=(1), stride) || throw(ArgumentError("conv2d: the stride must be at least 1, not $(stride)"))
	kernel_h, kernel_w, in_channels, out_channels = size(weight)
	height, width, channels, batch = size(x)
	channels == in_channels || throw(DimensionMismatch(
		"conv2d: the input has $(channels) channels, the filters expect $(in_channels)\n" *
		"  💡 The third dimension of the input is its channels, the third of the filters their input channels\n" *
		"  🔧 Check the layer that made x, or the filters' C_in"))
	out_h = output_size(height, kernel_h, stride[1], padding[1])
	out_w = output_size(width, kernel_w, stride[2], padding[2])
	(out_h >= 1 && out_w >= 1) || throw(DimensionMismatch(
		"conv2d: a $(kernel_h) × $(kernel_w) kernel does not fit in a $(height) × $(width) image padded by $(padding)"))
	# BEGIN SOLUTION
	padded = pad_spatial(x, padding)
	y = zeros(Float32, out_h, out_w, out_channels, batch)
	for b in 1:batch, o in 1:out_channels, j in 1:out_w, i in 1:out_h
		top, left = (i - 1) * stride[1], (j - 1) * stride[2]
		total = 0.0f0
		for c in 1:in_channels, q in 1:kernel_w, p in 1:kernel_h
			total += padded[top + p, left + q, c, b] * weight[p, q, c, o]
		end
		y[i, j, o, b] = total
	end
	return y
	# END SOLUTION
end

# %% [markdown]
#=
### The Walk Back Through a Convolution

Each output was a sum of input values times weights, so its gradient flows back to both: to each weight, the input
value it multiplied; to each input value, the weight that multiplied it, added up over every window that covered it.
The loops are the forward's, with the multiply-add turned around; the padding's gradient is cut away at the end. The
rule is given, and so are the methods that record a convolution of `Variable`s, as in Module 06.
=#

# %% export
"""
    rrule(::typeof(conv2d), x, weight; stride = 1, padding = 0)

The rule of `conv2d`: the convolution, and a pullback that gives the gradients with respect to the input and the
filters, accumulated over every window.
"""
function rrule(::typeof(conv2d), x, weight; stride = 1, padding = 0)
	y = conv2d(x, weight; stride, padding)
	function conv2d_pullback(Δ)
		s, p = spatial_pair(stride), spatial_pair(padding)
		kernel_h, kernel_w, in_channels, out_channels = size(weight)
		padded = pad_spatial(x, p)
		Δpadded = zeros(Float32, size(padded))
		Δweight = zeros(Float32, size(weight))
		out_h, out_w, _, batch = size(Δ)
		for b in 1:batch, o in 1:out_channels, j in 1:out_w, i in 1:out_h
			δ = Δ[i, j, o, b]
			top, left = (i - 1) * s[1], (j - 1) * s[2]
			for c in 1:in_channels, q in 1:kernel_w, r in 1:kernel_h
				Δweight[r, q, c, o] += padded[top + r, left + q, c, b] * δ
				Δpadded[top + r, left + q, c, b] += weight[r, q, c, o] * δ
			end
		end
		h, w = size(x, 1), size(x, 2)
		Δx = Δpadded[(p[1] + 1):(p[1] + h), (p[2] + 1):(p[2] + w), :, :]
		return Δx, Δweight
	end
	return y, conv2d_pullback
end

conv2d(x::Variable, weight::Variable; stride = 1, padding = 0) = record(conv2d, x, weight; stride, padding)
conv2d(x::Variable, weight::AbstractArray; stride = 1, padding = 0) = record(conv2d, x, weight; stride, padding)
conv2d(x::AbstractArray, weight::Variable; stride = 1, padding = 0) = record(conv2d, x, weight; stride, padding)

# %% [markdown]
#=
### 🧪 Unit Test: Output Sizes

**What we're testing**: the formula for the table's cases, and a kernel that does not fit
**Why it matters**: a wrong size breaks every layer after it
**Expected**: the table's sizes, and no output for a kernel larger than the padded input
=#

# %% test
using Random: Xoshiro, randperm

function test_unit_output_size()
	println("🧪 Unit Test: Output Sizes...")
	@assert output_size(32, 3, 1, 1) == 32 "Same padding keeps the size"
	@assert output_size(32, 3, 1, 0) == 30 "Without padding, smaller by the kernel less 1"
	@assert output_size(32, 3, 2, 0) == 15 && output_size(32, 3, 2, 1) == 16 "A stride of 2 about halves"
	@assert output_size(28, 5, 1, 0) == 24 && output_size(14, 3, 1, 1) == 14 "Other kernels and sizes"
	println("  ✓ The table's sizes")
	@assert output_size(4, 5, 2, 0) == 0 "A kernel of 5 does not fit in 4: no output (fld, not ÷)"
	println("  ✓ No output when the kernel does not fit")
	println("✅ Output sizes work correctly!")
end

test_unit_output_size()

# %% [markdown]
#=
### 🧪 Unit Test: Padding

**What we're testing**: a border of zeros, or of another value, along height and width only
**Why it matters**: padding decides whether a convolution keeps the image's size
**Expected**: the input in the middle, the value around it, the other dimensions untouched
=#

# %% test
function test_unit_pad_spatial()
	println("🧪 Unit Test: Padding...")
	x = reshape(Float32[1 2 3; 4 5 6; 7 8 9], 3, 3, 1, 1)
	@assert pad_spatial(x, (0, 0)) === x "No padding: the input itself, not a copy"
	padded = pad_spatial(x, 1)
	@assert size(padded) == (5, 5, 1, 1) && padded[2:4, 2:4, 1, 1] == x[:, :, 1, 1] "The image in the middle"
	@assert all(iszero, padded[[1, 5], :, 1, 1]) && all(iszero, padded[:, [1, 5], 1, 1]) "Zeros all around"
	println("  ✓ A border of zeros")
	@assert size(pad_spatial(ones(Float32, 4, 4, 3, 2), (2, 2))) == (8, 8, 3, 2) "Channels and batch unchanged"
	@assert size(pad_spatial(ones(Float32, 4, 6, 1, 1), (2, 1))) == (8, 8, 1, 1) "Each dimension its own padding"
	@assert pad_spatial(x, (1, 1), -Inf32)[1, 1, 1, 1] == -Inf32 "Another value"
	println("  ✓ Height and width only, by their own amounts, with any value")
	println("✅ Padding works correctly!")
end

test_unit_pad_spatial()

# %% [markdown]
#=
### 🧪 Unit Test: The Convolution

**What we're testing**: the windows computed by hand, one output channel for each filter, sizes with padding and
stride, and every value against the formula written another way, a sum over a slice of the padded input
**Why it matters**: this is the operation of computer vision
**Expected**: the values of 📐 and of the test, and errors for a wrong number of channels or dimensions
=#

# %% test
function test_unit_conv2d()
	println("🧪 Unit Test: The Convolution...")
	x = reshape(Float32[1 2 3; 4 5 6; 7 8 9], 3, 3, 1, 1)
	@assert conv2d(x, reshape(Float32[1 0; 0 1], 2, 2, 1, 1))[:, :, 1, 1] == Float32[6 8; 12 14] "The windows by hand"
	y = conv2d(x, cat(ones(Float32, 2, 2, 1, 1), fill(2.0f0, 2, 2, 1, 1); dims = 4))
	@assert y[:, :, 1, 1] == Float32[12 16; 24 28] && y[:, :, 2, 1] == 2 .* y[:, :, 1, 1] "One output channel per filter"
	foundations = reshape(Float32[1 2 3 4; 5 6 7 8; 9 0 1 2], 3, 4, 1, 1)
	@assert conv2d(foundations, reshape(Float32[1 0; 0 1], 2, 2, 1, 1))[:, :, 1, 1] == Float32[7 9 11; 5 7 9] "📐's example"
	println("  ✓ The windows by hand")
	rng = Xoshiro(1)
	@assert size(conv2d(randn(rng, Float32, 32, 32, 3, 2), randn(rng, Float32, 3, 3, 3, 16))) == (30, 30, 16, 2)
	@assert size(conv2d(randn(rng, Float32, 28, 28, 3, 1), randn(rng, Float32, 3, 3, 3, 8); padding = 1)) == (28, 28, 8, 1)
	@assert size(conv2d(randn(rng, Float32, 16, 16, 1, 1), randn(rng, Float32, 3, 3, 1, 4); stride = 2)) == (7, 7, 4, 1)
	println("  ✓ Sizes with padding and stride")
	x, w = randn(rng, Float32, 7, 6, 2, 2), randn(rng, Float32, 3, 3, 2, 3)
	y = conv2d(x, w; stride = 2, padding = 1)
	padded = zeros(Float32, 9, 8, 2, 2)
	padded[2:8, 2:7, :, :] .= x
	reference = [sum(padded[(2i - 1):(2i + 1), (2j - 1):(2j + 1), :, b] .* w[:, :, :, o]) for i in 1:4, j in 1:3, o in 1:3, b in 1:2]
	@assert size(y) == (4, 3, 3, 2) && isapprox(y, reference; rtol = 1.0f-5) "Every window of every filter and sample"
	println("  ✓ Padded, strided, rectangular, several channels: the formula")
	@assert try conv2d(randn(Float32, 5, 5, 3, 1), w); false catch error; error isa DimensionMismatch end
	@assert try conv2d(randn(Float32, 5, 5, 2), w); false catch error; error isa ArgumentError end
	println("  ✓ A wrong number of channels or dimensions refused")
	println("✅ The convolution works correctly!")
end

test_unit_conv2d()

# %% [markdown]
#=
### 🧪 Unit Test: The Convolution's Gradients

**What we're testing**: the rule's gradients with respect to the input and the filters, against finite differences,
with padding and a stride; and the same gradients through the engine of Module 06
**Why it matters**: the loops are written by you, the rule is given; a convolution whose forward pass and rule
disagree trains in the wrong direction
**Expected**: agreement within $10^{-2}$
=#

# %% test
"""The gradient of the number `f(x)` with respect to each element of `x`, by central differences of step `ε`."""
function numerical_gradient(f, x::AbstractArray; ε = 1.0f-2)
	g = zeros(Float32, size(x))
	for i in eachindex(x)
		up, down = copy(x), copy(x)
		up[i] += ε
		down[i] -= ε
		g[i] = (f(up) - f(down)) / (2ε)
	end
	return g
end

function test_unit_conv2d_backward()
	println("🧪 Unit Test: The Convolution's Gradients...")
	rng = Xoshiro(2)
	x, w = randn(rng, Float32, 5, 4, 2, 2), randn(rng, Float32, 3, 3, 2, 3)
	upstream = randn(rng, Float32, 3, 2, 3, 2)
	loss(x, w) = sum(upstream .* conv2d(x, w; stride = 2, padding = 1))
	y, pullback = rrule(conv2d, x, w; stride = 2, padding = 1)
	Δx, Δw = pullback(upstream)
	@assert size(y) == size(upstream) && size(Δx) == size(x) && size(Δw) == size(w) "Gradients of the inputs' sizes"
	@assert isapprox(Δx, numerical_gradient(v -> loss(v, w), x); rtol = 1.0f-2, atol = 1.0f-2) "The input's gradient"
	@assert isapprox(Δw, numerical_gradient(v -> loss(x, v), w); rtol = 1.0f-2, atol = 1.0f-2) "The filters' gradient"
	println("  ✓ The rule matches finite differences")
	_, (gx, gw) = value_and_gradient((x, w) -> sum_along(conv2d(x, w)), x, w)
	_, pullback = rrule(conv2d, x, w)
	@assert (gx, gw) == pullback(ones(Float32, 3, 2, 3, 2)) "Through Module 06's engine"
	println("  ✓ Recorded and walked back by the engine")
	println("✅ The convolution's gradients work correctly!")
end

test_unit_conv2d_backward()

# %% [markdown]
#=
### The Conv2d Layer

`Conv2d` is a layer as `Linear` is (Module 03): a description, whose filters and bias `setup` makes, and a forward
pass that calls `conv2d`, adds the bias to each filter's map and applies an activation.

#### Weight Initialisation: He for ReLU

Its filters are drawn as Kaiming He proposed for ReLU networks:
$$\sigma = \sqrt{\frac{2}{\text{fan}_{\text{in}}}}, \qquad \text{fan}_{\text{in}} = K_h \times K_w \times C_{\text{in}}$$

Each output sums $\text{fan}_{\text{in}}$ products, and ReLU zeroes about half of them; the 2 makes up for that
half, so that the scale of the values is kept from layer to layer. (`Linear` drew LeCun's, with 1 in place of 2;
Module 03 measured both.)
=#

# %% export
"""
    Conv2d(kernel, in => out, activation = identity; stride = 1, padding = 0, bias = true)

A convolutional layer: `activation(conv2d(x, W) .+ b)`, with `out` filters `W` of size `(kernel..., in, out)` and a
bias `b` for each, or none. `kernel`, `stride` and `padding` are integers or pairs `(height, width)`. Lux calls it
`Conv`.

```julia
layer = Conv2d((3, 3), 3 => 16, relu; padding = 1)
ps, st = setup(Xoshiro(1), layer)    # ps.weight, 3 × 3 × 3 × 16; ps.bias, 16
y, st = layer(x, ps, st)             # x of size (32, 32, 3, batch); y of size (32, 32, 16, batch)
```
"""
struct Conv2d{F} <: Layer
	kernel::NTuple{2, Int}
	in_channels::Int
	out_channels::Int
	activation::F
	stride::NTuple{2, Int}
	padding::NTuple{2, Int}
	use_bias::Bool
end

function Conv2d(kernel, mapping::Pair{<:Integer, <:Integer}, activation = identity;
		stride = 1, padding = 0, bias::Bool = true)
	kernel, stride, padding = spatial_pair(kernel), spatial_pair(stride), spatial_pair(padding)
	(all(>=(1), kernel) && all(>=(1), stride) && all(>=(0), padding)) || throw(ArgumentError(
		"Conv2d: the kernel and the stride must be at least 1 and the padding at least 0, " *
		"not $(kernel), $(stride) and $(padding)"))
	(first(mapping) >= 1 && last(mapping) >= 1) || throw(ArgumentError("Conv2d: at least one channel in and out"))
	return Conv2d(kernel, Int(first(mapping)), Int(last(mapping)), activation, stride, padding, bias)
end

function Base.show(io::IO, layer::Conv2d)
	print(io, "Conv2d(", layer.kernel, ", ", layer.in_channels, " => ", layer.out_channels)
	layer.activation === identity || print(io, ", ", nameof(layer.activation))
	options = String[]
	layer.stride == (1, 1) || push!(options, "stride = $(layer.stride)")
	layer.padding == (0, 0) || push!(options, "padding = $(layer.padding)")
	layer.use_bias || push!(options, "bias = false")
	isempty(options) || print(io, "; ", join(options, ", "))
	print(io, ")")
end

"""
    initial_parameters(rng, layer::Conv2d)

The filters of `layer`, of size `(K_h, K_w, C_in, C_out)`, drawn from a normal distribution of standard deviation
`sqrt(2 / (K_h * K_w * C_in))` (He's initialisation), and its bias, zeros, unless it has none.

TODO: Make the filters and the bias.

APPROACH:
1. `scale = sqrt(2.0f0 / (K_h * K_w * C_in))`
2. `weight = randn(rng, Float32, K_h, K_w, C_in, C_out) .* scale`
3. With a bias, return `(; weight, bias = zeros(Float32, C_out))`; without, `(; weight)`

EXAMPLE:
```julia
julia> ps = initial_parameters(Xoshiro(1), Conv2d((3, 3), 3 => 16));
julia> size(ps.weight), size(ps.bias)
((3, 3, 3, 16), (16,))
```
"""
function initial_parameters(rng::AbstractRNG, layer::Conv2d)
	# BEGIN SOLUTION
	kernel_h, kernel_w = layer.kernel
	scale = sqrt(2.0f0 / (kernel_h * kernel_w * layer.in_channels))
	weight = randn(rng, Float32, kernel_h, kernel_w, layer.in_channels, layer.out_channels) .* scale
	layer.use_bias || return (; weight)
	return (; weight, bias = zeros(Float32, layer.out_channels))
	# END SOLUTION
end

"""
    parameter_count(layer::Conv2d)

The number of parameters of `layer`: `K_h × K_w × C_in × C_out` weights, and `C_out` biases if it has a bias.

TODO: Count them from the layer's sizes, without making them.
"""
function parameter_count(layer::Conv2d)
	# BEGIN SOLUTION
	weights = prod(layer.kernel) * layer.in_channels * layer.out_channels
	return weights + (layer.use_bias ? layer.out_channels : 0)
	# END SOLUTION
end

"""
    (layer::Conv2d)(x, ps, st)

The forward pass: `activation(conv2d(x, W) .+ b)`, and the state, unchanged.

TODO: Convolve, add the bias, apply the activation.

APPROACH:
1. `y = conv2d(x, ps.weight; layer.stride, layer.padding)`
2. With a bias, `y = add(y, reshape_to(ps.bias, 1, 1, :))`: shaped `(1, 1, C_out)`, broadcasting adds each filter's
   bias to its whole map, at every position of every sample
3. Return `layer.activation(y), st`

HINT: `add` and `reshape_to`, not `.+` and `reshape`: Module 06 recorded those, so the bias gets its gradient.
"""
function (layer::Conv2d)(x, ps, st)
	check_image_batch(x, string(layer))
	size(x, 3) == layer.in_channels || throw(DimensionMismatch(
		"$(layer) expects $(layer.in_channels) channels, got $(size(x, 3))\n" *
		"  ❌ Input of size $(size(x))\n" *
		"  💡 Images are (height, width, channels, batch): the channels are the third dimension\n" *
		"  🔧 Check the layer before, or the in => out of this one"))
	# BEGIN SOLUTION
	y = conv2d(x, ps.weight; layer.stride, layer.padding)
	if layer.use_bias
		y = add(y, reshape_to(ps.bias, 1, 1, :))
	end
	return layer.activation(y), st
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: The Conv2d Layer

**What we're testing**: the parameters' sizes and scale, their count with and without a bias, the forward pass
against `conv2d`, the bias and the activation, and the bias's gradient
**Why it matters**: the layer is what a network is built of
**Expected**: 73,856 parameters for 64 to 128 channels of $3 \times 3$; the bias's gradient, for the sum of the
outputs, the number of positions times the batch
=#

# %% test
function test_unit_conv2d_layer()
	println("🧪 Unit Test: The Conv2d Layer...")
	layer = Conv2d((3, 3), 3 => 16, relu; padding = 1)
	ps, st = setup(Xoshiro(3), layer)
	@assert size(ps.weight) == (3, 3, 3, 16) && ps.bias == zeros(Float32, 16) "Filters, and a bias of zeros"
	large = Conv2d(3, 64 => 128)
	weights = first(setup(Xoshiro(4), large)).weight
	@assert isapprox(sqrt(sum(abs2, weights) / length(weights)), sqrt(2 / 576); rtol = 0.02) "He's scale"
	@assert parameter_count(large) == 73_856 == sum(length, parameter_arrays(first(setup(Xoshiro(4), large)))) "Counted"
	no_bias = Conv2d(5, 3 => 16; bias = false)
	@assert keys(first(setup(Xoshiro(5), no_bias))) == (:weight,) && parameter_count(no_bias) == 1_200 "Without a bias"
	println("  ✓ Parameters: sizes, scale and count")
	ps = (weight = ps.weight, bias = randn(Xoshiro(6), Float32, 16))
	x = randn(Xoshiro(7), Float32, 8, 8, 3, 2)
	y, state = layer(x, ps, st)
	expected = map(v -> max(v, 0.0f0), conv2d(x, ps.weight; padding = 1) .+ reshape(ps.bias, 1, 1, :))
	@assert size(y) == (8, 8, 16, 2) && y ≈ expected && state === st "relu(conv2d(x, W) .+ b)"
	println("  ✓ The forward pass")
	linear = Conv2d((3, 3), 3 => 16; padding = 1)
	_, (grads,) = value_and_gradient(p -> sum_along(first(linear(x, p, st))), ps)
	@assert grads.bias == fill(Float32(8 * 8 * 2), 16) && size(grads.weight) == (3, 3, 3, 16) "∂ sum / ∂ b = H·W·N"
	println("  ✓ Gradients reach the filters and the bias")
	@assert try layer(randn(Float32, 8, 8, 4, 1), ps, st); false catch error; error isa DimensionMismatch end
	println("  ✓ The wrong number of channels refused")
	println("✅ The Conv2d layer works correctly!")
end

test_unit_conv2d_layer()

# %% [markdown]
#=
## 🏗️ Pooling: Smaller Grids

Pooling summarises each window of a feature map in one value, channel by channel: the grid shrinks, the channels
stay, and nothing is learned.

$$\mathbf{X} = \begin{bmatrix} 1 & 3 & 2 & 8 \\ 5 & 6 & 7 & 4 \\ 2 & 9 & 1 & 7 \\ 0 & 1 & 3 & 6 \end{bmatrix} \quad\longrightarrow\quad \mathbf{Y}_{\max} = \begin{bmatrix} 6 & 8 \\ 9 & 7 \end{bmatrix}, \qquad \mathbf{Y}_{\text{avg}} = \begin{bmatrix} 3.75 & 5.25 \\ 3.00 & 4.25 \end{bmatrix}$$

| | Before | After $2 \times 2$ pooling, stride 2 | |
|:---|:---|:---|:---|
| **Grid** | $224 \times 224$, 50,176 positions | $112 \times 112$, 12,544 | 4 times fewer |
| **Values of 64 channels** | 12.85 MB | 3.21 MB | 9.64 MB less to keep for the walk back |
| **The next layer's work** | | | 4 times less |

| Advantage | Why | What it costs |
|:---|:---|:---|
| **Tolerance to shifts** | the window's maximum stays when it moves inside the window | where exactly a feature was |
| **Less work** | a quarter of the positions for the next layer | something smaller than the window may vanish |
| **No parameters** | nothing to learn, nothing for the optimiser | the walk back needs each window's winner |

### Store or Recompute: Max Pooling's Hidden Choice

Max pooling has no parameters, but its walk back needs one fact for each output: which position of the window won.
PyTorch stores it in the forward pass, an index of 8 bytes beside each output of 4, and its backward pass is then one
scatter. This module's rule stores nothing: it scans each window again to find the winner. The gradients are the
same; PyTorch holds three times the output to save a pass over the input, this module spends the pass to hold
nothing more. It is the trade of every value a backward pass needs: keep it, or compute it again (textbook,
7.4.3.2).

`maxpool2d` pads with $-\infty$, which never wins, and refuses a padding larger than half the window, for which a
window could hold nothing but padding: PyTorch refuses it too. `avgpool2d` pads with zeros, and divides by the whole
window, padding included, as PyTorch does by default.
=#

# %% export
"""The output height and width of a pooling of `x`; throws for a window that does not fit."""
function pooled_size(name, x, window, stride, padding)
	(all(>=(1), window) && all(>=(1), stride) && all(>=(0), padding)) || throw(ArgumentError(
		"$(name): the window and the stride must be at least 1 and the padding at least 0, " *
		"not $(window), $(stride) and $(padding)"))
	out_h = output_size(size(x, 1), window[1], stride[1], padding[1])
	out_w = output_size(size(x, 2), window[2], stride[2], padding[2])
	(out_h >= 1 && out_w >= 1) || throw(DimensionMismatch(
		"$(name): a $(window[1]) × $(window[2]) window does not fit in a $(size(x, 1)) × $(size(x, 2)) image " *
		"padded by $(padding)"))
	return out_h, out_w
end

"""
    maxpool2d(x, window; stride = window, padding = 0)

The largest value of each window of each channel of a batch of images `x`, `(H, W, C, N)`: an array
`(H_out, W_out, C, N)`. `window`, `stride` and `padding` are integers or pairs; the padding, of `-Inf`, is at most
half the window. By default the windows do not overlap.

TODO: Pad with `-Inf32` and take the maximum of each window.

APPROACH:
1. `padded = pad_spatial(x, padding, -Inf32)`
2. `y = zeros(Float32, out_h, out_w, channels, batch)`
3. For each sample, channel, column and row, the window starts at `top = (i - 1) * stride[1]`,
   `left = (j - 1) * stride[2]`
4. Start from `largest = -Inf32`, take `max` with each `padded[top + p, left + q, c, b]`; store it

EXAMPLE:
```julia
julia> x = reshape(Float32[1 2 3 4; 5 6 7 8; 9 10 11 12; 13 14 15 16], 4, 4, 1, 1);
julia> maxpool2d(x, 2)[:, :, 1, 1]
2×2 Matrix{Float32}:
  6.0   8.0
 14.0  16.0
```
"""
function maxpool2d(x::AbstractArray, window; stride = window, padding = 0)
	check_image_batch(x, "maxpool2d")
	window, stride, padding = spatial_pair(window), spatial_pair(stride), spatial_pair(padding)
	all(padding .<= window .÷ 2) || throw(ArgumentError(
		"maxpool2d: the padding, $(padding), must be at most half the window, $(window)\n" *
		"  💡 A window of padding alone would hold nothing but -Inf"))
	out_h, out_w = pooled_size("maxpool2d", x, window, stride, padding)
	channels, batch = size(x, 3), size(x, 4)
	# BEGIN SOLUTION
	padded = pad_spatial(x, padding, -Inf32)
	y = zeros(Float32, out_h, out_w, channels, batch)
	for b in 1:batch, c in 1:channels, j in 1:out_w, i in 1:out_h
		top, left = (i - 1) * stride[1], (j - 1) * stride[2]
		largest = -Inf32
		for q in 1:window[2], p in 1:window[1]
			largest = max(largest, padded[top + p, left + q, c, b])
		end
		y[i, j, c, b] = largest
	end
	return y
	# END SOLUTION
end

"""
    rrule(::typeof(maxpool2d), x, window; stride = window, padding = 0)

The rule of `maxpool2d`: each output's gradient goes to the input value that won its window, found again by scanning
the window, the first of equal values; nothing for the window.
"""
function rrule(::typeof(maxpool2d), x, window; stride = window, padding = 0)
	y = maxpool2d(x, window; stride, padding)
	function maxpool2d_pullback(Δ)
		w, s, p = spatial_pair(window), spatial_pair(stride), spatial_pair(padding)
		height, width = size(x, 1), size(x, 2)
		Δx = zeros(Float32, size(x))
		out_h, out_w, channels, batch = size(Δ)
		for b in 1:batch, c in 1:channels, j in 1:out_w, i in 1:out_h
			top, left = (i - 1) * s[1] - p[1], (j - 1) * s[2] - p[2]   # in the input's own indices
			best, best_row, best_column = -Inf32, 0, 0
			for q in 1:w[2], r in 1:w[1]
				row, column = top + r, left + q
				(1 <= row <= height && 1 <= column <= width) || continue   # the padding never wins
				if best_row == 0 || x[row, column, c, b] > best
					best, best_row, best_column = x[row, column, c, b], row, column
				end
			end
			Δx[best_row, best_column, c, b] += Δ[i, j, c, b]
		end
		return Δx, nothing
	end
	return y, maxpool2d_pullback
end

maxpool2d(x::Variable, window; stride = window, padding = 0) = record(maxpool2d, x, window; stride, padding)

"""
    avgpool2d(x, window; stride = window, padding = 0)

The mean of each window of each channel of a batch of images `x`, `(H, W, C, N)`: an array `(H_out, W_out, C, N)`.
The padding is of zeros, and counts in the mean: each window's sum is divided by the window's whole area.

TODO: Pad with zeros and average each window.

APPROACH:
1. `padded = pad_spatial(x, padding)` and `area = window[1] * window[2]`
2. As `maxpool2d`, but add up the window's values, then divide by `area`

EXAMPLE:
```julia
julia> x = reshape(Float32[1 2 3 4; 5 6 7 8; 9 10 11 12; 13 14 15 16], 4, 4, 1, 1);
julia> avgpool2d(x, 2)[:, :, 1, 1]
2×2 Matrix{Float32}:
  3.5   5.5
 11.5  13.5
```
"""
function avgpool2d(x::AbstractArray, window; stride = window, padding = 0)
	check_image_batch(x, "avgpool2d")
	window, stride, padding = spatial_pair(window), spatial_pair(stride), spatial_pair(padding)
	out_h, out_w = pooled_size("avgpool2d", x, window, stride, padding)
	channels, batch = size(x, 3), size(x, 4)
	# BEGIN SOLUTION
	padded = pad_spatial(x, padding)
	area = window[1] * window[2]
	y = zeros(Float32, out_h, out_w, channels, batch)
	for b in 1:batch, c in 1:channels, j in 1:out_w, i in 1:out_h
		top, left = (i - 1) * stride[1], (j - 1) * stride[2]
		total = 0.0f0
		for q in 1:window[2], p in 1:window[1]
			total += padded[top + p, left + q, c, b]
		end
		y[i, j, c, b] = total / area
	end
	return y
	# END SOLUTION
end

"""
    rrule(::typeof(avgpool2d), x, window; stride = window, padding = 0)

The rule of `avgpool2d`: each output's gradient shared equally among the positions of its window, added up where
windows overlap; nothing for the window.
"""
function rrule(::typeof(avgpool2d), x, window; stride = window, padding = 0)
	y = avgpool2d(x, window; stride, padding)
	function avgpool2d_pullback(Δ)
		w, s, p = spatial_pair(window), spatial_pair(stride), spatial_pair(padding)
		height, width = size(x, 1), size(x, 2)
		out_h, out_w, channels, batch = size(Δ)
		Δpadded = zeros(Float32, height + 2p[1], width + 2p[2], channels, batch)
		area = w[1] * w[2]
		for b in 1:batch, c in 1:channels, j in 1:out_w, i in 1:out_h
			top, left = (i - 1) * s[1], (j - 1) * s[2]
			share = Δ[i, j, c, b] / area
			for q in 1:w[2], r in 1:w[1]
				Δpadded[top + r, left + q, c, b] += share
			end
		end
		return Δpadded[(p[1] + 1):(p[1] + height), (p[2] + 1):(p[2] + width), :, :], nothing
	end
	return y, avgpool2d_pullback
end

avgpool2d(x::Variable, window; stride = window, padding = 0) = record(avgpool2d, x, window; stride, padding)

"""
    MaxPool2d(window; stride = window, padding = 0)

A max-pooling layer: `maxpool2d` with its window, stride and padding. Lux calls it `MaxPool`.
"""
struct MaxPool2d <: Layer
	window::NTuple{2, Int}
	stride::NTuple{2, Int}
	padding::NTuple{2, Int}
	function MaxPool2d(window, stride, padding)
		window, stride, padding = spatial_pair(window), spatial_pair(stride), spatial_pair(padding)
		all(padding .<= window .÷ 2) || throw(ArgumentError(
			"MaxPool2d: the padding, $(padding), must be at most half the window, $(window)"))
		return new(window, stride, padding)
	end
end

MaxPool2d(window; stride = window, padding = 0) = MaxPool2d(window, stride, padding)

"""
    AvgPool2d(window; stride = window, padding = 0)

An average-pooling layer: `avgpool2d` with its window, stride and padding. Lux calls it `MeanPool`.
"""
struct AvgPool2d <: Layer
	window::NTuple{2, Int}
	stride::NTuple{2, Int}
	padding::NTuple{2, Int}
	AvgPool2d(window, stride, padding) = new(spatial_pair(window), spatial_pair(stride), spatial_pair(padding))
end

AvgPool2d(window; stride = window, padding = 0) = AvgPool2d(window, stride, padding)

(pool::MaxPool2d)(x, ps, st) = (maxpool2d(x, pool.window; pool.stride, pool.padding), st)
(pool::AvgPool2d)(x, ps, st) = (avgpool2d(x, pool.window; pool.stride, pool.padding), st)

for Pool in (:MaxPool2d, :AvgPool2d)
	@eval function Base.show(io::IO, pool::$Pool)
		print(io, $(string(Pool)), "(", pool.window)
		options = String[]
		pool.stride == pool.window || push!(options, "stride = $(pool.stride)")
		pool.padding == (0, 0) || push!(options, "padding = $(pool.padding)")
		isempty(options) || print(io, "; ", join(options, ", "))
		print(io, ")")
	end
end

# %% [markdown]
#=
### 🧪 Unit Test: Max Pooling

**What we're testing**: the windows' maxima, sizes with overlapping windows, padding that never wins, the layer
**Why it matters**: max pooling keeps the strongest response of each window
**Expected**: the values by hand; a padding of more than half the window refused
=#

# %% test
function test_unit_maxpool2d()
	println("🧪 Unit Test: Max Pooling...")
	x = reshape(Float32[1 2 3 4; 5 6 7 8; 9 10 11 12; 13 14 15 16], 4, 4, 1, 1)
	@assert maxpool2d(x, 2)[:, :, 1, 1] == Float32[6 8; 14 16] "The maxima by hand"
	@assert maxpool2d(reshape(Float32[-5 -1; -3 -2], 2, 2, 1, 1), 2)[1] == -1 "Negative values"
	foundations = reshape(Float32[1 3 2 4; 5 6 7 8; 2 9 1 3; 0 1 9 3], 4, 4, 1, 1)
	@assert maxpool2d(foundations, 2)[:, :, 1, 1] == Float32[6 8; 9 9] "📐's example"
	println("  ✓ The maxima by hand")
	rng = Xoshiro(8)
	@assert size(maxpool2d(randn(rng, Float32, 8, 8, 3, 2), 2)) == (4, 4, 3, 2) "Halved"
	@assert size(maxpool2d(randn(rng, Float32, 16, 8, 1, 1), (2, 2))) == (8, 4, 1, 1) "Not square"
	@assert size(maxpool2d(randn(rng, Float32, 5, 5, 1, 1), 3; stride = 1)) == (3, 3, 1, 1) "Overlapping windows"
	@assert all(==(-2.0f0), maxpool2d(fill(-2.0f0, 4, 4, 1, 1), 3; stride = 1, padding = 1)) "The padding never wins"
	@assert try MaxPool2d(2; padding = 2); false catch error; error isa ArgumentError end
	println("  ✓ Sizes, overlap and padding")
	pool = MaxPool2d(2)
	ps, st = setup(Xoshiro(9), pool)
	@assert ps == NamedTuple() && parameter_count(pool) == 0 && first(pool(x, ps, st)) == maxpool2d(x, 2) "The layer"
	println("  ✓ The layer, without parameters")
	println("✅ Max pooling works correctly!")
end

test_unit_maxpool2d()

# %% [markdown]
#=
### 🧪 Unit Test: Average Pooling

**What we're testing**: the windows' means, never above the maxima, and a padding that counts in the mean
**Why it matters**: average pooling smooths, and over a whole map it is global average pooling
**Expected**: the values by hand
=#

# %% test
function test_unit_avgpool2d()
	println("🧪 Unit Test: Average Pooling...")
	x = reshape(Float32[1 2 3 4; 5 6 7 8; 9 10 11 12; 13 14 15 16], 4, 4, 1, 1)
	@assert avgpool2d(x, 2)[:, :, 1, 1] == Float32[3.5 5.5; 11.5 13.5] "The means by hand"
	foundations = reshape(Float32[1 3 2 4; 5 6 7 8; 2 9 1 3; 0 1 9 3], 4, 4, 1, 1)
	@assert avgpool2d(foundations, 2)[:, :, 1, 1] == Float32[3.75 5.25; 3.0 4.0] "📐's example"
	random = randn(Xoshiro(10), Float32, 6, 6, 2, 2)
	@assert all(avgpool2d(random, 3; stride = 1) .<= maxpool2d(random, 3; stride = 1)) "Never above the maximum"
	println("  ✓ The means by hand")
	@assert avgpool2d(ones(Float32, 2, 2, 1, 1), 2; padding = 1)[:, :, 1, 1] == fill(0.25f0, 2, 2) "Padding counts"
	@assert size(avgpool2d(randn(Float32, 16, 16, 16, 2), 2)) == (8, 8, 16, 2) "Halved"
	@assert vec(avgpool2d(x, 4)) == [8.5f0] "Over the whole map: its mean"
	pool = AvgPool2d(2)
	@assert first(pool(x, NamedTuple(), NamedTuple())) == avgpool2d(x, 2) && parameter_count(pool) == 0 "The layer"
	println("  ✓ Padding, a whole map, and the layer")
	println("✅ Average pooling works correctly!")
end

test_unit_avgpool2d()

# %% [markdown]
#=
### 🧪 Unit Test: Pooling's Gradients

**What we're testing**: max pooling's gradient goes to the winners only, added where overlapping windows share one;
average pooling's is shared; both against finite differences, with padding and overlap
**Why it matters**: the rules are given, but only your forward loops decide what they should equal
**Expected**: the gradients by hand, and agreement within $10^{-2}$
=#

# %% test
function test_unit_pooling_backward()
	println("🧪 Unit Test: Pooling's Gradients...")
	x = reshape(Float32[1 2 3 4; 5 6 7 8; 9 10 11 12; 13 14 15 16], 4, 4, 1, 1)
	_, pullback = rrule(maxpool2d, x, 2)
	Δx, Δwindow = pullback(reshape(Float32[1 2; 3 4], 2, 2, 1, 1))
	@assert Δx[:, :, 1, 1] == Float32[0 0 0 0; 0 1 0 2; 0 0 0 0; 0 3 0 4] && Δwindow === nothing "To each winner"
	peak = reshape(Float32[0 0 0; 0 9 0; 0 0 0], 3, 3, 1, 1)
	_, pullback = rrule(maxpool2d, peak, 2; stride = 1)
	@assert first(pullback(ones(Float32, 2, 2, 1, 1)))[:, :, 1, 1] == Float32[0 0 0; 0 4 0; 0 0 0] "Four windows, one winner"
	println("  ✓ Max pooling: to the winners, added where shared")
	_, pullback = rrule(avgpool2d, x, 2)
	@assert first(pullback(ones(Float32, 2, 2, 1, 1))) == fill(0.25f0, 4, 4, 1, 1) "A quarter to each"
	println("  ✓ Average pooling: shared equally")
	rng = Xoshiro(11)
	x = reshape(Float32.(randperm(rng, 100)) ./ 10, 5, 5, 2, 2)   # values 0.1 apart: no ties within ε
	for f in (maxpool2d, avgpool2d)
		y, pullback = rrule(f, x, 3; stride = 2, padding = 1)
		upstream = randn(rng, Float32, size(y))
		numeric = numerical_gradient(v -> sum(upstream .* f(v, 3; stride = 2, padding = 1)), x)
		@assert isapprox(first(pullback(upstream)), numeric; rtol = 1.0f-2, atol = 1.0f-2) "$(f): finite differences"
	end
	println("  ✓ Both against finite differences, with padding and overlap")
	println("✅ Pooling's gradients work correctly!")
end

test_unit_pooling_backward()

# %% [markdown]
#=
## 🏗️ Batch Normalisation: Values Kept in Range

Through many layers, small changes to the first weights compound, and the values of later layers drift, grow, or
shrink, until a learning rate that suits one layer upsets another. Batch normalisation (Ioffe and Szegedy) resets the
values of each channel to mean 0 and variance 1 after each convolution, then lets the network choose their scale and
shift. It allows much larger learning rates. Its paper explained the gain by a reduced "internal covariate shift";
Santurkar and colleagues later showed that this reduction does not account for it, so read the phrase as the history
of the idea rather than its mechanism.

### The Formula

For each channel $c$, over all $N = H \cdot W \cdot B$ of its values in the batch, at every position of every image:

1. **The batch's statistics**, in training:
   $$\mu_c = \frac{1}{N} \sum x, \qquad \sigma_c^2 = \frac{1}{N} \sum (x - \mu_c)^2$$
2. **Normalised**: $\hat{x} = (x - \mu_c) / \sqrt{\sigma_c^2 + \epsilon}$
3. **Scaled and shifted**, by the parameters $\gamma_c$ and $\beta_c$, which Lux calls `scale` and `bias`:
   $y = \gamma_c \hat{x} + \beta_c$
4. **Running statistics**, an exponential average kept in the state, for inference:
   $$\mu_{\text{run}} \leftarrow (1 - m)\, \mu_{\text{run}} + m\, \mu_c, \qquad \sigma^2_{\text{run}} \leftarrow (1 - m)\, \sigma^2_{\text{run}} + m\, \frac{N}{N - 1}\, \sigma_c^2$$

The running variance takes the unbiased estimate, with $N - 1$, as Lux and PyTorch do; TinyTorch keeps the biased
one. At the thousands of values of a real feature map the two differ by a fraction of a percent; at toy sizes, by a
few percent.

### Training and Inference Are Two Functions

| | Training (`trainmode`) | Inference (`testmode`) |
|:---|:---|:---|
| **Statistics** | the batch's own | the running ones |
| **Running statistics** | updated, in the new state | read only |
| **Samples** | each depends on the others of its batch | each normalised alone |
| **The walk back** | three routes, through $\mu$ and $\sigma^2$ too | one: $\partial \mathcal{L} / \partial x = \gamma / \sqrt{\sigma^2_{\text{run}} + \epsilon} \cdot \partial \mathcal{L} / \partial y$ |

One image is not a problem of zero variance here: a channel of an $8 \times 8$ map still has 64 values. The problem
is that its statistics describe that image, not the data: a dark image and a bright one are divided by different
numbers. Inference uses the running statistics, the same for every image. Training refuses a channel with a single
value, whose variance would be 0 and its $N - 1$ zero.

### The Walk Back: Three Routes

In training, $\mu_c$ and $\sigma_c^2$ are computed from every $x$ of the channel, so moving one $x$ changes the
output through $\hat{x}$ itself, through the mean, and through the variance. Their sum, with
$g = \gamma\, \partial \mathcal{L} / \partial y$:
$$\frac{\partial \mathcal{L}}{\partial x_i} = \frac{1}{N \sqrt{\sigma_c^2 + \epsilon}} \left[ N g_i - \sum_{j} g_j - \hat{x}_i \sum_{j} g_j \hat{x}_j \right]$$

The function `batchnorm` and its rule are given: `training = true` says that the statistics passed are the batch's
own, so that the rule takes all three routes. You write the statistics and the layer.
=#

# %% export
"""
    channel_statistics(x)

The mean and the variance of each channel of a batch of images `x`, `(H, W, C, N)`, over its every position in every
image: two vectors of length `C`. The variance divides by the number of values, not one less.

TODO: Average over the dimensions 1, 2 and 4, all but the channels.

APPROACH:
1. `n = size(x, 1) * size(x, 2) * size(x, 4)`
2. `mean = vec(sum(x; dims = (1, 2, 4))) ./ n`
3. `variance`: the same of `abs2.(x .- reshape(mean, 1, 1, :))`
4. Return `mean, variance`

EXAMPLE:
```julia
julia> channel_statistics(reshape(Float32[1, 3, 10, 30], 1, 2, 2, 1))
(Float32[2.0, 20.0], Float32[1.0, 100.0])
```
"""
function channel_statistics(x::AbstractArray)
	check_image_batch(x, "channel_statistics")
	# BEGIN SOLUTION
	n = size(x, 1) * size(x, 2) * size(x, 4)
	mean = vec(sum(x; dims = (1, 2, 4))) ./ n
	variance = vec(sum(abs2.(x .- reshape(mean, 1, 1, :)); dims = (1, 2, 4))) ./ n
	return mean, variance
	# END SOLUTION
end

"""A vector of one value for each channel, shaped `(1, 1, C)` to broadcast over a batch of images."""
as_channels(v) = reshape(v, 1, 1, :)

"""
    batchnorm(x, scale, bias, mean, variance; epsilon = 1f-5, training = false)

Each channel `c` of a batch of images `x` normalised by `mean[c]` and `variance[c]`, then scaled by `scale[c]` and
shifted by `bias[c]`. `training = true` says that `mean` and `variance` are this batch's own, `channel_statistics(x)`:
its rule then passes the gradient through them too.
"""
function batchnorm(x::AbstractArray, scale::AbstractVector, bias::AbstractVector, mean::AbstractVector,
		variance::AbstractVector; epsilon = 1.0f-5, training::Bool = false)
	inverse_std = 1 ./ sqrt.(variance .+ epsilon)
	return as_channels(scale) .* (x .- as_channels(mean)) .* as_channels(inverse_std) .+ as_channels(bias)
end

function batchnorm(x, scale, bias, mean, variance; epsilon = 1.0f-5, training::Bool = false)
	any(argument -> argument isa Variable, (x, scale, bias)) || throw(ArgumentError(
		"batchnorm takes a batch of images, a scale and a bias, a vector each, and the statistics, vectors too"))
	return record(batchnorm, x, scale, bias, mean, variance; epsilon, training)
end

"""
    rrule(::typeof(batchnorm), x, scale, bias, mean, variance; epsilon = 1f-5, training = false)

The rule of `batchnorm`: gradients for `x`, `scale` and `bias`, none for the statistics, which are either the
batch's own (`training`), whose routes the gradient of `x` then includes, or fixed.
"""
function rrule(::typeof(batchnorm), x, scale, bias, mean, variance; epsilon = 1.0f-5, training::Bool = false)
	inverse_std = 1 ./ sqrt.(variance .+ epsilon)
	normalised = (x .- as_channels(mean)) .* as_channels(inverse_std)
	y = as_channels(scale) .* normalised .+ as_channels(bias)
	function batchnorm_pullback(Δ)
		dims = (1, 2, 4)
		Δbias = vec(sum(Δ; dims))
		Δscale = vec(sum(Δ .* normalised; dims))
		g = Δ .* as_channels(scale)
		Δx = if training
			n = size(x, 1) * size(x, 2) * size(x, 4)
			as_channels(inverse_std) ./ n .* (n .* g .- sum(g; dims) .- normalised .* sum(g .* normalised; dims))
		else
			g .* as_channels(inverse_std)
		end
		return Δx, Δscale, Δbias, nothing, nothing
	end
	return y, batchnorm_pullback
end

# %% [markdown]
#=
### The BatchNorm2d Layer

Its parameters are `scale`, ones, and `bias`, zeros, so that at first it only normalises. Its state holds the running
statistics, a mean of zeros and a variance of ones, and `training`, which Module 03's `trainmode` and `testmode`
set. As Dropout's generator, the running statistics are never changed in place: the forward pass returns a new state
with them, which Module 08's trainer keeps.
=#

# %% export
"""
    BatchNorm2d(channels; epsilon = 1f-5, momentum = 0.1f0)

Batch normalisation of the `channels` channels of a batch of images: while training, by the batch's statistics,
whose running averages go into the state; at inference, by those running averages. Lux calls it `BatchNorm`.

```julia
bn = BatchNorm2d(16)
ps, st = setup(Xoshiro(1), bn)        # ps.scale, ps.bias; st.running_mean, st.running_var, st.training
y, st = bn(x, ps, st)                 # training: normalised by the batch, st's running statistics updated
y, _ = bn(x, ps, testmode(st))        # inference: normalised by the running statistics
```
"""
struct BatchNorm2d <: Layer
	channels::Int
	epsilon::Float32
	momentum::Float32
	function BatchNorm2d(channels::Integer; epsilon::Real = 1.0f-5, momentum::Real = 0.1f0)
		channels >= 1 || throw(ArgumentError("BatchNorm2d: at least one channel, not $(channels)"))
		(epsilon > 0 && 0 <= momentum <= 1) || throw(ArgumentError(
			"BatchNorm2d: epsilon must be positive and momentum between 0 and 1, not $(epsilon) and $(momentum)"))
		return new(channels, epsilon, momentum)
	end
end

Base.show(io::IO, bn::BatchNorm2d) = print(io, "BatchNorm2d(", bn.channels, ")")

initial_parameters(::AbstractRNG, bn::BatchNorm2d) = (scale = ones(Float32, bn.channels), bias = zeros(Float32, bn.channels))

parameter_count(bn::BatchNorm2d) = 2bn.channels

"""
    initial_states(rng, bn::BatchNorm2d)

The state of a batch normalisation: `running_mean`, zeros, `running_var`, ones, a value for each channel, and
`training = true`.

TODO: Return the three in a named tuple.
"""
function initial_states(::AbstractRNG, bn::BatchNorm2d)
	# BEGIN SOLUTION
	return (running_mean = zeros(Float32, bn.channels), running_var = ones(Float32, bn.channels), training = true)
	# END SOLUTION
end

"""
    (bn::BatchNorm2d)(x, ps, st)

The forward pass: in training, normalised by the batch's statistics, with a new state whose running statistics have
moved towards them; in test mode, normalised by the running statistics, the state unchanged.

TODO: Write both modes.

APPROACH:
1. In test mode (`!st.training`), return `batchnorm(x, ps.scale, ps.bias, st.running_mean, st.running_var;
   bn.epsilon)` and `st`
2. In training, `mean, variance = channel_statistics(value(x))`: `value` unwraps a `Variable`, as the statistics'
   gradient is the rule's business
3. `running_mean = (1 - m) .* st.running_mean .+ m .* mean`, with `m = bn.momentum`
4. `running_var` likewise, of `variance .* (n / (n - 1))`, `n` the values of each channel, `H · W · N`
5. Return `batchnorm(x, ps.scale, ps.bias, mean, variance; bn.epsilon, training = true)` and
   `merge(st, (; running_mean, running_var))`

HINT: Keep the running statistics `Float32`: `Float32(n / (n - 1))`.
"""
function (bn::BatchNorm2d)(x, ps, st)
	check_image_batch(x, string(bn))
	size(x, 3) == bn.channels || throw(DimensionMismatch(
		"$(bn) expects $(bn.channels) channels, got $(size(x, 3))\n" *
		"  🔧 BatchNorm2d(channels) must match the channels of the layer before it"))
	n = size(x, 1) * size(x, 2) * size(x, 4)
	(st.training && n == 1) && throw(ArgumentError(
		"$(bn) cannot train on one value per channel, a 1 × 1 map of one image\n" *
		"  💡 Its variance is 0, and the running variance's N - 1 too\n" *
		"  🔧 Train on a batch of more than one image, or use testmode(st) for inference"))
	# BEGIN SOLUTION
	st.training || return batchnorm(x, ps.scale, ps.bias, st.running_mean, st.running_var; bn.epsilon), st
	mean, variance = channel_statistics(value(x))
	m = bn.momentum
	running_mean = (1 - m) .* st.running_mean .+ m .* mean
	running_var = (1 - m) .* st.running_var .+ m .* variance .* Float32(n / (n - 1))
	y = batchnorm(x, ps.scale, ps.bias, mean, variance; bn.epsilon, training = true)
	return y, merge(st, (; running_mean, running_var))
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Channel Statistics

**What we're testing**: the mean and the variance of each channel, over positions and images
**Why it matters**: wrong statistics normalise wrongly, and nothing fails
**Expected**: a channel of 2s has mean 2 and variance 0; a channel of ±1 has mean 0 and variance 1
=#

# %% test
function test_unit_channel_statistics()
	println("🧪 Unit Test: Channel Statistics...")
	x = zeros(Float32, 2, 2, 2, 3)
	x[:, :, 1, :] .= 2
	x[:, :, 2, :] .= reshape(Float32[1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1], 2, 2, 3)
	mean, variance = channel_statistics(x)
	@assert mean ≈ [2, 0] && variance ≈ [0, 1] "Channels of 2s and of ±1"
	println("  ✓ Values by hand")
	y = randn(Xoshiro(12), Float32, 3, 4, 5, 6)
	mean, variance = channel_statistics(y)
	for c in 1:5
		values = vec(y[:, :, c, :])
		@assert mean[c] ≈ sum(values) / 72 && variance[c] ≈ sum(abs2, values .- sum(values) / 72) / 72 "Channel $c"
	end
	println("  ✓ Each channel over its positions and images")
	println("✅ Channel statistics work correctly!")
end

test_unit_channel_statistics()

# %% [markdown]
#=
### 🧪 Unit Test: The BatchNorm2d Layer

**What we're testing**: the initial parameters and state; in training, outputs of mean 0 and variance 1 for each
channel, and running statistics moved by the momentum; in test mode, the running statistics used and kept, one image
normalised alone as in its batch; the errors
**Why it matters**: a layer with two modes fails silently in the wrong one
**Expected**: the formula's values
=#

# %% test
function test_unit_batchnorm2d()
	println("🧪 Unit Test: The BatchNorm2d Layer...")
	bn = BatchNorm2d(8)
	ps, st = setup(Xoshiro(13), bn)
	@assert ps.scale == ones(Float32, 8) && ps.bias == zeros(Float32, 8) && parameter_count(bn) == 16 "Parameters"
	@assert st.running_mean == zeros(Float32, 8) && st.running_var == ones(Float32, 8) && st.training "State"
	println("  ✓ Parameters and state")
	x = randn(Xoshiro(14), Float32, 4, 4, 8, 32) .* 10 .+ 5
	y, trained = bn(x, ps, st)
	mean, variance = channel_statistics(y)
	@assert all(abs.(mean) .< 1.0f-4) && all(abs.(variance .- 1) .< 1.0f-3) "Each channel to mean 0, variance 1"
	batch_mean, batch_variance = channel_statistics(x)
	@assert trained.running_mean ≈ 0.1f0 .* batch_mean "The running mean, moved a tenth of the way"
	@assert trained.running_var ≈ 0.9f0 .+ 0.1f0 .* batch_variance .* (512 / 511) "The running variance, unbiased"
	@assert st.running_mean == zeros(Float32, 8) "The state passed in unchanged"
	println("  ✓ Training: normalised by the batch, the running statistics updated")
	frozen = testmode(trained)
	z, kept = bn(x, ps, frozen)
	@assert kept === frozen "Test mode keeps the state"
	@assert z ≈ (x .- reshape(trained.running_mean, 1, 1, :)) ./ sqrt.(reshape(trained.running_var, 1, 1, :) .+ 1.0f-5)
	@assert first(bn(x[:, :, :, 1:1], ps, frozen)) ≈ z[:, :, :, 1:1] "One image alone, as in its batch"
	println("  ✓ Test mode: the running statistics, read only")
	@assert try bn(randn(Float32, 4, 4, 3, 2), ps, st); false catch error; error isa DimensionMismatch end
	@assert try bn(randn(Float32, 1, 1, 8, 1), ps, st); false catch error; error isa ArgumentError end
	@assert size(first(bn(randn(Float32, 1, 1, 8, 1), ps, frozen))) == (1, 1, 8, 1) "One value in test mode"
	println("  ✓ The wrong channels refused, and one value per channel in training")
	println("✅ The BatchNorm2d layer works correctly!")
end

test_unit_batchnorm2d()

# %% [markdown]
#=
### 🧪 Unit Test: Batch Normalisation's Gradients

**What we're testing**: the rule's three routes against finite differences in which the statistics move with the
input, its one route with fixed statistics, and gradients that reach the scale and the bias through the layer
**Why it matters**: a normalisation whose parameters get no gradient looks fine, trains fine and learns nothing
**Expected**: agreement within $10^{-2}$; a channel's input gradient summing to 0 in training; for the sum of the
outputs, the bias's gradient $H \cdot W \cdot N$ and the scale's 0
=#

# %% test
function test_unit_batchnorm_backward()
	println("🧪 Unit Test: Batch Normalisation's Gradients...")
	rng = Xoshiro(15)
	x, scale, bias = randn(rng, Float32, 2, 2, 2, 3), Float32[1.3, 0.7], Float32[0.2, -0.4]
	upstream = randn(rng, Float32, 2, 2, 2, 3)
	mean, variance = channel_statistics(x)
	_, pullback = rrule(batchnorm, x, scale, bias, mean, variance; training = true)
	Δx, Δscale, Δbias, Δmean, Δvariance = pullback(upstream)
	moving(v) = sum(upstream .* batchnorm(v, scale, bias, channel_statistics(v)...; training = true))
	@assert isapprox(Δx, numerical_gradient(moving, x); rtol = 1.0f-2, atol = 1.0f-2) "Three routes"
	@assert all(abs.(sum(Δx; dims = (1, 2, 4))) .< 1.0f-4) "Shifting a whole channel changes nothing"
	scaled(s) = sum(upstream .* batchnorm(x, s, bias, mean, variance))
	@assert isapprox(Δscale, numerical_gradient(scaled, scale); rtol = 1.0f-2, atol = 1.0f-2) "The scale"
	@assert Δbias ≈ vec(sum(upstream; dims = (1, 2, 4))) && Δmean === nothing && Δvariance === nothing "The bias"
	println("  ✓ Training: the three routes, against finite differences")
	fixed_mean, fixed_variance = Float32[0.5, -0.2], Float32[2.0, 0.5]
	_, pullback = rrule(batchnorm, x, scale, bias, fixed_mean, fixed_variance)
	fixed(v) = sum(upstream .* batchnorm(v, scale, bias, fixed_mean, fixed_variance))
	@assert isapprox(first(pullback(upstream)), numerical_gradient(fixed, x); rtol = 1.0f-2, atol = 1.0f-2) "One route"
	println("  ✓ Test mode: one route")
	bn = BatchNorm2d(3)
	ps, st = setup(Xoshiro(16), bn)
	images = randn(Xoshiro(17), Float32, 2, 2, 3, 4)
	_, (grads,) = value_and_gradient(p -> sum_along(first(bn(images, p, st))), ps)
	@assert grads.bias == fill(16.0f0, 3) && all(abs.(grads.scale) .< 1.0f-4) "∂ sum / ∂ bias = 16, ∂ sum / ∂ scale = Σ x̂ = 0"
	println("  ✓ Through the layer and the engine, to the scale and the bias")
	println("✅ Batch normalisation's gradients work correctly!")
end

test_unit_batchnorm_backward()

# %% [markdown]
#=
## 🔧 Integration: Building a Complete CNN

Convolutions, activations and pooling, then a dense layer that classifies: `flatten` turns each image's maps into one
column, the input of a `Linear` (Lux calls the layer `FlattenLayer`). TinyTorch's `SimpleCNN`, for $32 \times 32$
colour images in 10 classes:

| Layer | Output for $B$ images | Parameters | Values per image |
|:---|:---|---:|---:|
| **Input** | $(32, 32, 3, B)$ | 0 | 3,072 |
| **Conv2d((3, 3), 3 => 16, relu; padding = 1)** | $(32, 32, 16, B)$ | $3 \cdot 3 \cdot 3 \cdot 16 + 16 = 448$ | 16,384 |
| **MaxPool2d(2)** | $(16, 16, 16, B)$ | 0 | 4,096 |
| **Conv2d((3, 3), 16 => 32, relu; padding = 1)** | $(16, 16, 32, B)$ | $3 \cdot 3 \cdot 16 \cdot 32 + 32 = 4{,}640$ | 8,192 |
| **MaxPool2d(2)** | $(8, 8, 32, B)$ | 0 | 2,048 |
| **flatten** | $(2048, B)$ | 0 | 2,048 |
| **Linear(2048 => 10)** | $(10, B)$ | $2048 \cdot 10 + 10 = 20{,}490$ | 10 |
| **Total** | | **25,578** | |

### Weight Sharing Against a Dense Network

| | CNN | Dense network | |
|:---|:---|:---|:---|
| **First stage** | `Conv2d`: 448 | `Linear(3072 => 1000)`: 3,073,000 | 6,859 times fewer |
| **Second stage** | `Conv2d`: 4,640 | `Linear(1000 => 500)`: 500,500 | 108 times fewer |
| **Classifier** | `Linear(2048 => 10)`: 20,490 | `Linear(500 => 10)`: 5,010 | |
| **Total** | **25,578**, 102 KB | **3,578,510**, 14.3 MB | 140 times fewer |

### The Receptive Field Grows

The receptive field of a value is the region of the input that can change it. Carry it, $r$, and the jump $j$, the
input pixels one step of the layer spans, from $r = j = 1$; a layer of kernel $k$ and stride $s$ sets
$r \leftarrow r + (k - 1)\, j$, then $j \leftarrow j s$.

| Layer | $k$, $s$ | Receptive field |
|:---|:---|:---|
| **Conv1** | 3, 1 | $3 \times 3$ |
| **Pool1** | 2, 2 | $4 \times 4$ |
| **Conv2** | 3, 1 | $8 \times 8$ |
| **Pool2** | 2, 2 | $10 \times 10$ |
=#

# %% export
"""
    flatten(x)

`x` as a matrix whose columns are its samples, the last dimension: `(H, W, C, N)` becomes `(H·W·C, N)`, the input
of a `Linear` layer.
"""
flatten(x) = reshape_to(x, :, size(x, ndims(x)))

"""
    simple_cnn(classes = 10)

TinyTorch's `SimpleCNN`, for `32 × 32` colour images: two blocks of a `3 × 3` convolution with ReLU, padding 1, and a
`2 × 2` max pooling, of 16 then 32 filters, then `flatten` and a `Linear` layer to `classes` scores.

TODO: Build it as a `Sequential`.

APPROACH:
1. `Conv2d((3, 3), 3 => 16, relu; padding = 1)` and `MaxPool2d(2)`: `32 × 32` to `16 × 16`
2. `Conv2d((3, 3), 16 => 32, relu; padding = 1)` and `MaxPool2d(2)`: to `8 × 8`
3. `flatten`, then `Linear(32 * 8 * 8 => classes)`

EXAMPLE:
```julia
julia> model = simple_cnn(); ps, st = setup(Xoshiro(1), model);
julia> size(first(model(randn(Float32, 32, 32, 3, 2), ps, st)))
(10, 2)
```
"""
function simple_cnn(classes::Integer = 10)
	# BEGIN SOLUTION
	return Sequential(
		Conv2d((3, 3), 3 => 16, relu; padding = 1), MaxPool2d(2),
		Conv2d((3, 3), 16 => 32, relu; padding = 1), MaxPool2d(2),
		flatten, Linear(32 * 8 * 8 => classes))
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: The CNN

**What we're testing**: scores for each image, the parameter count of the table, a batch of 8
**Why it matters**: the layers must fit together, each one's output the next one's input
**Expected**: scores `(10, B)`, 25,578 parameters
=#

# %% test
function test_unit_simple_cnn()
	println("🧪 Unit Test: The CNN...")
	model = simple_cnn(10)
	ps, st = setup(Xoshiro(18), model)
	@assert size(first(model(randn(Xoshiro(19), Float32, 32, 32, 3, 2), ps, st))) == (10, 2) "Ten scores per image"
	@assert parameter_count(model) == 25_578 == sum(length, parameter_arrays(ps)) "The table's 25,578 parameters"
	@assert size(first(model(randn(Xoshiro(20), Float32, 32, 32, 3, 8), ps, st))) == (10, 8) "A batch of 8"
	println("  ✓ Scores, parameters and batches")
	println("✅ The CNN works correctly!")
end

test_unit_simple_cnn()

# %% [markdown]
#=
### Patterns at New Places

The textbook (6.3.2) says that sharing a filter across positions works as data augmentation built into the network:
a pattern learned at one place is recognised at all. A test of it: $12 \times 12$ images with one bar of 5 pixels,
horizontal (class 1) or vertical (class 2), and noise. The networks learn from bars in the left half of the image,
and are tested on bars in the right half, at positions they never saw.

The CNN: two convolutions, a batch normalisation and a max pooling, then global average pooling, an `AvgPool2d` over
the whole $6 \times 6$ map, which takes each filter's mean response wherever it was (textbook, p. 248), then a
`Linear` layer. The dense network has the same input and 3.6 times the parameters.
=#

# %% test
"""
    bar_images(rng, n; columns = 1:12)

`n` images `12 × 12 × 1` of noise with a bar of 5 pixels, horizontal (label 1) or vertical (label 2), placed in the
columns `columns`; their labels; and the rightmost column of each bar.
"""
function bar_images(rng, n; columns = 1:12)
	x = 0.2f0 .* randn(rng, Float32, 12, 12, 1, n)
	labels = rand(rng, 1:2, n)
	rightmost = zeros(Int, n)
	for k in 1:n
		if labels[k] == 1
			row, left = rand(rng, 1:12), rand(rng, first(columns):(last(columns) - 4))
			x[row, left:(left + 4), 1, k] .+= 1
			rightmost[k] = left + 4
		else
			top, column = rand(rng, 1:8), rand(rng, columns)
			x[top:(top + 4), column, 1, k] .+= 1
			rightmost[k] = column
		end
	end
	return x, labels, rightmost
end

"""A CNN for `bar_images`: convolutions, batch normalisation, pooling, and global average pooling."""
bar_cnn() = Sequential(
	Conv2d((3, 3), 1 => 8; padding = 1), BatchNorm2d(8), relu, MaxPool2d(2),
	Conv2d((3, 3), 8 => 16, relu; padding = 1), AvgPool2d(6), flatten, Linear(16 => 2))

# %%
function demonstrate_new_places()
	println("🏗️ Patterns at New Places...")
	x, labels, _ = bar_images(Xoshiro(30), 512; columns = 1:6)
	train = DataLoader(TensorDataset(x, labels); batch_size = 32, shuffle = true, rng = Xoshiro(31))
	seen = DataLoader(TensorDataset(bar_images(Xoshiro(32), 256; columns = 1:6)[1:2]...); batch_size = 128)
	new_x, new_labels, rightmost = bar_images(Xoshiro(33), 256; columns = 7:12)
	border = rightmost .== 12
	dense = Sequential(flatten, Linear(144 => 32, relu), Linear(32 => 2))
	println("Network   parameters   seen places   new places   against the right border   elsewhere")
	for (name, model) in (("CNN", bar_cnn()), ("Dense", dense))
		ps, st = setup(Xoshiro(34), model)
		trainer = Trainer(model, ps, st, Adam(0.01), cross_entropy_loss)
		for _ in 1:10
			train_epoch!(trainer, train)
		end
		_, seen_accuracy = evaluate(trainer, seen)
		scores, _ = model(new_x, trainer.ps, testmode(trainer.st))
		right = map(argmax, eachcol(scores)) .== new_labels
		percent(v) = string(round(100v; digits = 1), "%")
		println(rpad(name, 10), lpad(parameter_count(model), 10), lpad(percent(seen_accuracy), 14),
			lpad(percent(sum(right) / 256), 13), lpad(string(percent(sum(right[border]) / count(border)), " of ",
			count(border)), 27), lpad(string(percent(sum(right[.!border]) / count(.!border)), " of ", count(.!border)), 14))
	end
end

demonstrate_new_places()

# %% [markdown]
#=
**What the measurement shows.** Where they learned, both networks do well: the CNN classifies 100% of the bars at the
places it saw, the dense network 93.8%. At new places the dense network guesses, 46.9%: the weights of its pixels in
the right half only ever saw noise. The CNN, with a quarter of the parameters, gets 89.1%, and 98.9% away from the
right border: filters learned on the left find the bars on the right. Its errors are bars that end in the last
column, of which it gets 68.3%: there the zero padding lies to their right, as it did for no bar in training.
Equivariance holds up to the borders (textbook, p. 248).
=#

# %% [markdown]
#=
## 📊 Systems Analysis: The Cost of a Convolution

Three measurements: the order of the loops, the loops against a lowering to one matrix product, and where a CNN's
memory goes.

### The Order of the Seven Loops

The same convolution four ways: your loops, with the window's rows innermost, 3 iterations; TinyTorch's order, with
the input channel innermost, 16 iterations reading values `H × W` apart in memory; a column of outputs innermost,
each weight multiplied into a whole column of the input, 30 iterations side by side in memory; and the same with
`@inbounds`, which tells Julia not to check that each index is inside its array.
=#

# %%
"""The shortest of `n` timings of `f()`, in milliseconds."""
milliseconds(f; n = 5) = minimum(@elapsed(f()) for _ in 1:n) * 1000

"""The convolution of `x` with `weight`, stride 1 and no padding, the seven loops in TinyTorch's order."""
function conv2d_channel_innermost(x, weight)
	kernel_h, kernel_w, in_channels, out_channels = size(weight)
	out_h, out_w, batch = size(x, 1) - kernel_h + 1, size(x, 2) - kernel_w + 1, size(x, 4)
	y = zeros(Float32, out_h, out_w, out_channels, batch)
	for b in 1:batch, o in 1:out_channels, i in 1:out_h, j in 1:out_w
		total = 0.0f0
		for p in 1:kernel_h, q in 1:kernel_w, c in 1:in_channels
			total += x[i + p - 1, j + q - 1, c, b] * weight[p, q, c, o]
		end
		y[i, j, o, b] = total
	end
	return y
end

"""The same, with a column of outputs innermost: each weight multiplied into a column of the input."""
function conv2d_outputs_innermost(x, weight)
	kernel_h, kernel_w, in_channels, out_channels = size(weight)
	out_h, out_w, batch = size(x, 1) - kernel_h + 1, size(x, 2) - kernel_w + 1, size(x, 4)
	y = zeros(Float32, out_h, out_w, out_channels, batch)
	for b in 1:batch, o in 1:out_channels, c in 1:in_channels, q in 1:kernel_w, p in 1:kernel_h
		w = weight[p, q, c, o]
		for j in 1:out_w, i in 1:out_h
			y[i, j, o, b] += x[i + p - 1, j + q - 1, c, b] * w
		end
	end
	return y
end

"""The same again, its indices unchecked."""
function conv2d_outputs_innermost_unchecked(x, weight)
	kernel_h, kernel_w, in_channels, out_channels = size(weight)
	out_h, out_w, batch = size(x, 1) - kernel_h + 1, size(x, 2) - kernel_w + 1, size(x, 4)
	y = zeros(Float32, out_h, out_w, out_channels, batch)
	@inbounds for b in 1:batch, o in 1:out_channels, c in 1:in_channels, q in 1:kernel_w, p in 1:kernel_h
		w = weight[p, q, c, o]
		for j in 1:out_w, i in 1:out_h
			y[i, j, o, b] += x[i + p - 1, j + q - 1, c, b] * w
		end
	end
	return y
end

function analyze_loop_order()
	println("📊 Analysis: The Order of the Seven Loops...")
	x, weight = randn(Xoshiro(80), Float32, 32, 32, 16, 8), randn(Xoshiro(81), Float32, 3, 3, 16, 32)
	multiply_adds = 30 * 30 * 32 * 3 * 3 * 16 * 8
	variants = (("Yours: the window's rows innermost", conv2d),
		("TinyTorch's: the channels innermost", conv2d_channel_innermost),
		("A column of outputs innermost", conv2d_outputs_innermost),
		("The same, with @inbounds", conv2d_outputs_innermost_unchecked))
	println("Order                                    time   multiply-adds per second")
	for (name, f) in variants
		@assert f(x, weight) ≈ conv2d(x, weight)
		time = milliseconds(() -> f(x, weight))
		println(rpad(name, 37), lpad(string(round(time; digits = 1), " ms"), 10),
			lpad(string(round(multiply_adds / time / 1e6; digits = 2), " billion"), 16))
	end
end

analyze_loop_order()

# %% [markdown]
#=
**What the measurement shows.** Without `@inbounds`, the order changes the time by less than a factor of two, and
yours is the slowest, 0.57 billion multiply-adds a second: its innermost loop runs only 3 times, and each start of it
costs about as much as its work. TinyTorch's runs 16 times and is faster, 1.01 billion, although it reads values 4 KB
apart: the whole input, 0.5 MB, is in the cache, where distance costs little. A column of outputs innermost reads
neighbours, and gains nothing by that alone, 0.88 billion. With `@inbounds` the same loop runs at 5.34 billion, 9
times yours: unchecked, a long loop over neighbouring values is one the compiler turns into vector instructions,
several multiply-adds at once (SIMD), and a check that may throw keeps it from that, as `sqrt` did in Module 07. The
order that matters is the one that gives the compiler a long, regular, unchecked innermost loop.

### Loops Against One Matrix Product: im2col

The textbook's im2col (6.3.3) copies each window into a column of a matrix, $K_h K_w C_{\text{in}}$ values long, one
column per output position; the filters become the rows of another matrix, and the convolution is one matrix
product, which BLAS runs at the machine's full speed. The price: each input value is copied into every window that
covers it, up to $K_h K_w$ times.
=#

# %%
"""The windows of `x`, `K_h × K_w` with stride 1 and no padding, each a column: `(K_h·K_w·C, H_out·W_out·N)`."""
function im2col(x, kernel_h, kernel_w)
	height, width, channels, batch = size(x)
	out_h, out_w = height - kernel_h + 1, width - kernel_w + 1
	columns = Array{Float32}(undef, kernel_h * kernel_w * channels, out_h * out_w * batch)
	column = 0
	for b in 1:batch, j in 1:out_w, i in 1:out_h
		column += 1
		row = 0
		for c in 1:channels, q in 1:kernel_w, p in 1:kernel_h
			row += 1
			columns[row, column] = x[i + p - 1, j + q - 1, c, b]
		end
	end
	return columns
end

"""The convolution as im2col and one matrix product."""
function conv2d_im2col(x, weight)
	kernel_h, kernel_w, in_channels, out_channels = size(weight)
	out_h, out_w, batch = size(x, 1) - kernel_h + 1, size(x, 2) - kernel_w + 1, size(x, 4)
	product = transpose(reshape(weight, :, out_channels)) * im2col(x, kernel_h, kernel_w)
	return permutedims(reshape(product, out_channels, out_h, out_w, batch), (2, 3, 1, 4))
end

function analyze_im2col()
	println("📊 Analysis: Loops Against One Matrix Product...")
	x, weight = randn(Xoshiro(82), Float32, 32, 32, 16, 32), randn(Xoshiro(83), Float32, 3, 3, 16, 32)
	multiply_adds = 30 * 30 * 32 * 3 * 3 * 16 * 32
	@assert conv2d_im2col(x, weight) ≈ conv2d(x, weight)
	loops, lowered = milliseconds(() -> conv2d(x, weight)), milliseconds(() -> conv2d_im2col(x, weight))
	copying = milliseconds(() -> im2col(x, 3, 3))
	println("The seven loops:              ", round(loops; digits = 1), " ms, ",
		round(multiply_adds / loops / 1e6; digits = 2), " billion multiply-adds per second")
	println("im2col and one product:       ", round(lowered; digits = 1), " ms, of which the copy ",
		round(copying; digits = 1), " ms")
	println("The input:                    ", round(sizeof(x) / 1e6; digits = 2), " MB")
	println("Its windows, as columns:      ", round(sizeof(im2col(x, 3, 3)) / 1e6; digits = 2), " MB, ",
		round(sizeof(im2col(x, 3, 3)) / sizeof(x); digits = 2), " times the input")
end

analyze_im2col()

# %% [markdown]
#=
**What the measurement shows.** For a batch of 32, your loops take 234 ms, 0.57 billion multiply-adds a second as
before; im2col and one product take 8.2 ms, 29 times less. Of those, 6.2 ms are the copy; the other 2 ms, the
product of 133 million multiply-adds and the reordering of its result, run at more than 66 billion a second: BLAS
splits the matrices into blocks that stay in the cache and the registers, and uses vector instructions and every
core. The copy is the price: its columns take 16.59 MB, 7.91 times the 2.1 MB input, nine values for each of 900
windows of a channel of 1,024 pixels, $9 \times 900 / 1024$. The copy, not the arithmetic, is now most of the time,
and the memory of eight inputs; implicit GEMM computes each window's addresses inside the product instead (textbook,
p. 252).

### Where a CNN's Memory Goes

The parameters of `simple_cnn` against those of the dense network of the table, and the record of Module 06, the
values the walk back keeps, for a batch of 32 images.
=#

# %%
function analyze_cnn_memory()
	println("📊 Analysis: Where a CNN's Memory Goes...")
	cnn = simple_cnn(10)
	dense = Sequential(flatten, Linear(3072 => 1000, relu), Linear(1000 => 500, relu), Linear(500 => 10))
	println("Parameters: CNN ", parameter_count(cnn), ", dense ", parameter_count(dense), ", ",
		round(parameter_count(dense) / parameter_count(cnn); digits = 1), " times as many")
	ps, st = setup(Xoshiro(84), cnn)
	x, labels = randn(Xoshiro(85), Float32, 32, 32, 3, 32), rand(Xoshiro(86), 1:10, 32)
	h, values = x[:, :, :, 1:1], 3072
	for (layer, p, s) in zip(cnn.layers, ps, st)
		h, _ = apply(layer, h, p, s)
		values += length(h)
	end
	println("Values of one image's layer outputs, the input included: ", values)
	weights = Base.summarysize(ps)
	record = Base.summarysize(cross_entropy_loss(first(cnn(x, track(ps), st)), labels)) - weights
	println("The weights:                     ", round(weights / 1e3; digits = 1), " KB")
	println("The record of a batch of 32:     ", round(record / 1e6; digits = 2), " MB, ",
		round(record / weights; digits = 1), " times the weights")
end

analyze_cnn_memory()

# %% [markdown]
#=
**What the measurement shows.** The CNN has 139.9 times fewer parameters than the dense network, 102.7 KB of them;
yet for a batch of 32 its record holds 10.62 MB, 103.5 times the weights. One image's layer outputs are 35,850
values, but the record keeps about 83,000 for each image, 2.3 times as many: Module 06's engine keeps the result of
every function, and each `Conv2d` makes three, the convolution, the convolution plus its bias, and the ReLU.
TinyTorch's table counts the ReLU's apart, 60,426. Frameworks fuse the bias and the activation into the convolution,
and keep less. Either way, in training a CNN's memory is its values, not its weights, and it grows with the batch
(textbook, 6.3.4.1).
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again; then a network with batch normalisation and both poolings, in both modes; and the bars at new
places, which the CNN must classify.
=#

# %% test
function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_output_size()
	test_unit_pad_spatial()
	test_unit_conv2d()
	test_unit_conv2d_backward()
	test_unit_conv2d_layer()
	test_unit_maxpool2d()
	test_unit_avgpool2d()
	test_unit_pooling_backward()
	test_unit_channel_statistics()
	test_unit_batchnorm2d()
	test_unit_batchnorm_backward()
	test_unit_simple_cnn()
	println("Running integration scenarios...")
	model = Sequential(
		Conv2d((3, 3), 3 => 8; padding = 1), BatchNorm2d(8), relu, MaxPool2d(2),
		Conv2d((3, 3), 8 => 16; padding = 1), BatchNorm2d(16), relu, AvgPool2d(2))
	ps, st = setup(Xoshiro(40), model)
	features, trained = model(randn(Xoshiro(41), Float32, 32, 32, 3, 4), ps, st)
	@assert size(features) == (8, 8, 16, 4) "32 × 32 to 8 × 8, 16 channels"
	@assert parameter_count(model) == 224 + 16 + 1168 + 32 == sum(length, parameter_arrays(ps)) "Parameters"
	@assert trained.layer_2.running_mean != st.layer_2.running_mean "Training moved the running statistics"
	single, _ = model(randn(Xoshiro(42), Float32, 32, 32, 3, 1), ps, testmode(trained))
	@assert size(single) == (8, 8, 16, 1) "One image in test mode"
	@assert length(maxpool2d(randn(Float32, 32, 32, 32, 1), 2)) * 4 == 32 * 32 * 32 "Pooling keeps a quarter"
	println("  ✓ Convolutions, batch normalisation and pooling, in both modes")
	train = DataLoader(TensorDataset(bar_images(Xoshiro(43), 512; columns = 1:6)[1:2]...); batch_size = 32,
		shuffle = true, rng = Xoshiro(44))
	unseen = DataLoader(TensorDataset(bar_images(Xoshiro(45), 256; columns = 7:12)[1:2]...); batch_size = 128)
	model = bar_cnn()
	ps, st = setup(Xoshiro(46), model)
	trainer = Trainer(model, ps, st, Adam(0.01), cross_entropy_loss)
	for _ in 1:10
		train_epoch!(trainer, train)
	end
	_, accuracy = evaluate(trainer, unseen)
	@assert accuracy > 0.85 "Bars at new places: $accuracy"
	println("  ✓ Trained on the left half, ", round(100accuracy; digits = 1), "% right on the right half")
	println("🎉 ALL TESTS PASSED! Module 09 is complete.")
end

test_module()

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: The Memory of One Layer

**Scenario**: 64 filters of $3 \times 3 \times 3$, stride 1, padding 1, on $224 \times 224$ colour images (📐's
table).

**Question**: the output of one image is 12.85 MB; what is it for a batch of 32, and what must training keep of it?

**Consider**:
- $12.85 \times 32 = 411$ MB, for one layer, against 6.9 KB of filters
- The walk back needs this layer's output until it reaches it (📊, the record)
- Activation recomputation (textbook, 7.4.3.2): which values could be computed again rather than kept?

### Question 2: Locality and the Order of the Loops

**Question**: why does a convolution use the cache better than a dense layer of as many parameters, and what made
📊's fastest loop fast?

**Consider**:
- Each filter is reused at every position; each weight of a dense layer once for each sample
- 📊: four orders within a factor of two of each other, then 9 times faster with `@inbounds`: what did the compiler
  do with that loop that it could not do with a check in it?
- 📊's input fitted in the cache: what changes for images whose channels do not?

### Question 3: The im2col Trade-Off

**Question**: when is copying the input $K^2$ times worth it?

**Consider**:
- 📊's time of the loops against the copy and the product: where did the time go?
- The copy is $K_h K_w / (S_h S_w)$ times the input; for a stride equal to the kernel, no copy at all
- A phone with a few gigabytes shared with everything else: implicit GEMM (textbook, p. 252) computes each window's
  addresses on the fly instead

### Question 4: What Pooling Saves Besides Parameters

**Question**: five stages of $2 \times 2$ pooling: what do they do to a $224 \times 224$ map, and to everything after
it?

**Consider**:
- $2^5 = 32$ times smaller on each side, $32^2 = 1{,}024$ times fewer values
- The record, the gradients of the walk back, and the next layers' work, each a quarter at each stage
- An object smaller than the windows: what remains of it?

### Question 5: Depthwise Separable Convolutions

**Question**: why do networks for phones (MobileNet) replace a convolution by a depthwise one and a $1 \times 1$ one?

**Consider**:
- A standard convolution: $K_h K_w C_{\text{in}} C_{\text{out}}$ multiply-adds per position; the pair:
  $K_h K_w C_{\text{in}} + C_{\text{in}} C_{\text{out}}$
- Their ratio, $1 / C_{\text{out}} + 1 / (K_h K_w)$: for $K = 3$ and $C_{\text{out}} = 64$, $0.127$, about 8 times
  less work
- The textbook (6.3.5) on MobileNetV2: 13.7 times fewer operations than ResNet-50, but on a GPU only a modest
  speedup. Why?

After these, consider: what surprised you most? Which trade-offs did you meet, memory or time, generality or
structure?
=#

# %% [markdown]
#=
## ⭐ Aha Moment: The Same Filter Finds the Same Edge Anywhere

**What you built:** convolution and pooling, which turn a grid of pixels into maps of features.

**Why it matters:** a dense layer must learn a pattern at every place separately; a convolution shares one filter
across all of them. The textbook's Example 6.3 (p. 249): a vertical edge detector on a $7 \times 7$ image with an
edge in column 3, then with the edge moved to column 5.
=#

# %%
function demo_convolutions()
	println("🎯 AHA MOMENT: The Same Filter Finds the Same Edge Anywhere")
	image, shifted = zeros(Float32, 7, 7, 1, 1), zeros(Float32, 7, 7, 1, 1)
	image[:, 3, 1, 1] .= 1
	shifted[:, 5, 1, 1] .= 1
	edge = reshape(Float32[-1 0 1; -1 0 1; -1 0 1], 3, 3, 1, 1)
	before, after = conv2d(image, edge), conv2d(shifted, edge)
	println("The edge in column 3, its feature map:")
	show(stdout, "text/plain", before[:, :, 1, 1])
	println("\nThe edge in column 5:")
	show(stdout, "text/plain", after[:, :, 1, 1])
	println()
	@assert after[:, 3:5, 1, 1] == before[:, 1:3, 1, 1] "Equivariant: the same responses, two columns to the right"
	println("Equivariant: the same responses, moved two columns, as the edge was")
	@assert maxpool2d(before, 5) == maxpool2d(after, 5) == fill(3.0f0, 1, 1, 1, 1)
	println("Invariant after a global max pooling: 3.0 both times")
	println("✨ One filter of 9 weights finds the edge wherever it is!")
end

demo_convolutions()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Convolutions

Congratulations! You have built the operations of computer vision.

### Key Accomplishments
- `conv2d`, seven loops over a padded batch of images, and `Conv2d`, with He's initialisation
- `maxpool2d` and `avgpool2d`, and their layers, `MaxPool2d` and `AvgPool2d`
- `channel_statistics` and `BatchNorm2d`, batch statistics in training and running ones in inference, in the state
- `simple_cnn`, 25,578 parameters where a dense network of the same stages has 3,578,510
- All tests pass (`test_module()`), up to a CNN that recognises bars at places it never saw

### Systems Insights Discovered
- **Weight sharing generalises across positions**: trained on bars in the left half of an image, the CNN classified
  98.9% of those in the right half away from the border, where a dense network of 3.6 times its parameters guessed
- **The innermost loop matters more than the order**: four orders ran within a factor of two of each other, until
  `@inbounds` let a long loop over neighbouring values use vector instructions, 9 times faster than yours
- **A matrix product beats the loops it replaces**: im2col and BLAS ran 29 times faster than the loops, at the cost of
  copying the input 7.9 times
- **The values, not the weights, fill memory**: for a batch of 32, the record of `simple_cnn` is 103.5 times its
  weights, and a `Conv2d` keeps three values for each of its outputs
- **Store or recompute**: max pooling's walk back scans each window again rather than keep its winner
- **Training and inference are two functions**: batch normalisation divides by other numbers in each mode, and
  forgetting `testmode` fails silently

### Ready for Next Steps
Images are now an input of Spinther, beside the vectors of the first modules.

**Next**: Module 10 turns text into numbers with a tokeniser, the second kind of input, on which Modules 11 to 13
build a transformer.
=#
