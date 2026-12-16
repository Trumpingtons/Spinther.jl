# Written by scripts/build_course.jl from course/06_autograd.jl: edit that file, not this one.

using Random: Xoshiro

function test_unit_unbroadcast()
	println("🧪 Unit Test: unbroadcast...")
	reduced = unbroadcast(ones(Float32, 128, 32), zeros(Float32, 128))
	@assert size(reduced) == (128,) && all(==(32), reduced) "A bias is summed over the batch, the last dimension"
	println("  ✓ A missing last dimension is summed")
	reduced = unbroadcast(ones(Float32, 5, 10), zeros(Float32, 1, 10))
	@assert size(reduced) == (1, 10) && all(==(5), reduced) "A dimension of size 1 is summed and kept"
	println("  ✓ A dimension of size 1 is summed")
	reduced = unbroadcast(ones(Float32, 10, 5, 32), zeros(Float32, 10, 1))
	@assert size(reduced) == (10, 1) && all(==(5 * 32), reduced) "Both at once"
	println("  ✓ Both at once")
	Δ = randn(Xoshiro(1), Float32, 10, 5)
	@assert unbroadcast(Δ, zeros(Float32, 10, 5)) === Δ "Nothing to sum: Δ itself"
	println("  ✓ Nothing to sum")
	@assert unbroadcast(ones(Float32, 128, 32), 2.0f0) == 128 * 32 "A number receives the sum of everything"
	println("  ✓ A number")
	println("✅ unbroadcast works correctly!")
end

test_unit_unbroadcast()

function test_unit_arithmetic_backward()
	println("🧪 Unit Test: Arithmetic Backward Passes...")
	a, b, Δ = Float32[1, 2, 3], Float32[4, 5, 6], Float32[1, 1, 1]
	@assert last(rrule(add, a, b))(Δ) == (Δ, Δ) "add passes the gradient on to both"
	@assert last(rrule(subtract, a, b))(Δ) == (Δ, -Δ) "subtract negates the gradient of the second"
	@assert last(rrule(multiply, a, b))(Δ) == (b, a) "multiply gives each the other input"
	Δa, Δb = last(rrule(divide, a, b))(Δ)
	@assert Δa ≈ 1 ./ b && Δb ≈ -a ./ b .^ 2 "divide: 1/b and -a/b²"
	A, B, G = Float32[1 2; 3 4], Float32[5 6; 7 8], Float32[1 2; 3 4]
	ΔA, ΔB = last(rrule(matmul, A, B))(G)
	@assert ΔA ≈ G * B' && ΔB ≈ A' * G "matmul: Ȳ Bᵀ and Aᵀ Ȳ"
	ΔA, Δv = last(rrule(matmul, A, Float32[1, 2]))(Float32[1, 1])
	@assert ΔA ≈ Float32[1, 1] * Float32[1, 2]' && Δv ≈ A' * Float32[1, 1] "a matrix times a vector"
	Δu, Δv = last(rrule(matmul, Float32[1, 2], Float32[3, 4]))(fill(2.0f0))
	@assert Δu == Float32[6, 8] && Δv == Float32[2, 4] "two vectors: the dot product"
	X, Y = randn(Xoshiro(2), Float32, 2, 3, 4), randn(Xoshiro(3), Float32, 3, 5, 4)
	ΔX, ΔY = last(rrule(matmul, X, Y))(ones(Float32, 2, 5, 4))
	@assert all(ΔX[:, :, t] ≈ ones(Float32, 2, 5) * Y[:, :, t]' && ΔY[:, :, t] ≈ X[:, :, t]' * ones(Float32, 2, 5) for t in 1:4) "a batch: each matrix, along the last dimension"
	println("✅ Arithmetic backward passes work correctly!")
end

test_unit_arithmetic_backward()

function test_unit_shape_reduction_backward()
	println("🧪 Unit Test: Shape and Reduction Backward Passes...")
	cube = reshape(Float32.(1:24), 2, 3, 4)
	order = (2, 3, 1)
	G = reshape(Float32.(1:24), 3, 4, 2)
	Δcube, _ = last(rrule(permute, cube, order))(G)
	@assert size(Δcube) == (2, 3, 4) && Δcube == permutedims(G, invperm(collect(order))) "permute: the inverse permutation, with three dimensions"
	x = Float32[1 2 3; 4 5 6]
	Δx, _, _ = last(rrule(transpose_dims, x))(Float32[1 2; 3 4; 5 6])
	@assert Δx == Float32[1 3 5; 2 4 6] "transpose_dims: swapped back"
	Δx = first(last(rrule(reshape_to, x, 3, 2))(Float32[1 4; 2 5; 3 6]))
	@assert Δx == Float32[1 3 5; 2 4 6] "reshape_to: the size of the input, the same order of elements"
	Δv = first(last(rrule(getindex, Float32[1, 2, 3, 4], 2:3))(Float32[10, 20]))
	@assert Δv == Float32[0, 10, 20, 0] "indexing: the chosen positions, 0 elsewhere"
	Δv = first(last(rrule(getindex, Float32[1, 2, 3, 4], [1, 1, 4]))(Float32[1, 2, 3]))
	@assert Δv == Float32[3, 0, 0, 3] "an index chosen twice adds both gradients"
	Δx = first(last(rrule(getindex, x, 2, 3))(5.0f0))
	@assert Δx == Float32[0 0 0; 0 0 5] "one element"
	mask = Bool[1 0 0; 0 0 1]
	Δx = first(last(rrule(masked_fill, x, mask, -1.0f9))(ones(Float32, 2, 3)))
	@assert Δx == Float32[0 1 1; 1 1 0] "masked_fill: no gradient where masked"
	@assert first(last(rrule(copy, x))(x)) == x "copy: unchanged"
	@assert first(last(rrule(sum_along, x))(2.0f0)) == fill(2.0f0, 2, 3) "sum: every element"
	@assert first(last(rrule(sum_along, x; dims = 2))(Float32[1; 2;;])) == Float32[1 1 1; 2 2 2] "sum along a dimension"
	@assert first(last(rrule(mean_along, x))(6.0f0)) ≈ ones(Float32, 2, 3) "mean: divided by 6"
	@assert first(last(rrule(mean_along, x; dims = 1))(Float32[2 4 6])) ≈ Float32[1 2 3; 1 2 3] "mean along a dimension"
	@assert first(last(rrule(max_along, x))(1.0f0)) == Float32[0 0 0; 0 0 1] "max: only the largest"
	@assert first(last(rrule(max_along, Float32[1 5; 4 2]; dims = 1))(Float32[10 20])) == Float32[0 20; 10 0] "max along a dimension"
	@assert first(last(rrule(max_along, Float32[3, 3, 1]))(1.0f0)) == Float32[0.5, 0.5, 0] "ties share the gradient"
	println("✅ Shape and reduction backward passes work correctly!")
end

test_unit_shape_reduction_backward()

function test_unit_broadcast_gradients()
	println("🧪 Unit Test: Broadcasting in Gradients...")
	x, bias = randn(Xoshiro(4), Float32, 3, 4), ones(Float32, 3)
	Δx, Δbias = last(rrule(add, x, bias))(ones(Float32, 3, 4))
	@assert size(Δx) == (3, 4) && Δbias == fill(4.0f0, 3) "A bias: summed over the 4 samples"
	println("  ✓ A bias broadcast over the batch")
	Δx, Δscalar = last(rrule(add, x, 5.0f0))(ones(Float32, 3, 4))
	@assert size(Δx) == (3, 4) && Δscalar == 12 "A number"
	println("  ✓ A number")
	x, y = randn(Xoshiro(5), Float32, 10, 5, 32), randn(Xoshiro(6), Float32, 10, 1)
	Δx, Δy = last(rrule(multiply, x, y))(ones(Float32, 10, 5, 32))
	@assert size(Δx) == size(x) && size(Δy) == size(y) && Δy ≈ sum(x; dims = (2, 3))[:, :, 1] "Several dimensions"
	println("  ✓ Several dimensions")
	a, b = randn(Xoshiro(7), Float32, 16, 8), randn(Xoshiro(8), Float32, 16)
	for f in (add, subtract, multiply, divide)
		@assert size(last(last(rrule(f, a, b))(ones(Float32, 16, 8)))) == (16,) "$(nameof(f)): a gradient of size (16,)"
	end
	println("  ✓ add, subtract, multiply and divide")
	Δout = randn(Xoshiro(9), Float32, 128, 32)
	_, Δbias = last(rrule(add, zeros(Float32, 128, 32), zeros(Float32, 128)))(Δout)
	@assert Δbias ≈ vec(sum(Δout; dims = 2)) "A Linear layer's bias: the sum of the output's gradient over the batch"
	println("  ✓ A Linear layer's bias")
	println("✅ Broadcasting gradient tests pass!")
end

test_unit_broadcast_gradients()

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

"""Whether the pullback of `f` at `x`, given `upstream`, matches finite differences of `sum(upstream .* f(x))`."""
function check_rule(f, x, upstream; kwargs...)
	analytic = first(last(rrule(f, x; kwargs...))(upstream))
	numeric = numerical_gradient(v -> sum(upstream .* f(v; kwargs...)), x)
	return isapprox(analytic, numeric; rtol = 1.0f-2, atol = 1.0f-2)
end

function test_unit_activation_backward()
	println("🧪 Unit Test: Activation Backward Passes...")
	x = Float32[-1.5, -0.25, 0.75, 2.0]       # both sides of 0, so that a sign error cannot hide
	for f in (relu, sigmoid, tanh_activation, gelu)
		@assert check_rule(f, x, ones(Float32, 4)) "$(nameof(f)): the pullback disagrees with finite differences"
		println("  ✓ $(nameof(f)) matches finite differences")
	end
	# softmax is unchanged by adding a constant, so a uniform upstream gives a gradient of 0, which a pullback
	# returning zeros would pass: the upstream is not uniform
	@assert check_rule(softmax, x, Float32[1, 0, 0, 0]) "softmax disagrees with finite differences"
	X = randn(Xoshiro(10), Float32, 3, 4)
	@assert check_rule(softmax, X, randn(Xoshiro(11), Float32, 3, 4); dims = 1) "softmax of a batch"
	println("  ✓ softmax matches finite differences")
	@assert first(last(rrule(gelu, Float32[-Inf, Inf]))(Float32[1, 1])) == Float32[0, 1] "gelu at ±Inf: 0 and 1"
	println("✅ Activation backward passes work correctly!")
end

test_unit_activation_backward()

function test_unit_loss_backward()
	println("🧪 Unit Test: Loss Backward Passes...")
	p, t = Float32[0.5, 0.8, 0.2, 0.9], Float32[1, 1, 0, 0]
	n = length(p)
	Δp, Δt = last(rrule(mse_loss, p, t))(1.0f0)
	@assert Δp ≈ 2 .* (p .- t) ./ n && Δt ≈ -Δp "mse: 2(p - t)/N, and its opposite"
	@assert !(Δp ≈ (p .- t) ./ n) "mse: the factor 2 is missing"
	@assert !(Δp ≈ 2 .* (p .- t)) "mse: the division by N is missing"
	println("  ✓ mse: 2(p - t)/N")
	Δp, Δt = last(rrule(binary_cross_entropy_loss, p, t))(1.0f0)
	@assert Δp ≈ (p .- t) ./ (p .* (1 .- p) .* n) "bce: (p - t)/(p(1 - p)N)"
	@assert Δt ≈ (log.(1 .- p) .- log.(p)) ./ n "bce: the targets' gradient"
	@assert isapprox(Δp, numerical_gradient(v -> binary_cross_entropy_loss(v, t), p); rtol = 1.0f-2) "bce: finite differences"
	Δp, _ = last(rrule(binary_cross_entropy_loss, Float32[0, 0.5], Float32[1, 1]))(1.0f0)
	@assert Δp[1] == 0 && Δp[2] ≈ -1 "bce: 0 for a prediction outside the clamp, however wrong"
	println("  ✓ bce: (p - t)/(p(1 - p)N), 0 outside the clamp")
	println("✅ Loss backward passes work correctly!")
end

test_unit_loss_backward()

function test_unit_one_hot()
	println("🧪 Unit Test: One-Hot Encoding...")
	@assert one_hot([1, 3, 2], 3) == Float32[1 0 0; 0 0 1; 0 1 0] "A column for each sample"
	single = one_hot(2, 4)
	@assert size(single) == (4, 1) && single[2, 1] == 1 && sum(single) == 1 "One class: one column"
	@assert all(==(1), sum(one_hot(1:5, 5); dims = 1)) "Each column sums to 1"
	println("✅ One-hot encoding works correctly!")
end

test_unit_one_hot()

function test_unit_cross_entropy_backward()
	println("🧪 Unit Test: Cross-Entropy and Log-Softmax Backward Passes...")
	logits = Float32[2.0; 1.0; 0.1;;]
	Δz, Δt = last(rrule(cross_entropy_loss, logits, [1]))(1.0f0)
	@assert isapprox(Δz, Float32[-0.341; 0.242; 0.099;;]; atol = 1.0f-3) "softmax minus one-hot"
	@assert Δt === nothing "Integer classes have no gradient"
	Z, t = randn(Xoshiro(12), Float32, 4, 6), [1, 4, 2, 2, 3, 1]
	Δz = first(last(rrule(cross_entropy_loss, Z, t))(1.0f0))
	@assert Δz ≈ (softmax(Z; dims = 1) .- one_hot(t, 4)) ./ 6 "A batch: divided by B"
	@assert isapprox(Δz, numerical_gradient(z -> cross_entropy_loss(z, t), Z); rtol = 1.0f-2, atol = 1.0f-3) "finite differences"
	Δv = first(last(rrule(cross_entropy_loss, Float32[2.0, 1.0, 0.1], 1))(1.0f0))
	@assert size(Δv) == (3,) && isapprox(Δv, Float32[-0.341, 0.242, 0.099]; atol = 1.0f-3) "One sample as a vector"
	@assert check_rule(log_softmax, Z, randn(Xoshiro(13), Float32, 4, 6); dims = 1) "log_softmax: finite differences"
	println("✅ Cross-entropy and log-softmax backward passes work correctly!")
end

test_unit_cross_entropy_backward()

function test_unit_engine()
	println("🧪 Unit Test: The Engine...")
	x = Variable(Float32[2])
	z = add(multiply(x, 3), 1)
	@assert z isa Variable && z.op === add "A function given a Variable records itself"
	backward!(z)
	@assert x.grad == Float32[3] "d(3x + 1)/dx = 3"
	a, b = Variable(Float32[1 2]), Variable(Float32[3; 4;;])
	backward!(matmul(a, b))
	@assert a.grad == Float32[3 4] && b.grad == Float32[1; 2;;] "matmul through the engine"
	x = Variable(Float32[1, 2])
	backward!(sum_along(multiply(x, 2)))
	@assert x.grad == Float32[2, 2] "a sum of 2x"
	@assert add(Float32[1], Float32[2]) isa Vector{Float32} "Plain arrays record nothing"
	println("✅ The engine works correctly!")
end

test_unit_engine()

function test_unit_reused_gradients()
	println("🧪 Unit Test: Gradients Through a Value Used Twice...")
	x, W = Variable(Float32[2;;]), Variable(Float32[3;;])
	y = matmul(x, W)
	backward!(multiply(y, y))                           # (xW)²: 2(xW)x = 24 and 2(xW)W = 36
	@assert W.grad == Float32[24;;] && x.grad == Float32[36;;] "y = xW, loss = y²"
	println("  ✓ y = xW, loss = y²")
	x, W = Variable(Float32[2;;]), Variable(Float32[3;;])
	z = matmul(x, W)
	backward!(add(z, z))
	@assert W.grad == Float32[4;;] "z = xW, out = z + z: from both"
	println("  ✓ z + z gathers from both")
	x, W = Variable(Float32[1;;]), Variable(Float32[1;;])
	h = matmul(x, W)
	for _ in 1:8
		h = add(h, h)
	end
	backward!(h)
	@assert W.grad == Float32[2^8;;] "Eight levels of reuse: 2^8, in one walk"
	println("  ✓ Eight levels: 2^8")
	leaf = Variable(Float32[2])
	shared = multiply(leaf, 2)
	backward!(sum_along(multiply(shared, 3)); retain_graph = true)
	backward!(sum_along(multiply(shared, 4)))
	@assert leaf.grad == Float32[14] "Two walks through a retained graph both reach the leaf"
	released = try
		backward!(sum_along(multiply(shared, 5)))
		false
	catch error
		error isa ArgumentError && occursin("released", error.msg)
	end
	@assert released "A released graph is an error, not a gradient that stops silently"
	@assert leaf.grad == Float32[14] "A walk refused changes no gradient"
	println("  ✓ A retained graph, then a released one")
	wrong_seed = try
		backward!(Variable(Float32[1, 2]), ones(Float32, 3, 2))
		false
	catch error
		error isa DimensionMismatch
	end
	@assert wrong_seed "The seed must have the size of the value"
	println("✅ Gradients through a value used twice work correctly!")
end

test_unit_reused_gradients()

function test_unit_network_gradient()
	println("🧪 Unit Test: The Gradient of a Network...")
	model = Sequential(Linear(4 => 5, tanh_activation), Linear(5 => 3))
	ps, st = setup(Xoshiro(14), model)
	x, labels = randn(Xoshiro(15), Float32, 4, 6), [1, 3, 2, 2, 1, 3]
	loss_of(ps) = cross_entropy_loss(first(model(x, ps, st)), labels)
	loss, (grads,) = value_and_gradient(loss_of, ps)
	@assert loss ≈ loss_of(ps) "value_and_gradient: the loss, as the plain parameters give it"
	@assert size(grads.layer_1.weight) == (5, 4) && size(grads.layer_2.bias) == (3,) "The structure of the parameters"
	with_weight(w) = loss_of(merge(ps, (layer_1 = merge(ps.layer_1, (weight = w,)),)))
	@assert isapprox(grads.layer_1.weight, numerical_gradient(with_weight, ps.layer_1.weight); rtol = 2.0f-2, atol = 1.0f-3) "The first layer's weight"
	with_bias(b) = loss_of(merge(ps, (layer_2 = merge(ps.layer_2, (bias = b,)),)))
	@assert isapprox(grads.layer_2.bias, numerical_gradient(with_bias, ps.layer_2.bias); rtol = 2.0f-2, atol = 1.0f-3) "The last layer's bias"
	println("✅ The gradient of a network works correctly!")
end

test_unit_network_gradient()

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_unbroadcast()
	test_unit_arithmetic_backward()
	test_unit_shape_reduction_backward()
	test_unit_broadcast_gradients()
	test_unit_activation_backward()
	test_unit_loss_backward()
	test_unit_one_hot()
	test_unit_cross_entropy_backward()
	test_unit_engine()
	test_unit_reused_gradients()
	test_unit_network_gradient()
	println("Running integration scenarios...")
	x = Variable(Float32[1; 2;;])
	W1, b1 = Variable(Float32[0.5 0.2; 0.3 0.4; 0.1 0.6]), Variable(Float32[0.1, 0.2, 0.3])
	W2 = Variable(Float32[0.1 0.2 0.3])
	h1 = add(matmul(W1, x), b1)
	h2 = matmul(W2, h1)
	@assert size(h1) == (3, 1) && size(h2) == (1, 1)
	backward!(multiply(h2, h2))
	@assert all(v -> v.grad !== nothing && size(v.grad) == size(v.value), (x, W1, b1, W2)) "Every parameter has a gradient of its size"
	println("  ✓ Layers by hand")
	x = Variable(Float32[2])
	backward!(multiply(x, 3))
	backward!(multiply(x, 5))
	@assert x.grad == Float32[8] "Two walks add up: 3 + 5"
	zero_grad!(x)
	@assert x.grad === nothing
	println("  ✓ Gradients accumulate until zero_grad!")
	a, b = Variable(Float32[1 2; 3 4]), Variable(Float32[2 1; 1 2])
	backward!(sum_along(multiply(add(matmul(a, b), a), b)))
	Ga = numerical_gradient(v -> sum((v * b.value .+ v) .* b.value), a.value)
	@assert isapprox(a.grad, Ga; rtol = 1.0f-2) "((ab) + a) ⊙ b"
	println("  ✓ A composite expression")
	x = Variable(Float32[1 5 3; 4 2 6])
	backward!(add(add(mean_along(x), sum_along(max_along(x; dims = 1))), sum_along(copy(x))))
	@assert x.grad ≈ fill(1.0f0 / 6, 2, 3) .+ Float32[0 1 0; 1 0 1] .+ 1 "mean, max along a dimension, copy"
	println("  ✓ Reductions and copies")
	v = Variable(Float32[1, 2, 3, 4])
	backward!(sum_along(multiply(v[2:end], v[end])))
	@assert v.grad == Float32[0, 4, 4, 2 + 3 + 4 + 4] "Indexing, with end"
	println("  ✓ Indexing")
	println("🎉 ALL TESTS PASSED! Module 06 is complete.")
end

test_module()
