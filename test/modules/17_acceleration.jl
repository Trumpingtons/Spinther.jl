# Written by scripts/build_course.jl from course/17_acceleration.jl: edit that file, not this one.

using Random: Xoshiro

function test_unit_products()
	println("🧪 Unit Test: Faster Products...")
	rng = Xoshiro(1)
	for (m, K, n) in ((1, 1, 1), (7, 13, 5), (70, 130, 65))
		a, b = randn(rng, Float32, m, K), randn(rng, Float32, K, n)
		expected = matmul(a, b)
		@assert matmul_reordered(a, b) ≈ expected && blas_matmul(a, b) ≈ expected
		for tile in (1, 3, 64)
			@assert tiled_matmul(a, b; tile) ≈ expected "tile $(tile), $(m) × $(K) × $(n)"
		end
	end
	a, b = randn(rng, Float32, 4, 6, 3), randn(rng, Float32, 6, 5, 3)
	@assert blas_matmul(a, b) ≈ matmul(a, b) "A batch"
	@assert blas_matmul(view(a, :, :, 1), b[:, :, 1]) ≈ matmul(a[:, :, 1], b[:, :, 1]) "A view, copied to Float32"
	println("  ✓ The products, by tiles and by BLAS, and a batch")
	x, w = randn(rng, Float32, 6, 4), randn(rng, Float32, 3, 6)
	(_, (gw, gx)) = value_and_gradient((w, x) -> sum_along(blas_matmul(w, x)), w, x)
	(_, (ew, ex)) = value_and_gradient((w, x) -> sum_along(matmul(w, x)), w, x)
	@assert gw ≈ ew && gx ≈ ex "The rule, against Module 01's"
	println("  ✓ The rule of blas_matmul")
	@assert try matmul_reordered(a[:, :, 1], a[:, :, 1]); false catch e; e isa DimensionMismatch end
	@assert try blas_matmul(a, b[:, :, 1]); false catch e; e isa Union{ArgumentError, DimensionMismatch} end
	@assert try tiled_matmul(a[:, :, 1], b[:, :, 1]; tile = 0); false catch e; e isa ArgumentError end
	println("✅ Faster products work correctly!")
end

test_unit_products()

function test_unit_fusion()
	println("🧪 Unit Test: Fusion...")
	@assert fused_gelu(Float32[0]) == Float32[0]
	@assert isapprox(fused_gelu(Float32[1])[1], 0.8411920f0; atol = 1.0f-6) "0.5 (1 + tanh(0.7978846 × 1.044715))"
	@assert isapprox(fused_gelu(Float32[-3])[1], -0.0036374f0; atol = 1.0f-6)
	@assert isapprox(fused_gelu(Float32[2])[1], 1.9545977f0; atol = 1.0f-6)
	x = randn(Xoshiro(2), Float32, 1000, 100)
	@assert fused_gelu(x) ≈ unfused_gelu(x)
	println("  ✓ The same values")
	bytes = sizeof(x)
	@assert measure_allocations(() -> fused_gelu(x)) < 1.1bytes "One array"
	@assert measure_allocations(() -> unfused_gelu(x)) > 8.5bytes "Nine arrays"
	println("  ✓ One array against nine")
	println("✅ Fusion works correctly!")
end

test_unit_fusion()

function test_unit_im2col()
	println("🧪 Unit Test: Convolution by im2col...")
	x = reshape(Float32.(1:9), 3, 3, 1, 1)
	@assert im2col(x, 2) == Float32[1 2 4 5; 2 3 5 6; 4 5 7 8; 5 6 8 9]
	@assert size(im2col(randn(Float32, 8, 8, 3, 2), 3; padding = 1)) == (27, 128)
	println("  ✓ The columns of a small image")
	rng = Xoshiro(3)
	for (stride, padding) in ((1, 0), (1, 1), (2, 1), ((2, 1), (0, 1)))
		x = randn(rng, Float32, 7, 6, 3, 2)
		cols = im2col(x, (3, 2); stride, padding)
		C = randn(rng, Float32, size(cols))
		@assert isapprox(sum(cols .* C), sum(x .* col2im(C, size(x), (3, 2); stride, padding)); rtol = 1.0e-4)
		w = randn(rng, Float32, 3, 2, 3, 4)
		@assert im2col_conv2d(x, w; stride, padding) ≈ conv2d(x, w; stride, padding)
		(_, (gx, gw)) = value_and_gradient((x, w) -> sum_along(im2col_conv2d(x, w; stride, padding)), x, w)
		(_, (ex, ew)) = value_and_gradient((x, w) -> sum_along(conv2d(x, w; stride, padding)), x, w)
		@assert gx ≈ ex && gw ≈ ew "Gradients, stride $(stride), padding $(padding)"
	end
	println("  ✓ col2im is im2col's transpose; convolutions and gradients as Module 09's")
	@assert try im2col_conv2d(randn(Float32, 5, 5, 2, 1), randn(Float32, 3, 3, 3, 1)); false catch e
		e isa DimensionMismatch end
	@assert try col2im(zeros(Float32, 4, 3), (3, 3, 1, 1), 2); false catch e; e isa DimensionMismatch end
	println("✅ Convolution by im2col works correctly!")
end

test_unit_im2col()

function test_unit_accelerate()
	println("🧪 Unit Test: Accelerating a Network...")
	rng = Xoshiro(4)
	cases = ((Sequential(Linear(10 => 16, relu), Linear(16 => 3)), randn(rng, Float32, 10, 5)),
		(simple_cnn(), randn(rng, Float32, 32, 32, 3, 2)))
	for (model, x) in cases
		fast = accelerate(model)
		@assert count(layer -> layer isa Accelerated, fast.layers) == count(l -> l isa Union{Linear, Conv2d}, model.layers)
		ps, st = setup(Xoshiro(5), model)
		@assert parameter_count(fast) == parameter_count(model)
		@assert first(fast(x, ps, st)) ≈ first(model(x, ps, st)) "The same outputs, with the same parameters"
		(_, (g,)) = value_and_gradient(p -> sum_along(first(fast(x, p, st))), ps)
		(_, (e,)) = value_and_gradient(p -> sum_along(first(model(x, p, st))), ps)
		@assert all(pair -> pair[1] ≈ pair[2], zip(parameter_arrays(g), parameter_arrays(e))) "Gradients"
	end
	println("  ✓ A chain of Linear layers and simple_cnn")
	@assert accelerate(relu) === relu
	@assert try Accelerated(Linear(3 => 2))(randn(Float32, 4, 1), first(setup(rng, Linear(3 => 2))), NamedTuple());
		false catch e; e isa DimensionMismatch end
	println("✅ Accelerating a network works correctly!")
end

test_unit_accelerate()

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_products()
	test_unit_fusion()
	test_unit_im2col()
	test_unit_accelerate()
	println("Running integration scenarios...")
	model = Sequential(Conv2d((3, 3), 2 => 4, relu; padding = 1), x -> reshape_to(x, :, size(x, 4)), Linear(4 * 6 * 6 => 3))
	fast = accelerate(model)
	ps, st = setup(Xoshiro(50), model)
	twin = deepcopy(ps)
	x, labels = randn(Xoshiro(51), Float32, 6, 6, 2, 8), rand(Xoshiro(52), 1:3, 8)
	slow_optimiser, fast_optimiser = setup(Adam(0.01f0), ps), setup(Adam(0.01f0), twin)
	for _ in 1:5
		slow_loss, (g,) = value_and_gradient(p -> cross_entropy_loss(first(model(x, p, st)), labels), ps)
		fast_loss, (h,) = value_and_gradient(p -> cross_entropy_loss(first(fast(x, p, st)), labels), twin)
		@assert isapprox(slow_loss[], fast_loss[]; rtol = 1.0e-4)
		update!(slow_optimiser, ps, g)
		update!(fast_optimiser, twin, h)
	end
	@assert all(pair -> isapprox(pair[1], pair[2]; rtol = 1.0e-3),
		zip(parameter_arrays(ps), parameter_arrays(twin)))
	println("  ✓ A convolutional network and its accelerated twin, trained together, stayed together")
	println("🎉 ALL TESTS PASSED! Module 17 is complete.")
end

test_module()
