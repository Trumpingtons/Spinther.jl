# Written by scripts/build_course.jl from course/01_tensor.jl: edit that file, not this one.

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
