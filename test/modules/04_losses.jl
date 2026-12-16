# Written by scripts/build_course.jl from course/04_losses.jl: edit that file, not this one.

using Random: Xoshiro

function test_unit_log_softmax()
	println("🧪 Unit Test: Log-Softmax...")
	x = Float32[1 0.1; 2 0.2; 3 0.9]
	result = log_softmax(x)
	reference = Float64.(x) .- log.(sum(exp.(Float64.(x)); dims = 1))
	@assert size(result) == (3, 2) && eltype(result) == Float32 && result ≈ Float32.(reference)
	@assert all(abs.(sum(exp.(result); dims = 1) .- 1) .< 1.0f-6) "The exponentials of each column sum to 1"
	large = log_softmax(Float32[100, 101, 102])
	@assert all(isfinite, large) && large ≈ log_softmax(Float32[0, 1, 2])
	@assert log_softmax(Float32[100, 200, 300]) == Float32[-200, -100, 0] "log(softmax) gives -Inf here: log_softmax must not"
	@assert log_softmax(x; dims = 2) ≈ permutedims(log_softmax(permutedims(x)))
	println("✅ Log-softmax works correctly!")
end

test_unit_log_softmax()

function test_unit_mse_loss()
	println("🧪 Unit Test: Mean Squared Error...")
	@assert mse_loss(Float32[1, 2, 3], Float32[1, 2, 3]) == 0
	loss = mse_loss(Float32[1, 2, 3], Float32[1.5, 2.5, 2.8])
	@assert loss isa Float32 && loss ≈ 0.18f0
	a, b = randn(Xoshiro(1), Float32, 4, 5), randn(Xoshiro(2), Float32, 4, 5)
	@assert mse_loss(a, b) ≈ sum((a .- b) .^ 2) / 20 && mse_loss(a, b) >= 0
	refused(p, t, kind) = try
		mse_loss(p, t)
		false
	catch error
		error isa kind
	end
	@assert refused(Float32[1 2 3], Float32[1, 2, 3], DimensionMismatch) "A row against a column must be refused"
	@assert refused(Float32[], Float32[], ArgumentError)
	println("✅ Mean squared error works correctly!")
end

test_unit_mse_loss()

function test_unit_cross_entropy_loss()
	println("🧪 Unit Test: Cross-Entropy...")
	confident = Float32[10 -10; -10 10; -10 -10]
	@assert cross_entropy_loss(confident, [1, 2]) < 0.01
	@assert cross_entropy_loss(ones(Float32, 3, 2), [1, 2]) ≈ log(3.0f0)
	@assert cross_entropy_loss(Float32[10 -10; -10 -10; -10 10], [2, 2]) > 5
	cases = Float32[5 1.1 0.1; 1 1 5; 0.1 0.9 1]
	@assert isapprox([cross_entropy_loss(cases[:, k], 1) for k in 1:3], Float32[0.0254, 1.0019, 4.9254]; atol = 1.0f-3)
	@assert cross_entropy_loss(cases, [1, 1, 1]) ≈ sum(cross_entropy_loss(cases[:, k], 1) for k in 1:3) / 3
	large = cross_entropy_loss(Float32[100, 50, 25], 1)
	@assert isfinite(large) && large < 1.0f-6
	refused(targets, kind) = try
		cross_entropy_loss(ones(Float32, 3, 2), targets)
		false
	catch error
		error isa kind
	end
	@assert refused([0, 1], ArgumentError) "Class 0 does not exist: classes start at 1"
	@assert refused([1, 4], ArgumentError) && refused([1], DimensionMismatch)
	@assert refused([0.5, 1.0], MethodError) "A class is an integer"
	println("✅ Cross-entropy works correctly!")
end

test_unit_cross_entropy_loss()

function test_unit_binary_cross_entropy_loss()
	println("🧪 Unit Test: Binary Cross-Entropy...")
	targets = Float32[1, 0, 1, 0]
	@assert binary_cross_entropy_loss(Float32[0.9999, 0.0001, 0.9999, 0.0001], targets) < 0.01
	@assert binary_cross_entropy_loss(Float32[0.0001, 0.9999, 0.0001, 0.9999], targets) > 5
	@assert binary_cross_entropy_loss(fill(0.5f0, 4), targets) ≈ log(2.0f0)
	spam = binary_cross_entropy_loss(Float32[0.9, 0.1, 0.7, 0.3], targets)
	@assert spam ≈ -(2log(0.9f0) + 2log(0.7f0)) / 4
	@assert isapprox(binary_cross_entropy_loss(Float32[1], Float32[0]), 15.942f0; atol = 1.0f-3) "1 - 1e-7 is 0.9999999 in Float32"
	@assert isapprox(binary_cross_entropy_loss(Float32[0], Float32[1]), 16.118f0; atol = 1.0f-3)
	@assert isfinite(binary_cross_entropy_loss(Float32[0, 1, 0, 1], Float32[0, 1, 1, 0]))
	refused(p, t, kind) = try
		binary_cross_entropy_loss(p, t)
		false
	catch error
		error isa kind
	end
	@assert refused(Float32[0.2 0.8], Float32[0, 1], DimensionMismatch)
	@assert refused(Float32[1.2], Float32[1], ArgumentError) "A probability is at most 1"
	@assert refused(Float32[0.5], Float32[-1], ArgumentError)
	println("✅ Binary cross-entropy works correctly!")
end

test_unit_binary_cross_entropy_loss()

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_log_softmax()
	test_unit_mse_loss()
	test_unit_cross_entropy_loss()
	test_unit_binary_cross_entropy_loss()
	println("Running integration scenarios...")
	x = randn(Xoshiro(31), Float32, 4, 6)
	# Classification: three classes, the last layer with no activation
	classifier = Sequential(Linear(4 => 8, relu), Linear(8 => 3))
	ps, st = setup(Xoshiro(32), classifier)
	logits, _ = classifier(x, ps, testmode(st))
	labels = [1, 2, 3, 1, 2, 3]
	z = Float64.(logits)
	reference = -sum(z[labels[b], b] - log(sum(exp.(z[:, b]))) for b in 1:6) / 6
	@assert cross_entropy_loss(logits, labels) ≈ reference
	# Two classes: one output, a sigmoid, a 1 × B row made a vector
	detector = Linear(4 => 1, sigmoid)
	ps_detector, st_detector = setup(Xoshiro(33), detector)
	probabilities, _ = detector(x, ps_detector, st_detector)
	answers = Float32[1, 0, 1, 1, 0, 0]
	p = Float64.(vec(probabilities))
	@assert binary_cross_entropy_loss(vec(probabilities), answers) ≈ -sum(@. answers * log(p) + (1 - answers) * log(1 - p)) / 6
	# Regression: one output, no activation
	regressor = Linear(4 => 1)
	ps_regressor, st_regressor = setup(Xoshiro(34), regressor)
	values, _ = regressor(x, ps_regressor, st_regressor)
	@assert mse_loss(vec(values), zeros(Float32, 6)) ≈ sum(abs2, values) / 6
	# Extreme logits
	@assert isfinite(cross_entropy_loss(Float32[100, -100, 0], 1))
	println("🎉 ALL TESTS PASSED! Module 04 is complete.")
end

test_module()
