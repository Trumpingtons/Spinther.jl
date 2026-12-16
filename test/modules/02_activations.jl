# Written by scripts/build_course.jl from course/02_activations.jl: edit that file, not this one.

function test_unit_sigmoid()
	println("🧪 Unit Test: Sigmoid...")
	@assert sigmoid(0.0f0) == 0.5f0
	x = Float32[-3, -1, 0, 1, 3]
	@assert sigmoid(x) ≈ Float32[0.0474259, 0.2689414, 0.5, 0.7310586, 0.9525741]
	@assert eltype(sigmoid(x)) == Float32 && size(sigmoid(tensor([1 2; 3 4]))) == (2, 2)
	@assert all(0 .< sigmoid(Float32[-10, -1, 0, 1, 10]) .< 1)
	@assert sigmoid(-x) ≈ 1 .- sigmoid(x)
	extremes = sigmoid(Float32[-1000, 1000])
	@assert !any(isnan, extremes) "sigmoid must not give NaN far from zero"
	@assert extremes[1] == 0 && extremes[2] == 1
	@assert sigmoid(-100.0f0) > 0 "sigmoid(-100) is 3.7e-44, which a Float32 holds: keep the exponent of exp at most 0"
	println("✅ Sigmoid works correctly!")
end

test_unit_sigmoid()

function test_unit_relu()
	println("🧪 Unit Test: ReLU...")
	@assert relu(Float32[-2, -1, 0, 1, 2]) == Float32[0, 0, 0, 1, 2]
	@assert relu(-3.5f0) === 0.0f0 && relu(2.5f0) === 2.5f0
	x = tensor(reshape(-5:6, 3, 4))
	@assert relu(x) == max.(0, x) && size(relu(x)) == (3, 4)
	@assert count(iszero, relu(Float32[-1, 1, -2, 2])) == 2
	println("✅ ReLU works correctly!")
end

test_unit_relu()

function test_unit_tanh()
	println("🧪 Unit Test: Tanh...")
	@assert tanh_activation(0.0f0) == 0
	x = Float32.(range(-6, 6; length = 49))
	@assert maximum(abs.(tanh_activation(x) .- tanh.(x))) < 1.0f-6
	@assert tanh_activation(Float32[-2, 0, 2]) ≈ Float32[-0.9640276, 0, 0.9640276]
	@assert tanh_activation(-x) ≈ -tanh_activation(x)
	@assert tanh_activation(Float32[-1000, 1000]) == Float32[-1, 1]
	@assert eltype(tanh_activation(x)) == Float32
	println("✅ Tanh works correctly!")
end

test_unit_tanh()

function test_unit_gelu()
	println("🧪 Unit Test: GELU...")
	@assert isapprox(gelu(Float32[-1, 0, 1]), Float32[-0.15420423, 0, 0.84579575]; atol = 1.0f-6)
	grid = Float32.(range(-4, 4; length = 8001))
	values = gelu(grid)
	@assert isapprox(minimum(values), -0.16364f0; atol = 1.0f-4) && isapprox(grid[argmin(values)], -0.751f0; atol = 1.0f-2)
	@assert gelu(10.0f0) ≈ 10.0f0 && abs(gelu(-10.0f0)) < 1.0f-6
	@assert gelu(-Inf32) == 0 && gelu(Inf32) == Inf32
	@assert eltype(gelu(grid)) == Float32
	println("✅ GELU works correctly!")
end

test_unit_gelu()

function test_unit_softmax()
	println("🧪 Unit Test: Softmax...")
	@assert softmax(Float32[1, 2, 3, 4]) ≈ Float32[0.0320586, 0.0871443, 0.2368828, 0.6439143]
	logits = Float32[1 -2 0.5; 2 0 0.5; 3 2 0.5]
	p = softmax(logits)
	reference = exp.(Float64.(logits)) ./ sum(exp.(Float64.(logits)); dims = 1)
	@assert size(p) == (3, 3) && p ≈ Float32.(reference)
	@assert all(abs.(sum(p; dims = 1) .- 1) .< 1.0f-6)
	@assert softmax(logits .+ 100) ≈ p "softmax must not change when a constant is added"
	big = softmax(Float32[1000, 1001, 1002])
	@assert !any(isnan, big) && big ≈ softmax(Float32[0, 1, 2])
	masked = softmax(Float32[1 -Inf; -Inf -Inf; 3 -Inf])
	@assert masked[2, 1] == 0 && masked[1, 1] + masked[3, 1] ≈ 1 && masked[:, 2] == Float32[0, 0, 0]
	@assert softmax(logits; dims = 2) ≈ permutedims(softmax(permutedims(logits)))
	@assert eltype(p) == Float32
	println("✅ Softmax works correctly!")
end

test_unit_softmax()

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_sigmoid()
	test_unit_relu()
	test_unit_tanh()
	test_unit_gelu()
	test_unit_softmax()
	println("Running integration scenarios...")
	# Two layers with ReLU between them, then softmax over three classes, for a batch of four samples
	W1 = tensor([0.5 -0.2; -0.3 0.8; 0.1 0.4; -0.6 -0.1])
	W2 = tensor([0.2 -0.5 0.3 0.1; -0.4 0.6 0.2 -0.3; 0.7 0.1 -0.2 0.5])
	X = tensor([1 -1 0.5 2; 0 2 -1.5 1])
	hidden = relu(matmul(W1, X))
	probabilities = softmax(matmul(W2, hidden))
	@assert size(probabilities) == (3, 4) && all(probabilities .>= 0)
	@assert all(abs.(sum(probabilities; dims = 1) .- 1) .< 1.0f-6)
	@assert probabilities ≈ Float32.(begin
		z = Float64.(W2) * max.(0, Float64.(W1) * Float64.(X))
		exp.(z) ./ sum(exp.(z); dims = 1)
	end)
	# Without the activation, two layers are one: W2 (W1 X) = (W2 W1) X
	@assert matmul(W2, matmul(W1, X)) ≈ matmul(matmul(W2, W1), X)
	@assert !(matmul(W2, relu(matmul(W1, X))) ≈ matmul(matmul(W2, W1), X))
	println("🎉 ALL TESTS PASSED! Module 02 is complete.")
end

test_module()
