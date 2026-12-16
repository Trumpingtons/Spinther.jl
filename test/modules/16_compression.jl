# Written by scripts/build_course.jl from course/16_compression.jl: edit that file, not this one.

using Random: Xoshiro

function test_unit_magnitude_prune()
	println("🧪 Unit Test: Magnitude Pruning...")
	fresh() = (a = (; weight = Float32[1 -2; 3 -4]), b = (; weight = Float32[0.5 -6], bias = Float32[0.1]))
	@assert length(weight_arrays(fresh())) == 2 && sparsity(fresh()) == 0
	@assert sparsity(Float32[0 1; 0 0]) == 0.75
	ps = magnitude_prune!(fresh(), 0.5)
	@assert ps.a.weight == Float32[0 0; 3 -4] && ps.b.weight == Float32[0 -6] "The three smallest, from both layers"
	@assert ps.b.bias == Float32[0.1] && sparsity(ps) == 0.5 "The bias is left"
	println("  ✓ Global")
	ps = magnitude_prune!(fresh(), 0.5; scope = :layer)
	@assert ps.a.weight == Float32[0 0; 3 -4] && ps.b.weight == Float32[0 -6]
	ps = magnitude_prune!(fresh(), 0.75; scope = :layer)
	@assert ps.a.weight == Float32[0 0; 0 -4] && ps.b.weight == Float32[0 -6] "Three of four, one of two"
	@assert magnitude_prune!(fresh(), 0) == fresh() && sparsity(magnitude_prune!(fresh(), 1)) == 1
	println("  ✓ Layer by layer, none and all")
	ps = magnitude_prune!(fresh(), 0.5)
	masks = weight_masks(ps)
	foreach(a -> a .+= 1, weight_arrays(ps))
	@assert sparsity(ps) == 0 "An update moves the zeros"
	apply_masks!(ps, masks)
	@assert sparsity(ps) == 0.5 && ps.a.weight == Float32[0 0; 4 -3] "The masks put them back"
	println("  ✓ Masks")
	@assert try magnitude_prune!(fresh(), 1.5); false catch e; e isa ArgumentError end
	@assert try magnitude_prune!(fresh(), 0.5; scope = :row); false catch e; e isa ArgumentError end
	@assert try apply_masks!(fresh(), masks[1:1]); false catch e; e isa DimensionMismatch end
	println("✅ Magnitude pruning works correctly!")
end

test_unit_magnitude_prune()

function test_unit_structured_prune()
	println("🧪 Unit Test: Structured Pruning...")
	model = Sequential(Linear(4 => 6, relu), Linear(6 => 5, relu), Linear(5 => 3))
	ps, st = setup(Xoshiro(10), model)
	ps.layer_1.weight .*= reshape(Float32[6, 1, 5, 2, 4, 3], 6, 1) ./ sqrt.(sum(abs2, ps.layer_1.weight; dims = 2))
	ps.layer_1.bias .= Float32[1, 2, 3, 4, 5, 6] ./ 10
	pruned, pps = structured_prune(model, ps, 0.5)
	@assert size(pps.layer_1.weight) == (3, 4) && size(pps.layer_2.weight) == (3, 3) && size(pps.layer_3.weight) == (3, 3)
	@assert pps.layer_1.bias == Float32[0.1, 0.3, 0.5] "Neurons 1, 3 and 5, of norms 6, 5 and 4, kept"
	x = randn(Xoshiro(11), Float32, 4, 7)
	silenced = deepcopy(ps)
	silenced.layer_1.weight[[2, 4, 6], :] .= 0
	silenced.layer_1.bias[[2, 4, 6]] .= 0
	kept2 = sort(sortperm(vec(sum(abs2, silenced.layer_2.weight[:, [1, 3, 5]]; dims = 2)))[3:end])
	silenced.layer_2.weight[setdiff(1:5, kept2), :] .= 0
	silenced.layer_2.bias[setdiff(1:5, kept2)] .= 0
	@assert first(pruned(x, pps, st)) ≈ first(model(x, silenced, st)) "The same as silencing the neurons"
	println("  ✓ The outputs of the silenced neurons, and only theirs, removed")
	@assert parameter_count(pruned) == (4 * 3 + 3) + (3 * 3 + 3) + (3 * 3 + 3)
	@assert count_flops(pruned, (4, 7)).flops < count_flops(model, (4, 7)).flops
	same, sps = structured_prune(model, ps, 0)
	@assert first(same(x, sps, st)) ≈ first(model(x, ps, st)) "A fraction of 0 changes nothing"
	sps.layer_3.bias .+= 1
	@assert !(sps.layer_3.bias ≈ ps.layer_3.bias) "The pruned model's arrays are its own"
	@assert try structured_prune(Sequential(Linear(4 => 2)), (; layer_1 = ps.layer_3), 0.5); false catch e
		e isa ArgumentError end
	@assert try structured_prune(model, ps, 1); false catch e; e isa ArgumentError end
	println("  ✓ Sizes, parameters, operations, and the errors")
	println("✅ Structured pruning works correctly!")
end

test_unit_structured_prune()

function test_unit_low_rank()
	println("🧪 Unit Test: Low-Rank Factorisation...")
	rng = Xoshiro(20)
	W = randn(rng, Float32, 8, 1) * randn(rng, Float32, 1, 6) .+ randn(rng, Float32, 8, 1) * randn(rng, Float32, 1, 6)
	A, B = low_rank(W, 2)
	@assert size(A) == (8, 2) && size(B) == (2, 6) && maximum(abs, A * B - W) < 1.0f-4 "Rank 2, recovered"
	A1, B1 = low_rank(W, 1)
	σ = sort(sqrt.(max.(eigen_values_of(W' * W), 0)); rev = true)
	@assert isapprox(sqrt(sum(abs2, W - A1 * B1)), σ[2]; rtol = 1.0e-3) "The error is the singular value left out"
	@assert try low_rank(W, 4); false catch e; e isa ArgumentError end "8 × 6: break-even at 3.4"
	@assert try low_rank(W, 0); false catch e; e isa ArgumentError end
	println("  ✓ The factors, their error, and the break-even")
	layer = Linear(20 => 16, relu)
	ps, st = setup(Xoshiro(21), layer)
	model, mps = factorise(layer, ps, 4)
	x = randn(Xoshiro(22), Float32, 20, 5)
	A, B = low_rank(ps.weight, 4)
	@assert first(model(x, mps, setup(Xoshiro(0), model)[2])) ≈ max.(A * (B * x) .+ ps.bias, 0)
	@assert parameter_count(model) == 4 * (20 + 16) + 16
	println("  ✓ A factorised layer")
	println("✅ Low-rank factorisation works correctly!")
end

# The singular values for the test, computed apart from svd: the square roots of the eigenvalues of WᵀW, by Jacobi
# rotations, so that the test does not check svd against itself.
function eigen_values_of(S)
	S = Float64.(S)
	n = size(S, 1)
	for _ in 1:100, p in 1:(n - 1), q in (p + 1):n
		abs(S[p, q]) < 1.0e-14 && continue
		θ = (S[q, q] - S[p, p]) / (2S[p, q])
		t = sign(θ) / (abs(θ) + sqrt(θ^2 + 1))
		θ == 0 && (t = 1.0)
		c = 1 / sqrt(t^2 + 1)
		s = t * c
		for k in 1:n
			Spk, Sqk = S[p, k], S[q, k]
			S[p, k], S[q, k] = c * Spk - s * Sqk, s * Spk + c * Sqk
		end
		for k in 1:n
			Skp, Skq = S[k, p], S[k, q]
			S[k, p], S[k, q] = c * Skp - s * Skq, s * Skp + c * Skq
		end
	end
	return [S[i, i] for i in 1:n]
end

test_unit_low_rank()

function test_unit_distillation_loss()
	println("🧪 Unit Test: The Distillation Loss...")
	rng = Xoshiro(30)
	student, teacher = randn(rng, Float32, 5, 8), 3 .* randn(rng, Float32, 5, 8)
	labels = rand(rng, 1:5, 8)
	@assert distillation_loss(student, teacher, labels; alpha = 0)[] ≈ cross_entropy_loss(student, labels)[]
	soft(z, T) = (e = exp.(Float64.(z) ./ T .- maximum(Float64.(z) ./ T; dims = 1)); e ./ sum(e; dims = 1))
	for T in (1, 2, 5)
		p, q = soft(teacher, T), soft(student, T)
		expected = T^2 * sum(p .* log.(p ./ q)) / 8
		@assert isapprox(distillation_loss(student, teacher, labels; temperature = T, alpha = 1)[], expected; rtol = 1.0e-4)
	end
	@assert abs(distillation_loss(teacher, teacher, labels; alpha = 1)[]) < 1.0e-5 "The student is the teacher"
	println("  ✓ The two terms, and T²")
	loss, (gradient,) = value_and_gradient(z -> distillation_loss(z, teacher, labels), student)
	@assert size(gradient) == size(student) && all(isfinite, gradient) && loss[] > 0
	@assert try distillation_loss(student, teacher[:, 1:4], labels); false catch e; e isa DimensionMismatch end
	@assert try distillation_loss(student, teacher, labels; temperature = 0); false catch e; e isa ArgumentError end
	println("  ✓ A gradient, and the errors")
	println("✅ The distillation loss works correctly!")
end

test_unit_distillation_loss()

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_magnitude_prune()
	test_unit_structured_prune()
	test_unit_low_rank()
	test_unit_distillation_loss()
	println("Running integration scenarios...")
	model = Sequential(Linear(8 => 32, relu), Linear(32 => 32, relu), Linear(32 => 3))
	ps, st = setup(Xoshiro(40), model)
	x = randn(Xoshiro(41), Float32, 8, 64)
	labels = [argmax(view(x, 1:3, j)) for j in 1:64]
	optimiser = setup(Adam(0.01f0), ps)
	for _ in 1:150
		_, (gradient,) = value_and_gradient(p -> cross_entropy_loss(first(model(x, p, st)), labels), ps)
		update!(optimiser, ps, gradient)
	end
	trained = deepcopy(ps)
	magnitude_prune!(ps, 0.8)
	pruned_sparsity = sparsity(ps)
	masks = weight_masks(ps)
	for _ in 1:20
		_, (gradient,) = value_and_gradient(p -> cross_entropy_loss(first(model(x, p, st)), labels), ps)
		update!(optimiser, ps, gradient)
		apply_masks!(ps, masks)
	end
	@assert sparsity(ps) == pruned_sparsity >= 0.79 "Still pruned after fine-tuning"
	println("  ✓ Pruned by magnitude and fine-tuned, as sparse as when pruned")
	smaller, sps = structured_prune(model, trained, 0.5)
	@assert parameter_count(smaller) < 0.6 * parameter_count(model) && size(first(smaller(x, sps, st))) == (3, 64)
	middle, mps = factorise(model.layers[2], trained.layer_2, 8)
	@assert size(first(middle(randn(Float32, 32, 4), mps, setup(Xoshiro(0), middle)[2]))) == (32, 4)
	println("  ✓ Neurons removed, a layer factorised")
	teacher = first(model(x, trained, st))
	student = Sequential(Linear(8 => 4, relu), Linear(4 => 3))
	sps, sst = setup(Xoshiro(42), student)
	first_loss = distillation_loss(first(student(x, sps, sst)), teacher, labels)[]
	optimiser = setup(Adam(0.01f0), sps)
	for _ in 1:100
		_, (gradient,) = value_and_gradient(p -> distillation_loss(first(student(x, p, sst)), teacher, labels), sps)
		update!(optimiser, sps, gradient)
	end
	@assert distillation_loss(first(student(x, sps, sst)), teacher, labels)[] < first_loss "The student learns"
	println("  ✓ A student distilled")
	println("🎉 ALL TESTS PASSED! Module 16 is complete.")
end

test_module()
