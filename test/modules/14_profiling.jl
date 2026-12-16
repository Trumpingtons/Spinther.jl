# Written by scripts/build_course.jl from course/14_profiling.jl: edit that file, not this one.

using Random: Xoshiro

function test_unit_count_flops()
	println("🧪 Unit Test: Counting Operations...")
	@assert count_flops(Linear(784 => 256), (784, 32)) == (; flops = 2 * 784 * 256 * 32, size = (256, 32))
	@assert count_flops(Linear(784 => 256), (784,)) == (; flops = 2 * 784 * 256, size = (256,)) "One column"
	@assert count_flops(Linear(64 => 10), (64, 5, 3)).flops == 2 * 64 * 10 * 15 "Every column of (in, T, B)"
	println("  ✓ Linear")
	@assert count_flops(Conv2d((3, 3), 3 => 16; padding = 1), (32, 32, 3, 8)) ==
		(; flops = 2 * 32 * 32 * 3 * 9 * 16 * 8, size = (32, 32, 16, 8))
	@assert count_flops(Conv2d((3, 3), 3 => 16; stride = 2), (32, 32, 3, 1)).size == (15, 15, 16, 1) "No padding, stride 2"
	println("  ✓ Conv2d")
	cnn = count_flops(simple_cnn(), (32, 32, 3, 1))
	@assert cnn.size == (10, 1)
	@assert cnn.flops == 2 * 32 * 32 * 27 * 16 + 2 * 16 * 16 * 144 * 32 + 2 * 2048 * 10 == 3_284_992 "Two convolutions, a Linear"
	@assert count_flops(simple_cnn(), (32, 32, 3, 4)).flops == 4 * cnn.flops "In proportion to the batch"
	println("  ✓ Sequential: simple_cnn, 3,284,992 for an image")
	@assert count_flops(MultiHeadAttention(64; heads = 8), (64, 10, 2)).flops == 8 * 64^2 * 20 + 4 * 100 * 64 * 2
	@assert count_flops(TransformerBlock(64; heads = 4), (64, 10, 2)).flops == 24 * 64^2 * 20 + 4 * 100 * 64 * 2
	gpt = GPT(100 => 32; layers = 2, heads = 4, max_length = 16)
	@assert count_flops(gpt, (16, 3)) == (; flops = 2 * (24 * 32^2 * 48 + 4 * 256 * 32 * 3) + 2 * 32 * 100 * 48,
		size = (100, 16, 3))
	println("  ✓ Attention, blocks, GPT")
	println("✅ Counting operations works correctly!")
end

test_unit_count_flops()

function test_unit_arithmetic_intensity()
	println("🧪 Unit Test: Arithmetic Intensity...")
	n = 1000
	one_column = arithmetic_intensity(2n^2, 4n^2; ridge = 9.6)
	@assert one_column == (; intensity = 0.5, ridge = 9.6, bound = :memory)
	@assert arithmetic_intensity(2n^2 * 32, 4n^2; ridge = 9.6).bound == :compute "32 columns: 16 FLOP/byte"
	@assert arithmetic_intensity(96, 10; ridge = 9.6).bound == :compute "At the ridge"
	@assert try arithmetic_intensity(1, 0; ridge = 1); false catch e; e isa ArgumentError end
	println("✅ Arithmetic intensity works correctly!")
end

test_unit_arithmetic_intensity()

function test_unit_measurements()
	println("🧪 Unit Test: Time and Memory...")
	calls = Ref(0)
	work() = (calls[] += 1; sum(sqrt, 1:10_000))
	latency = measure_latency(work; warmup = 5, iterations = 10)
	@assert calls[] == 15 "5 warm-ups and 10 timed calls"
	@assert 0 <= latency.minimum <= latency.median <= latency.maximum
	@assert try measure_latency(work; iterations = 0); false catch e; e isa ArgumentError end
	println("  ✓ Latency: warm-ups, runs, and their order")
	ps, _ = setup(Xoshiro(1), Linear(10 => 4))
	@assert parameter_bytes(ps) == 4 * 44 == 176
	@assert measure_allocations(() -> zeros(Float32, 1000)) >= 4000 "An array of 1,000 Float32"
	@assert measure_allocations(() -> 1 + 1) == 0
	println("  ✓ Parameter bytes and allocations")
	@assert training_memory(1_000_000) == (; weights = 4_000_000, gradients = 4_000_000, optimiser = 8_000_000,
		total = 16_000_000)
	@assert training_memory(1_000; optimiser = :sgd).total == 8_000
	@assert training_memory(1_000; optimiser = :momentum).optimiser == 4_000
	@assert try training_memory(1; optimiser = :lion); false catch e; e isa ArgumentError end
	println("  ✓ The memory of training")
	println("✅ Time and memory work correctly!")
end

test_unit_measurements()

function test_unit_profile()
	println("🧪 Unit Test: A Profile...")
	layer = Linear(256 => 128)
	ps, st = setup(Xoshiro(2), layer)
	x = randn(Xoshiro(3), Float32, 256, 16)
	p = profile(layer, ps, st, x)
	@assert p.parameters == 256 * 128 + 128 && p.parameter_bytes == 4p.parameters
	@assert p.flops == 2 * 256 * 128 * 16
	@assert p.gflops_per_second ≈ p.flops / (p.latency_ms / 1000) / 1e9
	@assert p.allocated_bytes >= 4 * 128 * 16 "At least the output"
	println("  ✓ A profile of a Linear layer")
	t = profile_training(layer, ps, st, x, y -> sum_along(y); iterations = 5)
	@assert t.forward_ms > 0 && t.training_ms > 0
	@assert t.memory_ratio > 1 "A backward pass allocates more than the forward alone"
	println("  ✓ A training profile")
	w = weight_distribution((; a = Float32.(1:50), b = (; c = -Float32.(51:100))))
	@assert w.count == 100 && w.percentiles[10] == 10 && w.percentiles[50] == 50 && w.percentiles[90] == 90
	println("  ✓ The distribution of the weights")
	println("✅ A profile works correctly!")
end

test_unit_profile()

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_count_flops()
	test_unit_arithmetic_intensity()
	test_unit_measurements()
	test_unit_profile()
	println("Running integration scenarios...")
	gpt = GPT(64 => 32; layers = 2, heads = 4, max_length = 16)
	cases = ((Sequential(Linear(64 => 128, relu), Linear(128 => 10)), randn(Xoshiro(60), Float32, 64, 8),
			2 * (64 * 128 + 128 * 10) * 8),
		(simple_cnn(), randn(Xoshiro(61), Float32, 32, 32, 3, 2), 2 * 3_284_992),
		(gpt, rand(Xoshiro(62), 1:64, 16, 2), count_flops(gpt, (16, 2)).flops))
	for (model, x, flops) in cases
		ps, st = setup(Xoshiro(63), model)
		p = profile(model, ps, st, x; iterations = 5)
		@assert p.flops == flops && p.parameters == parameter_count(model) && p.parameter_bytes == 4p.parameters
		@assert isfinite(p.gflops_per_second) && p.gflops_per_second > 0 && p.allocated_bytes > 0
	end
	println("  ✓ A chain of Linear layers, simple_cnn and GPT profiled")
	@assert training_memory(parameter_count(gpt)).total == 16 * parameter_count(gpt)
	println("  ✓ The memory of training the language model with Adam: 16 bytes a parameter")
	println("🎉 ALL TESTS PASSED! Module 14 is complete.")
end

test_module()
