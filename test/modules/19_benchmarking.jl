# Written by scripts/build_course.jl from course/19_benchmarking.jl: edit that file, not this one.

using Random: Xoshiro

function test_unit_benchmark_result()
	println("🧪 Unit Test: Results and Their Intervals...")
	@assert t_critical_95(1) == 12.706 && t_critical_95(9) == 2.262 && t_critical_95(19) == 2.093
	@assert 2.0 < t_critical_95(31) < t_critical_95(30) "Past the table, below its last value"
	@assert abs(t_critical_95(100_000) - 1.96) < 1e-4 "The normal limit"
	@assert try t_critical_95(0); false catch e; e isa ArgumentError end
	println("  ✓ Critical values")
	@assert percentile([1, 1, 1, 1, 50], 99) ≈ 48.04
	@assert percentile([3, 1, 2], 50) == 2 && percentile([1, 2, 3, 4], 50) == 2.5
	@assert percentile([5, 9], 0) == 5 && percentile([5, 9], 100) == 9 && percentile([7], 90) == 7
	@assert try percentile(Int[], 50); false catch e; e isa ArgumentError end
	println("  ✓ Percentiles")
	result = BenchmarkResult("test", [2, 4, 4, 4, 5, 5, 7, 9])
	@assert result.mean == 5 && result.std ≈ sqrt(32 / 7) && result.median == 4.5
	@assert result.minimum == 2 && result.maximum == 9 && result.unit == "ms"
	margin = 2.365 * sqrt(32 / 7) / sqrt(8)
	@assert result.interval[1] ≈ 5 - margin && result.interval[2] ≈ 5 + margin
	@assert percentile(result, 100) == 9
	one = BenchmarkResult("one", [3.0]; unit = "s")
	@assert one.interval === nothing && one.std == 0 && one.unit == "s"
	@assert try BenchmarkResult("none", Float64[]); false catch e; e isa ArgumentError end
	println("  ✓ A result's statistics and interval")
	println("✅ Results and their intervals work correctly!")
end

test_unit_benchmark_result()

function test_unit_compare_timings()
	println("🧪 Unit Test: The Harness and Paired Comparisons...")
	calls = Ref(0)
	result = benchmark(() -> (calls[] += 1); warmup = 2, runs = 30, inner = 4, name = "count")
	@assert length(result.values) == 30 && calls[] == 2 + 30 * 4 && result.name == "count"
	@assert all(>=(0), result.values) && result.interval !== nothing
	@assert try benchmark(() -> nothing; runs = 0); false catch e; e isa ArgumentError end
	println("  ✓ The harness")
	short, long = rand(Xoshiro(1), Float32, 200), rand(Xoshiro(2), Float32, 200_000)
	sum_short() = sum(short)
	sum_long() = sum(long)
	faster = compare_timings(sum_long, sum_short; pairs = 10, inner = 20, rng = Xoshiro(3))
	@assert faster.verdict == :faster && faster.speedup > 10 && faster.interval[1] > 1
	@assert length(faster.baseline.values) == length(faster.candidate.values) == 10
	slower = compare_timings(sum_short, sum_long; pairs = 10, inner = 20, rng = Xoshiro(4))
	@assert slower.verdict == :slower && slower.speedup < 0.1 && slower.interval[2] < 1
	@assert try compare_timings(sum_short, sum_long; pairs = 1); false catch e; e isa ArgumentError end
	println("  ✓ Comparisons in both directions")
	println("✅ The harness and paired comparisons work correctly!")
end

test_unit_compare_timings()

function test_unit_decisions()
	println("🧪 Unit Test: Accuracy, McNemar and the Frontier...")
	accuracy = proportion_interval(950, 1000)
	@assert accuracy.estimate == 0.95 && accuracy.high - 0.95 ≈ 1.96 * sqrt(0.95 * 0.05 / 1000)
	@assert round(accuracy.high - accuracy.low; digits = 4) == 0.027
	@assert proportion_interval(10, 10).high == 1 && proportion_interval(0, 10).low == 0
	@assert try proportion_interval(11, 10); false catch e; e isa ArgumentError end
	println("  ✓ The interval of an accuracy")
	answers(both_right, only_baseline, only_candidate, both_wrong) = (
		vcat(trues(both_right), trues(only_baseline), falses(only_candidate), falses(both_wrong)),
		vcat(trues(both_right), falses(only_baseline), trues(only_candidate), falses(both_wrong)))
	test = mcnemar(answers(940, 10, 0, 50)...)
	@assert test.only_baseline == 10 && test.only_candidate == 0 && test.chi_squared == 10 && test.verdict == :worse
	@assert mcnemar(answers(932, 18, 8, 42)...).verdict == :worse "χ² = 100/26 = 3.846"
	@assert mcnemar(answers(931, 19, 9, 41)...).verdict == :unresolved "χ² = 100/28 = 3.57"
	@assert mcnemar(answers(900, 0, 12, 88)...).verdict == :better
	@assert mcnemar(trues(5), trues(5)).chi_squared == 0
	@assert try mcnemar(trues(3), trues(4)); false catch e; e isa DimensionMismatch end
	println("  ✓ McNemar's test, the textbook's cases")
	@assert pareto_frontier(["a" => (5.0, 0.80), "b" => (40.0, 0.94), "c" => (40.0, 0.70)], (true, false)) == ["a", "b"]
	@assert pareto_frontier(["x" => (1, 1), "y" => (1, 1)], (true, true)) == ["x", "y"] "Equal points both stay"
	@assert pareto_frontier(["Quantised" => (0.25, 2.0, 0.95), "Pruned" => (0.30, 1.5, 0.98),
		"Distilled" => (0.60, 1.8, 0.92)], (true, false, false)) == ["Quantised", "Pruned"]
	@assert try pareto_frontier(["a" => (1, 2)], (true,)); false catch e; e isa ArgumentError end
	println("  ✓ The frontier")
	println("✅ Accuracy, McNemar and the frontier work correctly!")
end

test_unit_decisions()

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_benchmark_result()
	test_unit_compare_timings()
	test_unit_decisions()
	println("Running integration scenarios...")
	centres = randn(Xoshiro(200), Float32, 16, 5)
	function clouds(rng, n)
		labels = rand(rng, 1:5, n)
		return centres[:, labels] .+ 1.2f0 .* randn(rng, Float32, 16, n), labels
	end
	function trained(model, steps, seed)
		ps, st = setup(Xoshiro(seed), model)
		optimiser = setup(Adam(0.01f0), ps)
		rng = Xoshiro(seed + 1)
		for _ in 1:steps
			x, labels = clouds(rng, 64)
			_, (gradient,) = value_and_gradient(p -> cross_entropy_loss(first(model(x, p, st)), labels), ps)
			update!(optimiser, ps, gradient)
		end
		return ps, st
	end
	large = Sequential(Linear(16 => 256, relu), Linear(256 => 256, relu), Linear(256 => 5))
	small = Sequential(Linear(16 => 5))
	large_ps, large_st = trained(large, 200, 201)
	small_ps, small_st = trained(small, 3, 203)
	x, labels = clouds(Xoshiro(205), 2000)
	answers(model, ps, st) = (logits = first(model(x, ps, st)); [argmax(logits[:, j]) == labels[j] for j in 1:2000])
	large_right, small_right = answers(large, large_ps, large_st), answers(small, small_ps, small_st)
	large_accuracy = proportion_interval(count(large_right), 2000)
	small_accuracy = proportion_interval(count(small_right), 2000)
	@assert large_accuracy.low > small_accuracy.high "The trained model's interval above the untrained one's"
	@assert mcnemar(large_right, small_right).verdict == :worse
	@assert mcnemar(small_right, large_right).verdict == :better
	println("  ✓ Accuracies, their intervals, and McNemar's verdict")
	speed = compare_timings(() -> large(x, large_ps, large_st), () -> small(x, small_ps, small_st); pairs = 6,
		rng = Xoshiro(206))
	@assert speed.verdict == :faster && speed.speedup > 5
	points = ["large" => (speed.baseline.median, large_accuracy.estimate),
		"small" => (speed.candidate.median, small_accuracy.estimate)]
	@assert pareto_frontier(points, (true, false)) == ["large", "small"]
	@assert pareto_frontier(push!(copy(points), "worse" => (speed.baseline.median * 2, 0.0)), (true, false)) ==
		["large", "small"]
	println("  ✓ The speedup, and the frontier")
	println("🎉 ALL TESTS PASSED! Module 19 is complete.")
end

test_module()
