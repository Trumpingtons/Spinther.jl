# Written by scripts/build_course.jl from course/20_capstone.jl: edit that file, not this one.

using Random: Xoshiro

function test_unit_benchmark_model()
	println("🧪 Unit Test: Reports...")
	system = system_info()
	@assert system["julia"] == string(VERSION) && system["threads"] >= 1 && !isempty(system["spinther"])
	println("  ✓ The system")
	layer = Linear(3 => 3)
	ps, st = setup(Xoshiro(1), layer)
	ps.weight .= Float32[1 0 0; 0 1 0; 0 0 1]
	ps.bias .= 0
	x = Float32[1 0 0 1; 0 1 0 0; 0 0 1 0]
	report = benchmark_model("identity", layer, ps, st, x, [1, 2, 3, 2]; runs = 20, batch_runs = 3)
	@assert report.name == "identity" && report.parameter_count == 12 && report.bytes == 48
	@assert report.correct == [true, true, true, false] && report.accuracy == 0.75
	@assert report.accuracy_interval == (proportion_interval(3, 4).low, proportion_interval(3, 4).high)
	@assert length(report.latency.values) == 20 && report.latency.median > 0 && report.throughput > 0
	@assert try benchmark_model("bad", layer, ps, st, x, [1, 2]); false catch e; e isa DimensionMismatch end
	println("  ✓ A report of known answers")
	metrics = report_metrics(report)
	@assert metrics["bytes"] == 48 && metrics["accuracy"] == 0.75 && metrics["examples"] == 4 && metrics["latency_runs"] == 20
	@assert metrics["latency_ms_median"] == report.latency.median && metrics["latency_ms_p99"] >= metrics["latency_ms_p90"]
	println("  ✓ Its metrics")
	println("✅ Reports work correctly!")
end

test_unit_benchmark_model()

function test_unit_events()
	println("🧪 Unit Test: The Events...")
	metrics(; accuracy = 0.9, latency = 1.0, bytes = 1000) = Dict{String, Any}("accuracy" => accuracy,
		"latency_ms_median" => latency, "bytes" => bytes)
	for event in (:latency_sprint, :memory_challenge)
		@assert qualifies(metrics(accuracy = 0.85), event) && !qualifies(metrics(accuracy = 0.8499), event)
	end
	@assert qualifies(metrics(accuracy = 0.80), :extreme_push) && !qualifies(metrics(accuracy = 0.79), :extreme_push)
	@assert qualifies(metrics(accuracy = 0.1, latency = 99.99, bytes = 9_999_999), :accuracy_contest)
	@assert !qualifies(metrics(latency = 100.0), :accuracy_contest) && !qualifies(metrics(bytes = 10_000_000), :accuracy_contest)
	@assert qualifies(metrics(accuracy = 0.0), :all_around)
	for bad in (metrics(accuracy = 1.5), metrics(accuracy = NaN), metrics(latency = 0.0), metrics(bytes = -1))
		@assert try qualifies(bad, :latency_sprint); false catch e; e isa ArgumentError end
	end
	@assert try qualifies(metrics(), :marathon); false catch e; e isa ArgumentError end
	@assert try qualifies(Dict{String, Any}("accuracy" => 0.9), :latency_sprint); false catch e; e isa KeyError end
	println("  ✓ The floors")
	report(name, latency, bytes, accuracy) = BenchmarkReport(name, bytes ÷ 4, bytes, Bool[], accuracy, (accuracy, accuracy),
		BenchmarkResult(name, [latency]), 1.0)
	reports = [report("base", 10.0, 4000, 0.92), report("fast", 2.0, 4000, 0.91), report("tiny", 5.0, 1000, 0.88),
		report("constant", 0.1, 4, 0.10)]
	@assert standings(reports, :latency_sprint) == ["fast", "tiny", "base"] "The constant model is not eligible"
	@assert standings(reports, :memory_challenge) == ["tiny", "base", "fast"]
	@assert standings(reports, :accuracy_contest) == ["base", "fast", "tiny", "constant"]
	@assert standings(reports, :extreme_push) == ["tiny", "fast", "base"] "2 × 4 for tiny against 5 × 1 for fast"
	@assert standings(reports, :all_around) == ["base", "fast", "tiny", "constant"]
	println("  ✓ The standings")
	println("✅ The events work correctly!")
end

test_unit_events()

function test_unit_submission()
	println("🧪 Unit Test: The Submission...")
	answers = vcat(trues(90), falses(10))
	worse = vcat(trues(80), falses(20))
	baseline = BenchmarkReport("base", 1000, 4000, answers, 0.90, (0.84, 0.96), BenchmarkResult("b", [8.0, 8.0]), 500.0)
	optimised = BenchmarkReport("small", 1000, 2000, worse, 0.80, (0.72, 0.88), BenchmarkResult("s", [2.0, 2.0]), 2000.0)
	s = submission(baseline; optimised, techniques = ["pruning"])
	@assert s["improvements"]["speedup"] == 4 && s["improvements"]["compression_ratio"] == 2
	@assert s["improvements"]["accuracy_delta"] ≈ -0.1 && s["improvements"]["mcnemar"] == "worse"
	@assert s["improvements"]["disagreements"] == [10, 0] && s["optimised"]["techniques"] == ["pruning"]
	@assert s["baseline"]["events"] == ["latency_sprint", "memory_challenge", "accuracy_contest", "extreme_push", "all_around"]
	@assert s["optimised"]["events"] == ["accuracy_contest", "extreme_push", "all_around"]
	@assert !haskey(submission(baseline), "improvements") && validate_submission(submission(baseline))
	paired = submission(baseline; optimised, comparison = (; speedup = 3.9, interval = (3.5, 4.3), verdict = :faster))
	@assert paired["improvements"]["paired_interval"] == [3.5, 4.3] && paired["improvements"]["paired_verdict"] == "faster"
	@assert try submission(baseline; optimised = BenchmarkReport("other", 1, 4, [true], 1.0, (1.0, 1.0),
		BenchmarkResult("o", [1.0]), 1.0)); false catch e; e isa DimensionMismatch end
	println("  ✓ The improvements and the events")
	@assert validate_submission(s)
	broken = deepcopy(s)
	broken["baseline"]["metrics"]["accuracy"] = 1.5
	delete!(broken["improvements"], "speedup")
	message = try validate_submission(broken); "" catch e; e.msg end
	@assert occursin("baseline.metrics.accuracy is not between 0 and 1", message)
	@assert occursin("improvements.speedup is missing", message) "Every problem is listed"
	@assert try validate_submission(Dict{String, Any}()); false catch e; e isa ArgumentError end
	println("  ✓ The schema")
	path = save_submission(joinpath(mktempdir(), "submission.toml"), s)
	@assert load_submission(path) == s "The file read back as written"
	@assert try save_submission(joinpath(mktempdir(), "broken.toml"), broken); false catch e; e isa ArgumentError end
	println("  ✓ Written and read back")
	println("✅ The submission works correctly!")
end

test_unit_submission()

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_benchmark_model()
	test_unit_events()
	test_unit_submission()
	println("Running integration scenarios...")
	centres = randn(Xoshiro(200), Float32, 16, 4)
	function clouds(rng, n)
		labels = rand(rng, 1:4, n)
		return centres[:, labels] .+ randn(rng, Float32, 16, n), labels
	end
	model = Sequential(Linear(16 => 64, relu), Linear(64 => 4))
	ps, st = setup(Xoshiro(201), model)
	optimiser = setup(Adam(0.01f0), ps)
	rng = Xoshiro(202)
	for _ in 1:150
		x, labels = clouds(rng, 64)
		_, (gradient,) = value_and_gradient(p -> cross_entropy_loss(first(model(x, p, st)), labels), ps)
		update!(optimiser, ps, gradient)
	end
	small, small_ps = structured_prune(model, ps, 0.5)
	fast = accelerate(small)
	x, labels = clouds(Xoshiro(203), 1000)
	baseline = benchmark_model("model", model, ps, st, x, labels; runs = 30)
	candidate = benchmark_model("pruned, accelerated", fast, small_ps, st, x, labels; runs = 30)
	@assert baseline.accuracy > 0.9 && candidate.bytes < baseline.bytes
	@assert qualifies(baseline, :latency_sprint) && "model" in standings([baseline, candidate], :accuracy_contest)
	@assert first(standings([baseline, candidate], :memory_challenge)) == "pruned, accelerated" ||
		!qualifies(candidate, :memory_challenge)
	println("  ✓ Two models measured and ranked")
	one = x[:, 1:1]
	comparison = compare_timings(() -> model(one, ps, st), () -> fast(one, small_ps, st); pairs = 10, inner = 20,
		rng = Xoshiro(204))
	s = submission(baseline; optimised = candidate, techniques = ["pruning", "acceleration"], comparison)
	@assert validate_submission(s) && s["improvements"]["compression_ratio"] > 1.5
	@assert s["improvements"]["mcnemar"] in ("better", "worse", "unresolved")
	path = save_submission(joinpath(mktempdir(), "capstone.toml"), s)
	@assert load_submission(path) == s && validate_submission(load_submission(path))
	println("  ✓ Submitted, written, read back and checked")
	println("🎉 ALL TESTS PASSED! Module 20 is complete.")
end

test_module()
