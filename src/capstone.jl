# Written by scripts/build_course.jl from course/20_capstone.jl: edit that file, not this one.

using LinearAlgebra: BLAS
using TOML

export system_info, BenchmarkReport, benchmark_model, report_metrics, EVENTS, qualifies, standings
export submission, validate_submission, save_submission, load_submission

"""
    system_info()

A dictionary of what ran: the versions of Spinther and Julia, the operating system, the machine, the processor, Julia's
threads and BLAS's.
"""
function system_info()
	return Dict{String, Any}(
		# `BenchmarkResult`'s module is Spinther, wherever this function is defined
		"spinther" => string(pkgversion(parentmodule(BenchmarkResult))),
		"julia" => string(VERSION), "os" => string(Sys.KERNEL), "machine" => Sys.MACHINE,
		"cpu" => first(Sys.cpu_info()).model, "threads" => Threads.nthreads(), "blas_threads" => BLAS.get_num_threads())
end

"""
    BenchmarkReport

A model measured by `benchmark_model`: its `name`, `parameter_count` and `bytes`; `correct`, whether it answered each
test example right; `accuracy` and its 95% `accuracy_interval`; `latency`, the `BenchmarkResult` of one example in
milliseconds; and `throughput`, examples a second in one batch.
"""
struct BenchmarkReport
	name::String
	parameter_count::Int
	bytes::Int
	correct::Vector{Bool}
	accuracy::Float64
	accuracy_interval::Tuple{Float64, Float64}
	latency::BenchmarkResult
	throughput::Float64
end

Base.show(io::IO, r::BenchmarkReport) = print(io, "BenchmarkReport(", r.name, ": ", r.bytes, " bytes, accuracy ",
	round(100r.accuracy; digits = 2), "%, ", round(r.latency.median; sigdigits = 3), " ms for one example)")

"""
    benchmark_model(name, model, ps, st, x, labels; runs = 100, warmup = 5, batch_runs = 10)

Measures `model` on the test set `x` (examples along the last dimension) with its `labels`: each answer, the accuracy
with its interval, the latency of the first example alone over `runs` runs, and the throughput of the whole set, from
the median of `batch_runs` runs.
"""
function benchmark_model(name::AbstractString, model, ps, st, x::AbstractArray, labels::AbstractVector{<:Integer};
		runs::Integer = 100, warmup::Integer = 5, batch_runs::Integer = 10)
	size(x, ndims(x)) == length(labels) || throw(DimensionMismatch(
		"$(size(x, ndims(x))) examples and $(length(labels)) labels"))
	# TODO: Answers, accuracy, one example's latency, a batch's throughput.
	#
	# APPROACH:
	# 1. `logits = first(model(x, ps, st))`; `correct[j]` is whether `argmax` of column `j` is `labels[j]`
	# 2. `proportion_interval(count(correct), length(correct))` of Module 19
	# 3. `one = collect(selectdim(x, ndims(x), 1:1))`: the first example, with its batch dimension of 1;
	#    `benchmark(() -> model(one, ps, st); warmup, runs)`
	# 4. The batch: `benchmark(() -> model(x, ps, st); warmup = 1, runs = batch_runs)`; throughput is
	#    `length(labels) / (its median / 1000)`
	logits = first(model(x, ps, st))
	correct = [argmax(view(logits, :, j)) == labels[j] for j in eachindex(labels)]
	accuracy = proportion_interval(count(correct), length(correct))
	one = collect(selectdim(x, ndims(x), 1:1))
	latency = benchmark(() -> model(one, ps, st); warmup, runs, name = string(name, ", one example"))
	batch = benchmark(() -> model(x, ps, st); warmup = 1, runs = batch_runs)
	throughput = length(labels) / (batch.median / 1000)
	return BenchmarkReport(String(name), parameter_count(model), parameter_bytes(ps), correct, accuracy.estimate,
		(accuracy.low, accuracy.high), latency, throughput)
end

"""
    report_metrics(report)

The report's numbers as a dictionary: `parameter_count`, `bytes`, `accuracy`, `accuracy_interval`, `examples`,
`latency_ms_median`, `latency_ms_mean`, `latency_ms_p90`, `latency_ms_p99`, `latency_runs` and `throughput_per_second`.
"""
function report_metrics(report::BenchmarkReport)
	return Dict{String, Any}("parameter_count" => report.parameter_count, "bytes" => report.bytes,
		"accuracy" => report.accuracy, "accuracy_interval" => collect(report.accuracy_interval),
		"examples" => length(report.correct), "latency_ms_median" => report.latency.median,
		"latency_ms_mean" => report.latency.mean, "latency_ms_p90" => percentile(report.latency, 90),
		"latency_ms_p99" => percentile(report.latency, 99), "latency_runs" => length(report.latency.values),
		"throughput_per_second" => report.throughput)
end

"""
The five events of the capstone: `:latency_sprint`, `:memory_challenge`, `:accuracy_contest`, `:extreme_push` and
`:all_around`.
"""
const EVENTS = (:latency_sprint, :memory_challenge, :accuracy_contest, :extreme_push, :all_around)

"""
    qualifies(report_or_metrics, event)

Whether a model meets `event`'s floor: accuracy ≥ 0.85 for the sprint and the memory challenge, ≥ 0.80 for the extreme
push; latency < 100 ms and bytes < 10,000,000 for the accuracy contest; the all-around has none.
"""
function qualifies(metrics::AbstractDict, event::Symbol)
	event in EVENTS || throw(ArgumentError("unknown event $(event): the events are $(join(EVENTS, ", "))"))
	accuracy, latency, bytes = metrics["accuracy"], metrics["latency_ms_median"], metrics["bytes"]
	(all(isfinite, (accuracy, latency, bytes)) && 0 <= accuracy <= 1 && latency > 0 && bytes > 0) || throw(ArgumentError(
		"measurements that cannot be: accuracy $(accuracy), latency $(latency) ms, $(bytes) bytes"))
	# TODO: The floors of 💡's table.
	event in (:latency_sprint, :memory_challenge) && return accuracy >= 0.85
	event == :accuracy_contest && return latency < 100 && bytes < 10_000_000
	event == :extreme_push && return accuracy >= 0.80
	return true
end

qualifies(report::BenchmarkReport, event::Symbol) = qualifies(report_metrics(report), event)

"""
    standings(reports, event; baseline = first(reports))

The names of the reports eligible for `event`, best first; for `:all_around`, the Pareto frontier of (latency, bytes,
accuracy), in the reports' order.
"""
function standings(reports::AbstractVector{BenchmarkReport}, event::Symbol; baseline::BenchmarkReport = first(reports))
	event in EVENTS || throw(ArgumentError("unknown event $(event): the events are $(join(EVENTS, ", "))"))
	# TODO: The frontier for the all-around; otherwise filter by `qualifies` and sort by the event's measure.
	#
	# HINT: `sort(eligible; by = key)` is stable: equal reports keep their order. For the measures where more is
	# better, sort by their negative
	if event == :all_around
		return pareto_frontier([r.name => (r.latency.median, r.bytes, r.accuracy) for r in reports], (true, true, false))
	end
	eligible = filter(r -> qualifies(r, event), reports)
	key = event == :latency_sprint ? (r -> r.latency.median) :
		event == :memory_challenge ? (r -> r.bytes) :
		event == :accuracy_contest ? (r -> -r.accuracy) :
		(r -> -(baseline.latency.median / r.latency.median) * (baseline.bytes / r.bytes))
	return [r.name for r in sort(eligible; by = key)]
end

"""
    submission(baseline; optimised = nothing, techniques = String[], comparison = nothing)

A dictionary of the baseline report and, if given, the optimised one, with the events each qualifies for and the
improvements; `comparison`, from `compare_timings(baseline, optimised)`, adds the paired speedup and its verdict.
"""
function submission(baseline::BenchmarkReport; optimised::Union{Nothing, BenchmarkReport} = nothing,
		techniques::AbstractVector{<:AbstractString} = String[], comparison = nothing)
	part(report) = Dict{String, Any}("model_name" => report.name, "metrics" => report_metrics(report),
		"events" => [string(event) for event in EVENTS if qualifies(report, event)])
	result = Dict{String, Any}("submission_type" => "capstone_benchmark",
		"timestamp" => Libc.strftime("%Y-%m-%dT%H:%M:%S", time()), "system" => system_info(), "baseline" => part(baseline))
	optimised === nothing && return result
	length(optimised.correct) == length(baseline.correct) || throw(DimensionMismatch(
		"the two models must be tested on the same examples: $(length(baseline.correct)) and $(length(optimised.correct))"))
	# TODO: The optimised part, with its techniques; the improvements of 📐.
	#
	# APPROACH:
	# 1. `result["optimised"] = part(optimised)`, and its `"techniques"`, a `Vector{String}`
	# 2. `test = mcnemar(baseline.correct, optimised.correct)`
	# 3. The improvements: `speedup` (baseline's median latency ÷ the optimised one's), `compression_ratio` (bytes ÷
	#    bytes), `accuracy_delta` (optimised − baseline), `mcnemar` (the verdict as a string) and `disagreements`
	#    (`[test.only_baseline, test.only_candidate]`)
	# 4. With a `comparison`: `paired_speedup`, `paired_interval` (a vector) and `paired_verdict` (a string)
	result["optimised"] = part(optimised)
	result["optimised"]["techniques"] = collect(String, techniques)
	test = mcnemar(baseline.correct, optimised.correct)
	improvements = Dict{String, Any}("speedup" => baseline.latency.median / optimised.latency.median,
		"compression_ratio" => baseline.bytes / optimised.bytes, "accuracy_delta" => optimised.accuracy - baseline.accuracy,
		"mcnemar" => string(test.verdict), "disagreements" => [test.only_baseline, test.only_candidate])
	if comparison !== nothing
		improvements["paired_speedup"] = comparison.speedup
		improvements["paired_interval"] = collect(comparison.interval)
		improvements["paired_verdict"] = string(comparison.verdict)
	end
	result["improvements"] = improvements
	return result
end

"""
    validate_submission(s)

`true` if `s` has every field of a submission, of the right type and with values that can be; otherwise an
`ArgumentError` listing every problem.
"""
function validate_submission(s::AbstractDict)
	problems = String[]
	function need(d, key, T, at)
		haskey(d, key) && d[key] isa T && return true
		push!(problems, string(at, key, haskey(d, key) ? " is a $(typeof(d[key])), not a $(T)" : " is missing"))
		return false
	end
	check(ok, message) = ok || push!(problems, message)
	need(s, "submission_type", AbstractString, "")
	need(s, "timestamp", AbstractString, "")
	if need(s, "system", AbstractDict, "")
		for key in ("spinther", "julia", "os", "cpu")
			need(s["system"], key, AbstractString, "system.")
		end
	end
	# TODO: For the baseline and, if present, the optimised model: `model_name`, `metrics` and its values; then the
	# improvements, required with an optimised model.
	for part in ("baseline", "optimised")
		part == "optimised" && !haskey(s, part) && continue
		need(s, part, AbstractDict, "") || continue
		need(s[part], "model_name", AbstractString, "$(part).")
		need(s[part], "metrics", AbstractDict, "$(part).") || continue
		m, at = s[part]["metrics"], "$(part).metrics."
		need(m, "accuracy", Real, at) && check(0 <= m["accuracy"] <= 1, "$(at)accuracy is not between 0 and 1")
		need(m, "latency_ms_median", Real, at) && check(m["latency_ms_median"] > 0, "$(at)latency_ms_median is not positive")
		need(m, "bytes", Integer, at) && check(m["bytes"] > 0, "$(at)bytes is not positive")
		need(m, "parameter_count", Integer, at)
		need(m, "throughput_per_second", Real, at) && check(m["throughput_per_second"] > 0,
			"$(at)throughput_per_second is not positive")
	end
	if haskey(s, "optimised") && need(s, "improvements", AbstractDict, "")
		for key in ("speedup", "compression_ratio", "accuracy_delta")
			need(s["improvements"], key, Real, "improvements.")
		end
		need(s["improvements"], "mcnemar", AbstractString, "improvements.") && check(
			s["improvements"]["mcnemar"] in ("better", "worse", "unresolved"), "improvements.mcnemar is not a verdict")
	end
	isempty(problems) || throw(ArgumentError("the submission is not valid:\n  " * join(problems, "\n  ")))
	return true
end

"""
    save_submission(path, s)

Validates `s` and writes it to `path` as TOML; returns `path`.
"""
function save_submission(path::AbstractString, s::AbstractDict)
	validate_submission(s)
	open(io -> TOML.print(io, s; sorted = true), path, "w")
	return path
end

"""
    load_submission(path)

The submission written to `path` by `save_submission`, as a dictionary.
"""
load_submission(path::AbstractString) = TOML.parsefile(path)
