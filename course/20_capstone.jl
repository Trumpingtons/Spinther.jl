# Module 20 of Spinther: Capstone.
# The source of notebooks/20_capstone.ipynb, src/capstone.jl and test/modules/20_capstone.jl, written from it by
# scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 20: Capstone

Welcome to Module 20, the last! Over nineteen modules you built a framework: tensors, layers, automatic
differentiation, training, convolutions, attention, transformers; then the instruments to measure it and the
optimisations to make it smaller and faster. A framework is half the work. The other half is a result someone else can
check: a model measured on every count that matters, compared with its baseline by tests that say how sure they are,
and written down with the machine and the software it ran on.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 20: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: Modules 01 to 19: a framework, its optimisations, and the instruments of Modules 14 and 19.
**You'll Build**: `system_info`, `BenchmarkReport` with `benchmark_model` and `report_metrics`, the events of the
capstone with `qualifies` and `standings`, and the submission: `submission`, `validate_submission`,
`save_submission` and `load_submission`.
**You'll Enable**: Results that say what was measured, on what, how sure, and against what.

**Connection Map**:
```
Modules 01–13: a model → Modules 14–18: optimised → Module 19: measured → Capstone (20): reported, ranked, written down
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Measure a model on every count at once: parameters, bytes, accuracy with its interval, latency for one example
   with its tail, and throughput for a batch
2. Apply rules of eligibility separately from the measurements, and rank models in events that each value one thing
3. Write a result as a file that records the machine and the software, check it against its schema, and read it back
4. Train, optimise, measure and choose among variants of a model, with Module 19's tests deciding what is real
5. Recognise the traps of measurement: compilation, the data in the timing, and one example confused with a batch
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/20_capstone.ipynb`.
**Building Side:** The same code is in the package, in `src/capstone.jl`.

```julia
using Spinther   # benchmark_model, standings, submission, save_submission, and Modules 01 to 19
```

**Why this matters:**
- **Learning:** every module so far measured one thing; a deployment decides on all of them together, and needs to
  know which differences are real
- **Building:** `benchmark_model` takes any model, its parameters and states, and a labelled test set; `submission`
  writes the baseline and an optimised model side by side, with Module 19's verdicts, as a TOML file
- **Comparison:** TinyTorch writes its submission as JSON, from a `BenchmarkReport` class; Spinther writes TOML, which
  Julia reads and writes with its standard library, and keeps each example's answer in the report, so that McNemar's
  test compares two reports
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: All of Modules 01 to 19; above all 14 (Profiling), 15 to 17 (the optimisations) and 19
(Benchmarking).

**External Dependencies**: Julia's standard libraries `Random`, `LinearAlgebra` (for the number of BLAS threads) and
`TOML`.

**Spinther Dependencies**: `Linear`, `Sequential`, `setup`, `parameter_count` and the activations; `cross_entropy_loss`,
`value_and_gradient`, `Adam` and `update!` to train; `parameter_bytes` of Module 14; `quantise_model`,
`structured_prune` and `accelerate` of Modules 15 to 17; `BenchmarkResult`, `benchmark`, `percentile`,
`compare_timings`, `proportion_interval`, `mcnemar` and `pareto_frontier` of Module 19. All from the package.

**Dependency Flow**:
```
model, ps, st, test set ──→ benchmark_model ──→ BenchmarkReport: bytes, answers, accuracy, latency, throughput
reports ──→ qualifies, standings: the events' rules and rankings
baseline, optimised (+ compare_timings) ──→ submission ──→ validate_submission ──→ save_submission (TOML) ──→ load_submission
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **12.2.5 Specifications and run rules** (p. 694): what a benchmark fixes so that its results can be compared.
- **12.6.2 Inference metrics** (p. 719): latency, its percentiles and throughput, and what each one serves.
- **12.8.2 Reproducibility** (p. 735): what a result must record for someone else to obtain it again.
- **13.5 Queuing Theory** (p. 778): Little's law, and the trade between waiting for a batch and serving at once.
- **16.1 The System Is the Model** (p. 947): the book's closing view: a model is the whole system around it.
=#

# %% [markdown]
#=
Your code uses earlier modules' functions; it imports them from the package, so that this module works whether or not
you finished those.
=#

# %%
using Spinther: Linear, Sequential, setup, relu, parameter_count, cross_entropy_loss, value_and_gradient, Adam, update!
using Spinther: parameter_bytes, quantise_model, structured_prune, accelerate
using Spinther: BenchmarkResult, benchmark, percentile, compare_timings, proportion_interval, mcnemar, pareto_frontier
using Random
using Random: AbstractRNG

# %% export
using LinearAlgebra: BLAS
using TOML

export system_info, BenchmarkReport, benchmark_model, report_metrics, EVENTS, qualifies, standings
export submission, validate_submission, save_submission, load_submission

# %% [markdown]
#=
## 💡 Introduction: A Result Someone Else Can Check

Many published results cannot be obtained again, and the reasons are few: the machine and the software are not
recorded; the metrics are measured differently; the best run is shown and the others not; the comparisons that failed
are left out. A benchmark guards against each:

| Rule | What it fixes | In this module |
|:---|:---|:---|
| Record the system | which machine, which software | `system_info`: Julia, Spinther, the processor, the threads |
| Measure every count | a gain on one count paid for on another | `benchmark_model`: bytes, accuracy, latency, throughput together |
| Report the spread | a best run passed off as typical | the accuracy's interval, the latency's median and tail |
| Compare with tests | a difference within the noise | McNemar's test, and the paired timings of Module 19 |
| A fixed format | results that cannot be compared | `submission`, checked by `validate_submission` |

### The Events

TinyTorch's course calls this capstone the Torch Olympics. One number cannot rank models, because latency, bytes and
accuracy pull against each other; so there are five events, and each has a floor of eligibility, without which the
fastest model would be one that returns a constant:

| Event | What it ranks | Eligible if |
|:---|:---|:---|
| Latency Sprint (`:latency_sprint`) | the lowest median latency for one example | accuracy ≥ 85% |
| Memory Challenge (`:memory_challenge`) | the fewest bytes of parameters | accuracy ≥ 85% |
| Accuracy Contest (`:accuracy_contest`) | the highest accuracy | latency < 100 ms and bytes < 10 MB |
| Extreme Push (`:extreme_push`) | the largest speedup × compression against the baseline | accuracy ≥ 80% |
| All-Around (`:all_around`) | no ranking: the Pareto frontier of Module 19 | always |

These are the course's rules, not MLPerf's. A model can be measured perfectly and qualify for nothing: eligibility is
a rule applied to measurements, and never changes them.
=#

# %% [markdown]
#=
## 📐 Foundations

### Latency and Throughput

**Latency** is the time to answer one request: one example, alone. **Throughput** is the examples answered a second,
here measured on the whole test set as one batch: $B / T_B$. They are two measurements, not one number and its
inverse. A batch costs less for each example, since each weight is read once for all of them; but every example in it
waits for the batch. **Little's law** relates the three over time: the requests in the system $L$, their rate of
arrival $\lambda$ and the time each spends $W$,
$$L = \lambda W$$
A server answering one request at a time, each in $W$, sustains at most $\lambda = 1/W$; to serve more it must answer
several at once, and they wait for each other.

### What a Report Records

| Field | What it says |
|:---|:---|
| `parameter_count`, `bytes` | the size of the model, as stored |
| `accuracy`, `accuracy_interval`, `examples` | how often it is right, how sure, and on how many examples |
| `latency_ms_median`, `latency_ms_mean`, `latency_ms_p90`, `latency_ms_p99`, `latency_runs` | one example's latency: its typical value and its tail |
| `throughput_per_second` | examples a second in one batch |

The report also keeps each example's answer, right or wrong, for McNemar's test; the file keeps the counts.

### The Submission

```toml
submission_type = "capstone_benchmark"
timestamp = "2026-12-16T10:30:00"

[system]        # spinther, julia, os, machine, cpu, threads, blas_threads
[baseline]      # model_name, events it qualifies for
[baseline.metrics]
[optimised]     # model_name, techniques, events
[optimised.metrics]
[improvements]  # speedup, compression_ratio, accuracy_delta, mcnemar, disagreements,
                # and, with a paired comparison, paired_speedup, paired_interval, paired_verdict
```

A speedup below 1 is a regression, and is written as one: a submission records what was measured, not what was
hoped.
=#

# %% [markdown]
#=
## 🏗️ Implementation: Reports

`system_info()` describes the machine and the software. `benchmark_model(name, model, ps, st, x, labels)` measures a
model: its answers on the test set and their accuracy, the latency of one example (the first of `x`) over `runs` runs,
and the throughput of the whole set. `report_metrics(report)` is a report as a dictionary of numbers, the form a
file keeps.
=#

# %% export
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
	# BEGIN SOLUTION
	logits = first(model(x, ps, st))
	correct = [argmax(view(logits, :, j)) == labels[j] for j in eachindex(labels)]
	accuracy = proportion_interval(count(correct), length(correct))
	one = collect(selectdim(x, ndims(x), 1:1))
	latency = benchmark(() -> model(one, ps, st); warmup, runs, name = string(name, ", one example"))
	batch = benchmark(() -> model(x, ps, st); warmup = 1, runs = batch_runs)
	throughput = length(labels) / (batch.median / 1000)
	return BenchmarkReport(String(name), parameter_count(model), parameter_bytes(ps), correct, accuracy.estimate,
		(accuracy.low, accuracy.high), latency, throughput)
	# END SOLUTION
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

# %% [markdown]
#=
### 🧪 Unit Test: Reports

**What we're testing**: a report of a layer whose answers are known: the identity on one-hot inputs, with one label in
four wrong; the system's description; and the report's dictionary
**Why it matters**: every event and every submission is computed from these numbers
**Expected**: 12 parameters, 48 bytes, accuracy 75% from answers `[1, 1, 1, 0]`, 20 runs of latency, a positive
throughput
=#

# %% test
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

# %% [markdown]
#=
## 🏗️ Implementation: The Events

`EVENTS` names the five events. `qualifies(report, event)` applies an event's floor; it takes a report or its metrics,
and throws for an unknown event or a measurement that cannot be (an accuracy above 1, a latency of 0). `standings(reports,
event)` ranks the eligible reports by the event's measure, best first; the Extreme Push measures speedup times
compression against `baseline`, the first report unless given; the All-Around returns the Pareto frontier of time,
bytes and accuracy, unranked.
=#

# %% export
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
	# BEGIN SOLUTION
	event in (:latency_sprint, :memory_challenge) && return accuracy >= 0.85
	event == :accuracy_contest && return latency < 100 && bytes < 10_000_000
	event == :extreme_push && return accuracy >= 0.80
	return true
	# END SOLUTION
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
	# BEGIN SOLUTION
	if event == :all_around
		return pareto_frontier([r.name => (r.latency.median, r.bytes, r.accuracy) for r in reports], (true, true, false))
	end
	eligible = filter(r -> qualifies(r, event), reports)
	key = event == :latency_sprint ? (r -> r.latency.median) :
		event == :memory_challenge ? (r -> r.bytes) :
		event == :accuracy_contest ? (r -> -r.accuracy) :
		(r -> -(baseline.latency.median / r.latency.median) * (baseline.bytes / r.bytes))
	return [r.name for r in sort(eligible; by = key)]
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: The Events

**What we're testing**: each floor at its boundary, the errors, and the standings of four reports made by hand
**Why it matters**: a floor wrong by one comparison lets a model that answers a constant win the sprint
**Expected**: 0.85 qualifies and 0.8499 does not; 100 ms and 10 MB are not below their limits; the sprint ranks by
latency among the accurate models only
=#

# %% test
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

# %% [markdown]
#=
## 🏗️ Implementation: The Submission

`submission(baseline; optimised, techniques, comparison)` puts a baseline report, and optionally an optimised one, in
the form of 📐: their metrics, the events each qualifies for, and the improvements: the speedup of the medians, the
compression of the bytes, the change of accuracy and McNemar's verdict on the two reports' answers; with
`comparison`, the result of Module 19's `compare_timings`, also the paired speedup, its interval and its verdict.
`validate_submission` checks the fields and their types and values, and throws listing every problem.
`save_submission(path, s)` validates and writes TOML; `load_submission(path)` reads it back.
=#

# %% export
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
	# BEGIN SOLUTION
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
	# END SOLUTION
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
	# BEGIN SOLUTION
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
	# END SOLUTION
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

# %% [markdown]
#=
### 🧪 Unit Test: The Submission

**What we're testing**: the improvements of two reports made by hand, the events each qualifies for, the checks of the
schema, and a file written and read back
**Why it matters**: a submission is the result as others will see it; a field missing, or a number of the wrong kind,
and it cannot be compared
**Expected**: a speedup of 4, a compression of 2, an accuracy 1 point lower, McNemar's `"worse"` for 10 more errors and
no other disagreement; the file read back equal to the dictionary written
=#

# %% test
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

# %% [markdown]
#=
## 🔧 Integration: Train, Optimise, Measure, Choose

The whole course on one model. The classifier of Modules 15 and 16, trained by Modules 03 to 08; five variants by
Modules 15 to 17; each measured by `benchmark_model` on the same 2,000 points; then each event's standings.
=#

# %%
function make_clouds(rng, n; classes = 10, dimensions = 32, spread = 1.6f0)
	centres = randn(Xoshiro(100), Float32, dimensions, classes)
	labels = rand(rng, 1:classes, n)
	return centres[:, labels] .+ spread .* randn(rng, Float32, dimensions, n), labels
end

function train_classifier!(model, ps, st; steps = 300, seed = 102)
	optimiser = setup(Adam(0.003f0), ps)
	rng = Xoshiro(seed)
	for _ in 1:steps
		x, labels = make_clouds(rng, 64)
		_, (gradient,) = value_and_gradient(p -> cross_entropy_loss(first(model(x, p, st)), labels), ps)
		update!(optimiser, ps, gradient)
	end
	return ps
end

classifier = Sequential(Linear(32 => 128, relu), Linear(128 => 128, relu), Linear(128 => 10))
classifier_ps, classifier_st = setup(Xoshiro(101), classifier)
train_classifier!(classifier, classifier_ps, classifier_st)
test_x, test_labels = make_clouds(Xoshiro(103), 2000)

function pruned_classifier(fraction, seed)
	model, ps = structured_prune(classifier, classifier_ps, fraction)
	train_classifier!(model, ps, classifier_st; steps = 100, seed)
	return model, ps
end

function make_candidates()
	half, half_ps = pruned_classifier(0.5, 120)
	quarter, quarter_ps = pruned_classifier(0.75, 121)
	quantised, quantised_ps = quantise_model(half, half_ps, classifier_st; per_row = true)
	return [("Original", classifier, classifier_ps, String[]),
		("Accelerated", accelerate(classifier), classifier_ps, ["acceleration"]),
		("Half, accelerated", accelerate(half), half_ps, ["structured pruning 50%", "fine-tuning", "acceleration"]),
		("Half, quantised", quantised, quantised_ps, ["structured pruning 50%", "fine-tuning", "int8 per row"]),
		("Quarter, accelerated", accelerate(quarter), quarter_ps, ["structured pruning 75%", "fine-tuning", "acceleration"])]
end

candidates = make_candidates()
reports = [benchmark_model(name, model, ps, classifier_st, test_x, test_labels; runs = 200)
	for (name, model, ps, _) in candidates]

function show_reports()
	println("🔧 Train, Optimise, Measure, Choose (2,000 test points; one example's latency over 200 runs)")
	println(rpad("Variant", 22), lpad("Parameters", 11), lpad("Bytes", 8), lpad("Accuracy", 17), lpad("McNemar", 12),
		lpad("Median (µs)", 13), lpad("p99 (µs)", 10), lpad("Examples/s", 12))
	for r in reports
		percent(x) = round(100x; digits = 2)
		println(rpad(r.name, 22), lpad(r.parameter_count, 11), lpad(r.bytes, 8),
			lpad(string(percent(r.accuracy), "% ± ", percent(r.accuracy_interval[2] - r.accuracy)), 17),
			lpad(mcnemar(first(reports).correct, r.correct).verdict, 12), lpad(round(1000r.latency.median; digits = 1), 13),
			lpad(round(1000percentile(r.latency, 99); digits = 1), 10), lpad(round(Int, r.throughput), 12))
	end
	for event in EVENTS
		println(rpad(string(event), 18), join(standings(reports, event), " > "))
	end
end

show_reports()

# %% [markdown]
#=
**What the measurement shows**: every variant kept an accuracy McNemar's test could not tell from the original's,
from 91.75% to 90.75%, each with an interval of about ±1.25 points. Acceleration alone took one example from 17.6 µs to
2.6; with half the neurons, to 1.3; with a quarter of them, to 1.0, at 9,768 bytes, 9 times fewer than the original's
88,104. The quantised half is the smallest, 8,440 bytes, and among the slowest, 9.2 µs: its integer product runs on
loops. Each event ranked the variants differently: the quarter won the sprint and the extreme push, the quantised half
the memory challenge, the original the accuracy contest, tied with the accelerated model, which has its very
parameters (a stable sort keeps the order given). The all-around dropped only the original, which the accelerated
model beats on time with the same bytes and accuracy. The accuracy contest put 91.75% above 91.0%, a difference
McNemar's test does not resolve: a ranking takes every difference at its face value.
=#

# %% [markdown]
#=
Then the submission of the sprint's winner against the original: its timing compared in 30 pairs, written to a file,
read back and checked.
=#

# %%
function submit_winner()
	winner = first(standings(reports, :latency_sprint))
	index = findfirst(r -> r.name == winner, reports)
	_, model, ps, techniques = candidates[index]
	one = test_x[:, 1:1]
	comparison = compare_timings(() -> classifier(one, classifier_ps, classifier_st), () -> model(one, ps, classifier_st);
		pairs = 30, inner = 20, rng = Xoshiro(130))
	s = submission(first(reports); optimised = reports[index], techniques, comparison)
	path = save_submission(joinpath(mktempdir(), "submission.toml"), s)
	println("The sprint's winner, ", winner, ", written to ", basename(path), " and read back: ", load_submission(path) == s)
	improvements = s["improvements"]
	println("Speedup of the medians ", round(improvements["speedup"]; digits = 2), "; paired ",
		round(improvements["paired_speedup"]; digits = 2), " in ", round.(improvements["paired_interval"]; digits = 2), ", ",
		improvements["paired_verdict"], "; compression ", round(improvements["compression_ratio"]; digits = 2),
		"; accuracy ", round(100improvements["accuracy_delta"]; digits = 2), " points, McNemar ", improvements["mcnemar"],
		" (", improvements["disagreements"][1], " only the original right, ", improvements["disagreements"][2],
		" only the winner)")
	return s
end

winner_submission = submit_winner()

# %% [markdown]
#=
**What the measurement shows**: the speedup of the medians was 16.93, the paired one 15.9, between 15.69 and
16.11. They differ because one example takes the winner about 1 µs, some 24 steps of the clock, so the timing of a
single call is coarse; the pairs time 20 calls together. The winner is 9.02 times smaller and 1.0 point less accurate.
The two disagree on 106 points, 63 that only the original gets right and 43 only the winner: $\chi^2 = 400/106 =
3.77$, just under 3.84, so unresolved, though close; a larger test set could decide it either way.
=#

# %% [markdown]
#=
## 📊 Systems Analysis: Latency, Throughput and the Traps

### Latency Against Throughput

The original and the fastest variant at batches of 1 to 2,000 points: the time of a call, the time for each example,
and the examples a second. Then, by Little's law, the requests a second each can serve with one call at a time, and
how long each request takes.
=#

# %%
function analyze_batching()
	println("📊 Latency Against Throughput")
	fastest = candidates[findfirst(c -> c[1] == first(standings(reports, :latency_sprint)), candidates)]
	println(rpad("Variant", 22), lpad("Batch", 7), lpad("Call (ms)", 11), lpad("Each (µs)", 11), lpad("Examples/s", 12))
	for (name, model, ps, _) in (candidates[1], fastest), batch in (1, 16, 256, 2000)
		x = test_x[:, 1:batch]
		time = benchmark(() -> model(x, ps, classifier_st); warmup = 2, runs = batch == 2000 ? 10 : 50).median
		println(rpad(name, 22), lpad(batch, 7), lpad(round(time; digits = 3), 11), lpad(round(1000time / batch; digits = 2), 11),
			lpad(round(Int, 1000batch / time), 12))
	end
end

analyze_batching()

# %% [markdown]
#=
**What the measurement shows**: the original took 17.3 µs an example alone or in a batch of 2,000: Module 01's loops
gain nothing from a batch, and its throughput, 58,000 examples a second, is the inverse of its latency. The
accelerated quarter took 1.17 µs alone and 0.1 µs an example in a batch of 2,000: 9.7 million examples a second, 11
times what it does one at a time, as BLAS reads each weight once for the whole batch. By Little's law, answering one
request at a time, the original serves at most 56,000 a second and the winner 857,000; in batches of 2,000 the winner
serves 9.7 million, but each request then waits 0.21 ms for its batch, not 1 µs.
=#

# %% [markdown]
#=
### Three Traps

Three ways to time a classifier wrongly, beside the right way: the first call of a model never called
before, which includes Julia's compilation; a timing that includes making the data; and the time of a batch divided by
its size, reported as the latency of one example. The last two for the original and for the sprint's winner.
=#

# %%
softsign(y) = y ./ (1 .+ abs.(y))

function analyze_traps()
	println("📊 Three Traps")
	fresh = Sequential(Linear(32 => 128, softsign), Linear(128 => 10))
	fresh_ps, fresh_st = setup(Xoshiro(140), fresh)
	one = test_x[:, 1:1]
	first_call = @elapsed fresh(one, fresh_ps, fresh_st)
	second_call = @elapsed fresh(one, fresh_ps, fresh_st)
	println("A new model, first call: ", round(1000first_call; digits = 2), " ms; second call: ",
		round(1000second_call; digits = 3), " ms; ", round(Int, first_call / second_call), " times as long")
	winner = findfirst(c -> c[1] == first(standings(reports, :latency_sprint)), candidates)
	for ((name, model, ps, _), report) in ((candidates[1], reports[1]), (candidates[winner], reports[winner]))
		model_only = benchmark(() -> model(test_x, ps, classifier_st); runs = 10).median
		rng = Xoshiro(141)
		with_data = benchmark(() -> model(first(make_clouds(rng, 2000)), ps, classifier_st); runs = 10).median
		println(name, ", 2,000 points: the model ", round(model_only; digits = 3), " ms; the data and the model ",
			round(with_data; digits = 3), " ms, ", round(with_data / model_only; digits = 2), " times as long")
		alone = report.latency.median
		println(name, ", one example alone: ", round(1000alone; digits = 2), " µs; a batch of 2,000 divided by 2,000: ",
			round(1000model_only / 2000; digits = 3), " µs, ", round(alone / (model_only / 2000); digits = 1),
			" times less than any one request waits")
	end
end

analyze_traps()

# %% [markdown]
#=
**What the measurement shows**: the first call of a model with a new activation took 164 ms, the second 0.007 ms:
24,849 times as long, the time of Julia compiling its code. Making the data added 1% to the original's 34.7 ms, and
tripled the winner's timing, 0.205 ms to 0.612: the faster the model, the more the rest of a timing weighs. A batch's
time divided by its size happens to be the latency of one example for the original, whose loops gain nothing from a
batch; for the winner it is 10.2 times too small: no request is answered in 0.1 µs.
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again; then a whole capstone in small: two models trained on the same task, one pruned and
accelerated, both measured, ranked in every event, submitted with a paired comparison, written, read back and checked.
=#

# %% test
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

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: Which Module Made Which Number

**Question**: take the sprint's winner in 🔧. For each of its numbers (bytes, accuracy, latency), which modules
produced it, and which would change it if you rewrote them?

**Consider**:
- The bytes: Module 16's pruning, Module 15's quantisation for another variant, Module 14's `parameter_bytes`
- The accuracy: Modules 03 to 08, which trained it, and Module 16's fine-tuning after the pruning
- The latency: Module 17's `accelerate`, but also Module 01's `add` of the bias and Module 02's `relu`, which it did
  not replace

### Question 2: Latency or Throughput

**Question**: 📊 timed batches of 1 to 2,000. A service receives 50,000 requests a second. Can the original answer them
one at a time? What does batching cost each request?

**Consider**:
- Little's law: one at a time, a model serves at most one request each latency, $1/W$ a second: for the original,
  at 17.8 µs, 56,000; 50,000 is 89% of that, and a queue grows long as the load nears the limit
- A batch of 256 serves many more a second, but the first request of a batch waits for the others to arrive, then
  for the whole batch
- Serving systems batch dynamically: they wait a bounded time for a batch to form (the textbook's 13.5)

### Question 3: The Traps

**Question**: 📊 timed the classifier in three wrong ways. Which would make a model look slower than it is, and which
faster?

**Consider**:
- The first call: slower, by the compilation; `benchmark`'s warm-up removes it
- The data in the timing: slower, by the work of making it
- A batch's time divided by its size: faster, by far; no request is ever answered in that time

### Question 4: What the File Does Not Say

**Question**: someone receives your `submission.toml`. What would they still need to obtain your numbers again?

**Consider**:
- The code: the version of Spinther is in the file, but not your notebook's changes to it
- The data and the seeds: the test set here came from a generator and a seed, written in the notebook, not the file
- The load of the machine at the time: the intervals say how much it moved during the runs, not what else ran

### Question 5: From Here

**Question**: what would change if this model ran on a GPU, on real data, or at the size of GPT-2?

**Consider**:
- The ridge of Module 14 moves: far more operations for each byte; small batches waste a GPU
- Real data has a long tail of hard examples; the test set must be large enough for the differences you care about
- The textbook's 16.1: the model is the system around it, from the data to the server

After these, consider: of all the numbers you measured in twenty modules, which one surprised you most?
=#

# %% [markdown]
#=
## ⭐ Aha Moment: The Whole Course in One File

**What you built:** a framework from nothing, a model trained with it, optimised, measured, compared and written down.

**Why it matters:** the file below is the whole course in a few lines: a model of Modules 03 to 08, made smaller and
faster by Modules 15 to 17, measured by Modules 14 and 19, and the system it ran on.
=#

# %%
function demo_capstone()
	println("🎯 AHA MOMENT: The Whole Course in One File")
	TOML.print(stdout, winner_submission; sorted = true)
	println("✨ A result someone else can check!")
end

demo_capstone()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Capstone

Congratulations! You have built a machine-learning framework from nothing, and used it to train, optimise, measure and
report a model.

### Key Accomplishments
- `system_info`, `BenchmarkReport`, `benchmark_model` and `report_metrics`: a model measured on every count at once
- `EVENTS`, `qualifies` and `standings`: rules applied to measurements, without changing them
- `submission`, `validate_submission`, `save_submission` and `load_submission`: a result in a file, with the tests that
  say how sure it is
- All tests pass (`test_module()`), up to a small capstone from training to a file read back

### Systems Insights Discovered
- **The capstone**: a quarter of the neurons, fine-tuned and accelerated: 1.0 µs for one example against 17.6, 9 times fewer bytes, 1 point less accurate, a difference McNemar's test left unresolved ($\chi^2 = 3.77$)
- **The events**: each ranked the variants differently; the smallest model, quantised, was among the slowest; only the original left the frontier
- **Batching**: on loops, 17.3 µs an example alone or in a batch; with BLAS, 1.17 µs alone and 0.1 µs in a batch of 2,000
- **The traps**: a first call 24,849 times the second; the data tripling a fast model's timing; a batch's time divided by its size, 10 times too small

### What You Have Built

| Modules | What |
|:---|:---|
| 01 to 08 | tensors, activations, layers, losses, data, automatic differentiation, optimisers, training |
| 09 to 13 | convolutions, tokenisation, embeddings, attention, transformers |
| 14 to 18 | profiling, quantisation, compression, acceleration, memoisation |
| 19 and 20 | benchmarking, and this capstone |

### Ready for Next Steps
The textbook's second volume goes on from one machine to many: distributed training, and serving at scale. Julia's
own frameworks, [Lux.jl](https://lux.csail.mit.edu) and [Flux.jl](https://fluxml.ai), work as Spinther does, with
the same `setup` and the same pure layers in Lux's case, and run on GPUs.
=#
