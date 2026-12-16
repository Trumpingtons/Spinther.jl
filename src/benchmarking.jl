# Written by scripts/build_course.jl from course/19_benchmarking.jl: edit that file, not this one.

export t_critical_95, BenchmarkResult, percentile, benchmark, compare_timings
export proportion_interval, mcnemar, pareto_frontier

const T_CRITICAL_95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
	2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
	2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)

"""
    t_critical_95(degrees_of_freedom)

Student's two-sided 95% critical value, `t₀.₉₇₅`: from a table up to 30 degrees of freedom, beyond by
`z + (z³ + z) / 4ν` with `z = 1.96`.
"""
function t_critical_95(degrees_of_freedom::Integer)
	degrees_of_freedom >= 1 || throw(ArgumentError(
		"a confidence interval needs at least 1 degree of freedom (2 values), not $(degrees_of_freedom)"))
	# TODO: The table, then the approximation.
	degrees_of_freedom <= length(T_CRITICAL_95) && return T_CRITICAL_95[degrees_of_freedom]
	z = 1.96
	return z + (z^3 + z) / (4degrees_of_freedom)
end

"""
    percentile(values, p)
    percentile(result::BenchmarkResult, p)

The value `p` percent of the way through the sorted `values`, interpolated linearly between the two nearest: at
`h = (n - 1) p / 100 + 1`.
"""
function percentile(values::AbstractVector{<:Real}, p::Real)
	isempty(values) && throw(ArgumentError("no values to take a percentile of"))
	0 <= p <= 100 || throw(ArgumentError("a percentile is between 0 and 100, not $(p)"))
	# TODO: Sort, find h, interpolate.
	#
	# EXAMPLE:
	# >>> percentile([1, 1, 1, 1, 50], 99)
	# 48.04
	#
	# HINT: `floor(Int, h)` is the lower neighbour; at `h == n` there is no upper one
	sorted = sort(values)
	h = (length(sorted) - 1) * p / 100 + 1
	lower = floor(Int, h)
	lower == length(sorted) && return float(sorted[end])
	return sorted[lower] + (h - lower) * (sorted[lower + 1] - sorted[lower])
end

"""
    BenchmarkResult(name, values; unit = "ms")

`values`, the measurements, with their `mean`, `std` (of the sample, `n - 1`), `median`, `minimum`, `maximum` and
`interval`, the 95% confidence interval of the mean as `(low, high)`, `nothing` for a single value.
"""
struct BenchmarkResult
	name::String
	unit::String
	values::Vector{Float64}
	mean::Float64
	std::Float64
	median::Float64
	minimum::Float64
	maximum::Float64
	interval::Union{Nothing, Tuple{Float64, Float64}}
end

function BenchmarkResult(name::AbstractString, values::AbstractVector{<:Real}; unit::AbstractString = "ms")
	isempty(values) && throw(ArgumentError("a result needs at least one measurement: got none for $(name)"))
	# TODO: The statistics of 📐.
	#
	# APPROACH:
	# 1. `n = length(values)`, `mean = sum(values) / n`
	# 2. `std = n > 1 ? sqrt(sum(abs2, values .- mean) / (n - 1)) : 0.0`
	# 3. The interval: `nothing` for `n == 1`, else `mean ∓ t_critical_95(n - 1) * std / sqrt(n)`
	n = length(values)
	mean = sum(values) / n
	std = n > 1 ? sqrt(sum(abs2, values .- mean) / (n - 1)) : 0.0
	margin = n > 1 ? t_critical_95(n - 1) * std / sqrt(n) : 0.0
	interval = n > 1 ? (mean - margin, mean + margin) : nothing
	return BenchmarkResult(String(name), String(unit), collect(Float64, values), mean, std, percentile(values, 50),
		minimum(values), maximum(values), interval)
end

percentile(result::BenchmarkResult, p::Real) = percentile(result.values, p)

function Base.show(io::IO, result::BenchmarkResult)
	short(x) = round(x; sigdigits = 4)
	print(io, result.name, ": median ", short(result.median), " ", result.unit, ", mean ", short(result.mean))
	result.interval === nothing || print(io, " ± ", short(result.mean - result.interval[1]))
	print(io, " ", result.unit, " (n = ", length(result.values), ")")
end

"""
    benchmark(f; warmup = 5, runs = 30, inner = 1, name = "f")

Calls `f()` `warmup` times, then times `runs` series of `inner` calls; a `BenchmarkResult` of the milliseconds a call.
"""
function benchmark(f; warmup::Integer = 5, runs::Integer = 30, inner::Integer = 1, name::AbstractString = "f")
	(warmup >= 0 && runs >= 1 && inner >= 1) || throw(ArgumentError(
		"warmup must be at least 0, runs and inner at least 1: got $(warmup), $(runs) and $(inner)"))
	# TODO: Warm up; then for each run, `inner` calls between two readings of `time_ns()`.
	for _ in 1:warmup
		f()
	end
	values = Vector{Float64}(undef, runs)
	for run in 1:runs
		start = time_ns()
		for _ in 1:inner
			f()
		end
		values[run] = (time_ns() - start) / (1e6 * inner)
	end
	return BenchmarkResult(name, values)
end

"""
    compare_timings(baseline, candidate; pairs = 20, warmup = 3, inner = 1, rng = default_rng())

Times `baseline()` and `candidate()` in `pairs` pairs, in an order `rng` chooses for each. Returns `(; speedup,
interval, verdict, baseline, candidate)`: the geometric mean of the ratios baseline ÷ candidate, its 95% interval,
`:faster` if the interval is above 1, `:slower` if below, `:unresolved` if it contains 1, and the two
`BenchmarkResult`s.
"""
function compare_timings(baseline, candidate; pairs::Integer = 20, warmup::Integer = 3, inner::Integer = 1,
		rng::AbstractRNG = default_rng())
	pairs >= 2 || throw(ArgumentError("an interval needs at least 2 pairs, not $(pairs)"))
	# TODO: Warm both up, time the pairs in random order, then 📐's interval on the logarithms of the ratios.
	#
	# APPROACH:
	# 1. `time_once(f)`: `inner` calls between two `time_ns()`, in milliseconds a call
	# 2. For each pair, `rand(rng, Bool)` decides whether the candidate runs first
	# 3. `logs = log.(times_baseline ./ times_candidate)`; their `BenchmarkResult` has the mean and interval
	# 4. `speedup = exp(mean)`, `interval = exp.(the interval)`; the verdict from where 1 lies
	function time_once(f)
		start = time_ns()
		for _ in 1:inner
			f()
		end
		return (time_ns() - start) / (1e6 * inner)
	end
	for _ in 1:warmup
		baseline()
		candidate()
	end
	times_baseline, times_candidate = zeros(pairs), zeros(pairs)
	for pair in 1:pairs
		if rand(rng, Bool)
			times_candidate[pair] = time_once(candidate)
			times_baseline[pair] = time_once(baseline)
		else
			times_baseline[pair] = time_once(baseline)
			times_candidate[pair] = time_once(candidate)
		end
	end
	logs = BenchmarkResult("log ratio", log.(times_baseline ./ times_candidate); unit = "")
	low, high = exp.(logs.interval)
	verdict = low > 1 ? :faster : high < 1 ? :slower : :unresolved
	return (; speedup = exp(logs.mean), interval = (low, high), verdict,
		baseline = BenchmarkResult("baseline", times_baseline), candidate = BenchmarkResult("candidate", times_candidate))
end

"""
    proportion_interval(k, n)

`(; estimate, low, high)`: the proportion `k / n` and its 95% interval, `p̂ ± 1.96 √(p̂(1 - p̂)/n)`, kept in [0, 1].
"""
function proportion_interval(k::Integer, n::Integer)
	(n >= 1 && 0 <= k <= n) || throw(ArgumentError("k right answers out of n needs 0 ≤ k ≤ n and n ≥ 1: got $(k), $(n)"))
	estimate = k / n
	margin = 1.96 * sqrt(estimate * (1 - estimate) / n)
	return (; estimate, low = max(0.0, estimate - margin), high = min(1.0, estimate + margin))
end

"""
    mcnemar(baseline_correct, candidate_correct)

McNemar's test on two models' answers to the same examples (`true` where right). Returns `(; only_baseline,
only_candidate, chi_squared, verdict)`: `:better` or `:worse` for the candidate if `χ² = (b - c)² / (b + c)` exceeds
3.84, `:unresolved` otherwise.
"""
function mcnemar(baseline_correct::AbstractVector{Bool}, candidate_correct::AbstractVector{Bool})
	length(baseline_correct) == length(candidate_correct) || throw(DimensionMismatch(
		"the two models must answer the same examples: $(length(baseline_correct)) and $(length(candidate_correct))"))
	# TODO: Count the two kinds of disagreement; 📐's χ²; the verdict.
	#
	# HINT: with no disagreement at all, χ² is 0, not 0 / 0
	b = count(baseline_correct .& .!candidate_correct)
	c = count(candidate_correct .& .!baseline_correct)
	chi_squared = b + c == 0 ? 0.0 : (b - c)^2 / (b + c)
	verdict = chi_squared <= 3.84 ? :unresolved : c > b ? :better : :worse
	return (; only_baseline = b, only_candidate = c, chi_squared, verdict)
end

"""
    pareto_frontier(points, lower_is_better)

The names of the `points`, a vector of `name => (objective, ...)`, that no other point dominates, in their order.
`lower_is_better` has a flag for each objective: `true` for time or bytes, `false` for accuracy.
"""
function pareto_frontier(points::AbstractVector{<:Pair}, lower_is_better::Tuple{Vararg{Bool}})
	width = length(lower_is_better)
	all(p -> length(last(p)) == width, points) || throw(ArgumentError(
		"every point needs $(width) objectives, one for each flag"))
	# TODO: `dominates(a, b)`, from 📐's definition; keep a point if no other dominates it.
	#
	# EXAMPLE:
	# >>> pareto_frontier(["a" => (5.0, 0.80), "b" => (40.0, 0.94), "c" => (40.0, 0.70)], (true, false))
	# ["a", "b"]
	#
	# HINT: both halves are needed: without "better on one", two equal points would remove each other
	no_worse(x, y, low) = low ? x <= y : x >= y
	better(x, y, low) = low ? x < y : x > y
	dominates(a, b) = all(map(no_worse, a, b, lower_is_better)) && any(map(better, a, b, lower_is_better))
	return [name for (name, point) in points if !any(other -> dominates(last(other), point), points)]
end
