# Module 19 of Spinther: Benchmarking.
# The source of notebooks/19_benchmarking.ipynb, src/benchmarking.jl and test/modules/19_benchmarking.jl, written from
# it by scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 19: Benchmarking

Welcome to Module 19! Modules 14 to 18 each measured an optimisation, and each measurement was one number: a median of
a few runs, an accuracy on one test set. Two such numbers differ by a little, and the question is whether the
difference is the optimisation or the noise. You are about to build the instruments that answer it: repeated runs
with confidence intervals, comparisons of two programs run in pairs, a test of whether two classifiers really differ,
and the set of variants among which a choice is a real trade-off.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 19: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: the instruments of Module 14, and the optimisations of Modules 15 to 18: quantisation, pruning,
acceleration and the key-value cache.
**You'll Build**: `t_critical_95`, `BenchmarkResult` and `percentile`, the harness `benchmark`, `compare_timings`,
`proportion_interval`, `mcnemar` and `pareto_frontier`.
**You'll Enable**: Claims about speed and accuracy that say how sure they are; Module 20 uses them to choose what to
ship.

**Connection Map**:
```
Profiling (14): one median → Optimisations (15–18) → Benchmarking (19): intervals, paired tests, frontiers → Capstone (20)
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Describe the noise of a timing on your machine: its skew, its tail, and what the median and the mean each say
2. Compute a 95% confidence interval with Student's $t$, and see how its width falls with the number of runs
3. Compare two programs by runs in pairs, in random order, and say whether one is faster, slower, or not resolved
4. Compare two classifiers on the same test set by McNemar's test, and size a test set for the precision you need
5. Benchmark the optimisations of Modules 15 to 17 against each other, and find which of them are worth considering
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/19_benchmarking.ipynb`.
**Building Side:** The same code is in the package, in `src/benchmarking.jl`.

```julia
using Spinther   # benchmark, compare_timings, mcnemar, pareto_frontier, and Modules 01 to 18
```

**Why this matters:**
- **Learning:** every number in Modules 14 to 18 was a measurement; this module says how far each can be trusted
- **Building:** `benchmark` takes any function of no arguments, as Module 14's `measure_latency` does, and returns all
  its timings with their statistics; `compare_timings` and `mcnemar` return a verdict, `:faster`, `:slower`,
  `:better`, `:worse` or `:unresolved`, with the numbers behind it
- **Comparison:** TinyTorch builds a `Benchmark` class, a `BenchmarkSuite` and an MLPerf-style harness around models;
  here the harness takes functions, so that it times a layer, a model or a whole generation alike. Julia's own
  [BenchmarkTools.jl](https://github.com/JuliaCI/BenchmarkTools.jl) and [Chairmarks.jl](https://github.com/LilithHafner/Chairmarks.jl)
  do the timing with more care; they do not decide between two programs, which `compare_timings` does
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: Modules 14 (Profiling), 15 (Quantisation), 16 (Compression) and 17 (Acceleration).

**External Dependencies**: Julia's standard library `Random`.

**Spinther Dependencies**: `matmul` of Module 01; `Linear`, `Sequential` and `setup` of Module 03; `relu`,
`cross_entropy_loss`, `value_and_gradient`, `Adam` and `update!` to train a classifier; `measure_latency` and
`parameter_bytes` of Module 14; `quantise_model` of Module 15; `structured_prune` of Module 16; `accelerate` of
Module 17. All from the package.

**Dependency Flow**:
```
f() ──→ benchmark: warm-up, runs, timings ──→ BenchmarkResult: median, mean, percentiles, 95% interval (t_critical_95)
f, g ──→ compare_timings: pairs in random order ──→ speedup, its interval, :faster / :slower / :unresolved
correct answers of two models ──→ mcnemar: disagreements ──→ :better / :worse / :unresolved
variants' (time, bytes, accuracy) ──→ pareto_frontier ──→ the variants no other beats on every count
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **12.2 Benchmark Carpentry** (p. 688): turning a claim into a test, with its task, metrics and run rules.
- **12.2.4 Benchmark harness** (p. 692): what a harness feeds, times and records, and the traps of a naive timer.
- **12.3.1 Micro benchmarks** (p. 699): timing one operation or layer in isolation.
- **12.8.1 Statistical and methodological issues** (p. 733): confidence intervals, McNemar's test on the same test
  set, runs in pairs in random order, and the size of a test set.
=#

# %% [markdown]
#=
Your code uses earlier modules' functions; it imports them from the package, so that this module works whether or not
you finished those.
=#

# %%
using Spinther: Linear, Sequential, setup, relu, matmul, cross_entropy_loss, value_and_gradient, Adam, update!
using Spinther: measure_latency, parameter_bytes, quantise_model, structured_prune, accelerate
using Random
using Random: AbstractRNG, default_rng

# %% export
export t_critical_95, BenchmarkResult, percentile, benchmark, compare_timings
export proportion_interval, mcnemar, pareto_frontier

# %% [markdown]
#=
## 💡 Introduction: One Number Is Not a Measurement

Time the same function twice and you get two numbers. Between them, the machine did other things: another program ran
on the core, the processor changed its clock, a cache was emptied, Julia's garbage collector ran. None of this is the
function's, and all of it is in the timing. An optimisation that makes the function 3% faster is invisible in one
run against one run if the runs differ by 20% among themselves.

| Source of noise | What causes it | What this module's harness does | What a careful laboratory adds |
|:---|:---|:---|:---|
| First calls | compilation, pages not yet in memory, cold caches | runs the function before timing it | |
| Other programs | the operating system gives the core to another | many runs; the median, the percentiles | an idle machine, a core of its own |
| Garbage collection | Julia stops to free memory | many runs: a collection lands in the tail | `GC.gc()` before each series |
| Clock speed | the processor slows when hot, speeds when idle | runs two programs in pairs, in random order | a fixed clock, rests between series |
| Slow drift | load or heat changing over minutes | the same pairs: both programs see the same moment | |

The last two rows are the textbook's rule (12.8.1): to compare two programs, run them in pairs, each pair under the
same conditions, in an order chosen at random, and use the pairs as the repeated observations.
=#

# %% [markdown]
#=
## 📐 Foundations

### The Shape of a Timing

Timings are skewed to the right. A run cannot be faster than the work allows, but it can be slower by any amount: an
interruption adds time, never removes it. So the minimum is close to the work, the median is the typical run, and the
mean is pulled up by the tail. The **percentile** $p$ of $n$ sorted values $x_{(1)} \le \ldots \le x_{(n)}$ is read at
$h = (n - 1)\,p/100 + 1$, between $x_{(\lfloor h \rfloor)}$ and the next, by linear interpolation: the rule of
NumPy and of Julia's `Statistics.quantile`. With few values, a high percentile is the maximum under another name:
the 99th percentile of $[1, 1, 1, 1, 50]$ is $48.04$.

### Confidence Intervals

The mean $\bar x$ of $n$ runs, with standard deviation $s$, estimates the mean of all runs the machine could make. Its
95% confidence interval is
$$\bar x \pm t_{0.975,\,n-1}\,\frac{s}{\sqrt n}$$
where $t_{0.975,\,\nu}$ is Student's $t$ for $\nu = n - 1$ degrees of freedom: $s$ is estimated from the same runs, and
the normal $1.96$ would give an interval too narrow, 13% too narrow at $n = 10$ ($t = 2.262$). The width falls as
$1/\sqrt n$: half the width needs four times the runs. The interval assumes runs independent of each other, which a
loaded machine does not quite give.

### Comparing Two Programs

Run the baseline $f$ and the candidate $g$ in $n$ pairs, the order in each pair chosen at random, and take each pair's
ratio $r_i = t_f / t_g$. The speedup is the geometric mean of the ratios, and its interval comes from the logarithms:
$$\overline{\log r} \pm t_{0.975,\,n-1}\,\frac{s_{\log r}}{\sqrt n}, \qquad \text{speedup} = e^{\overline{\log r}}$$
The candidate is **faster** if the whole interval is above 1, **slower** if below, and the comparison is
**unresolved** if it contains 1. Logarithms make 2× faster and 2× slower symmetric, and a ratio is unaffected by the
machine being slower in one pair than in another, which a difference of times is not.

### Comparing Two Classifiers

Two classifiers scored on the same $n$ examples agree on most of them; only the disagreements say which is better. Let
$b$ count the examples only the baseline gets right, $c$ those only the candidate gets right. **McNemar's test**:
$$\chi^2 = \frac{(b - c)^2}{b + c}$$
and the difference is significant at 95% if $\chi^2 > 3.84$. The textbook's example: 95% against 94% on 1,000 images is
50 errors against 60. If the candidate made the baseline's 50 errors and 10 more, $b = 10$, $c = 0$, $\chi^2 = 10$: a
regression. If the two disagree on 28 images, $b = 19$, $c = 9$, $\chi^2 = 3.57$: unresolved, with the same accuracies.

An accuracy $\hat p$ on $n$ examples has its own interval, $\hat p \pm 1.96\sqrt{\hat p(1 - \hat p)/n}$; to know an
accuracy near 95% within ±1 point takes $n = 1.96^2 \times 0.95 \times 0.05 / 0.01^2 \approx 1{,}825$ examples.

### Pareto Dominance

Variant $A$ **dominates** $B$ if it is no worse on every objective (time, bytes, accuracy) and better on at least one.
The **Pareto frontier** is the set of variants no other dominates. A variant off the frontier is never the right
choice, whatever the deployment; among those on it, the choice is a trade-off that only the deployment's constraints
decide.
=#

# %% [markdown]
#=
## 🏗️ Implementation: Results and Their Intervals

`t_critical_95(ν)` reads Student's $t_{0.975,\,\nu}$ from a table up to $\nu = 30$, and beyond it uses the
approximation $z + (z^3 + z)/(4\nu)$, within 0.15% of the true value. `BenchmarkResult(name, values)` keeps the
timings and their statistics: mean, standard deviation, median, minimum, maximum, and the 95% interval of the mean,
`nothing` for a single value, which has no interval. `percentile` reads a percentile from the values.
=#

# %% export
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
	# BEGIN SOLUTION
	degrees_of_freedom <= length(T_CRITICAL_95) && return T_CRITICAL_95[degrees_of_freedom]
	z = 1.96
	return z + (z^3 + z) / (4degrees_of_freedom)
	# END SOLUTION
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
	# BEGIN SOLUTION
	sorted = sort(values)
	h = (length(sorted) - 1) * p / 100 + 1
	lower = floor(Int, h)
	lower == length(sorted) && return float(sorted[end])
	return sorted[lower] + (h - lower) * (sorted[lower + 1] - sorted[lower])
	# END SOLUTION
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
	# BEGIN SOLUTION
	n = length(values)
	mean = sum(values) / n
	std = n > 1 ? sqrt(sum(abs2, values .- mean) / (n - 1)) : 0.0
	margin = n > 1 ? t_critical_95(n - 1) * std / sqrt(n) : 0.0
	interval = n > 1 ? (mean - margin, mean + margin) : nothing
	return BenchmarkResult(String(name), String(unit), collect(Float64, values), mean, std, percentile(values, 50),
		minimum(values), maximum(values), interval)
	# END SOLUTION
end

percentile(result::BenchmarkResult, p::Real) = percentile(result.values, p)

function Base.show(io::IO, result::BenchmarkResult)
	short(x) = round(x; sigdigits = 4)
	print(io, result.name, ": median ", short(result.median), " ", result.unit, ", mean ", short(result.mean))
	result.interval === nothing || print(io, " ± ", short(result.mean - result.interval[1]))
	print(io, " ", result.unit, " (n = ", length(result.values), ")")
end

# %% [markdown]
#=
### 🧪 Unit Test: Results and Their Intervals

**What we're testing**: the critical values against the table and the normal limit, the percentiles against NumPy's
rule, and a result's statistics and interval against values computed by hand
**Why it matters**: every later verdict is made from these numbers
**Expected**: $t_{0.975, 9} = 2.262$; the 99th percentile of $[1, 1, 1, 1, 50]$ is 48.04; for $[2, 4, 4, 4, 5, 5, 7, 9]$
the mean is 5, the standard deviation $\sqrt{32/7}$, and the interval $5 \pm 2.365 \sqrt{32/7}/\sqrt 8$
=#

# %% test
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

# %% [markdown]
#=
## 🏗️ Implementation: The Harness and Paired Comparisons

`benchmark(f; warmup, runs, inner)` calls `f` `warmup` times untimed, then times `runs` series of `inner` calls each,
in milliseconds a call. `inner` is for functions so fast that the clock's own cost and resolution matter: a
thousand calls in one timing, divided by a thousand.

`compare_timings(baseline, candidate; pairs, warmup, inner, rng)` times the two in `pairs` pairs, the order in each
chosen by `rng`, and returns the speedup (above 1 if the candidate is faster), its 95% interval, the verdict, and the
two `BenchmarkResult`s.
=#

# %% export
"""
    benchmark(f; warmup = 5, runs = 30, inner = 1, name = "f")

Calls `f()` `warmup` times, then times `runs` series of `inner` calls; a `BenchmarkResult` of the milliseconds a call.
"""
function benchmark(f; warmup::Integer = 5, runs::Integer = 30, inner::Integer = 1, name::AbstractString = "f")
	(warmup >= 0 && runs >= 1 && inner >= 1) || throw(ArgumentError(
		"warmup must be at least 0, runs and inner at least 1: got $(warmup), $(runs) and $(inner)"))
	# TODO: Warm up; then for each run, `inner` calls between two readings of `time_ns()`.
	# BEGIN SOLUTION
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
	# END SOLUTION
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
	# BEGIN SOLUTION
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
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: The Harness and Paired Comparisons

**What we're testing**: the harness's count of runs and its warm-up, and comparisons of programs whose difference is
far beyond any noise, a sum over 200 numbers against a sum over 200,000, in both directions
**Why it matters**: a harness that times the wrong thing, or a comparison that turns its ratio upside down, gives
confident wrong answers
**Expected**: 30 runs; a function called `warmup + runs × inner` times; the short sum `:faster` as the candidate, the
long one `:slower`
=#

# %% test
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

# %% [markdown]
#=
## 🏗️ Implementation: Accuracy, McNemar and the Frontier

`proportion_interval(k, n)` is the accuracy of `k` right answers out of `n` with its 95% interval. `mcnemar(baseline,
candidate)` takes, for each example of a test set, whether each model got it right, and returns the disagreements,
$\chi^2$ and the verdict. `pareto_frontier(points, lower_is_better)` takes a vector of `name => (objective, ...)`
pairs and a flag for each objective, and returns the names of the variants no other dominates, in their order.
=#

# %% export
"""
    proportion_interval(k, n)

`(; estimate, low, high)`: the proportion `k / n` and its 95% interval, `p̂ ± 1.96 √(p̂(1 - p̂)/n)`, kept in [0, 1].
"""
function proportion_interval(k::Integer, n::Integer)
	(n >= 1 && 0 <= k <= n) || throw(ArgumentError("k right answers out of n needs 0 ≤ k ≤ n and n ≥ 1: got $(k), $(n)"))
	# BEGIN SOLUTION
	estimate = k / n
	margin = 1.96 * sqrt(estimate * (1 - estimate) / n)
	return (; estimate, low = max(0.0, estimate - margin), high = min(1.0, estimate + margin))
	# END SOLUTION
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
	# BEGIN SOLUTION
	b = count(baseline_correct .& .!candidate_correct)
	c = count(candidate_correct .& .!baseline_correct)
	chi_squared = b + c == 0 ? 0.0 : (b - c)^2 / (b + c)
	verdict = chi_squared <= 3.84 ? :unresolved : c > b ? :better : :worse
	return (; only_baseline = b, only_candidate = c, chi_squared, verdict)
	# END SOLUTION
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
	# BEGIN SOLUTION
	no_worse(x, y, low) = low ? x <= y : x >= y
	better(x, y, low) = low ? x < y : x > y
	dominates(a, b) = all(map(no_worse, a, b, lower_is_better)) && any(map(better, a, b, lower_is_better))
	return [name for (name, point) in points if !any(other -> dominates(last(other), point), points)]
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Accuracy, McNemar and the Frontier

**What we're testing**: the textbook's numbers (12.8.1) for the interval of an accuracy and for McNemar's test, and
TinyTorch's example of a frontier
**Why it matters**: these turn measurements into decisions: ship the smaller model or not, keep a variant or drop it
**Expected**: ±1.35 points for 95% on 1,000; $b = 10, c = 0$ worse, $b = 18, c = 8$ worse ($\chi^2 = 3.846$),
$b = 19, c = 9$ unresolved ($\chi^2 = 3.57$); the frontier `["a", "b"]`
=#

# %% test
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

# %% [markdown]
#=
## 🔧 Integration: Every Optimisation, Benchmarked

The classifier of Modules 15 and 16: 10 classes of points in 32 dimensions, three `Linear` layers trained for 300
steps of Adam, tested on 2,000 points. Its variants: accelerated by Module 17, quantised to 8 bits by Module 15, half
its neurons removed and fine-tuned by Module 16, and pruned then accelerated. For each, against the original: the
speedup of a forward pass on the 2,000 points, from 20 pairs in random order; the accuracy with its interval, and
McNemar's verdict; the bytes of its parameters.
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

correct_answers(model, ps, st, x, labels) = (logits = first(model(x, ps, st));
	[argmax(view(logits, :, j)) == labels[j] for j in eachindex(labels)])

classifier = Sequential(Linear(32 => 128, relu), Linear(128 => 128, relu), Linear(128 => 10))
classifier_ps, classifier_st = setup(Xoshiro(101), classifier)
train_classifier!(classifier, classifier_ps, classifier_st)
test_x, test_labels = make_clouds(Xoshiro(103), 2000)

function make_variants()
	pruned, pruned_ps = structured_prune(classifier, classifier_ps, 0.5)
	train_classifier!(pruned, pruned_ps, classifier_st; steps = 100, seed = 120)
	quantised, quantised_ps = quantise_model(classifier, classifier_ps, classifier_st; per_row = true)
	return ["Original" => (classifier, classifier_ps), "Accelerated" => (accelerate(classifier), classifier_ps),
		"Quantised" => (quantised, quantised_ps), "Pruned" => (pruned, pruned_ps),
		"Pruned, accelerated" => (accelerate(pruned), pruned_ps)]
end

variants = make_variants()

function benchmark_variants()
	println("🔧 Every Optimisation, Benchmarked (a forward pass on 2,000 points; 20 pairs)")
	original = correct_answers(classifier, classifier_ps, classifier_st, test_x, test_labels)
	println(rpad("Variant", 21), lpad("Median (ms)", 12), lpad("Speedup", 9), lpad("Its interval", 16), lpad("Verdict", 12),
		lpad("Accuracy", 18), lpad("McNemar", 12), lpad("Bytes", 8))
	rows = Pair{String, NTuple{3, Float64}}[]
	for (i, (name, (model, ps))) in enumerate(variants)
		candidate = () -> model(test_x, ps, classifier_st)
		comparison = compare_timings(() -> classifier(test_x, classifier_ps, classifier_st), candidate; pairs = 20,
			rng = Xoshiro(140 + i))
		correct = correct_answers(model, ps, classifier_st, test_x, test_labels)
		accuracy = proportion_interval(count(correct), length(correct))
		test = mcnemar(original, correct)
		percent(x) = round(100x; digits = 2)
		println(rpad(name, 21), lpad(round(comparison.candidate.median; digits = 2), 12),
			lpad(string(round(comparison.speedup; digits = 2), "×"), 9),
			lpad(string(round.(comparison.interval; digits = 2)), 16), lpad(comparison.verdict, 12),
			lpad(string(percent(accuracy.estimate), "% ± ", percent(accuracy.high - accuracy.estimate)), 18),
			lpad(test.verdict, 12), lpad(parameter_bytes(ps), 8))
		push!(rows, name => (comparison.candidate.median, Float64(parameter_bytes(ps)), accuracy.estimate))
	end
	println("Pareto frontier (time, bytes, accuracy): ", join(pareto_frontier(rows, (true, true, false)), ", "))
end

benchmark_variants()

# %% [markdown]
#=
**What the measurement shows**: acceleration made the forward pass 37.3 times faster, its interval 35.96 to
38.68, with the original's accuracy. Quantisation saved no time (1.01, from 1.0 to 1.03: unresolved), as Module 15
found, since its integer product runs on loops too; it made the parameters 3.5 times smaller, 88,104 bytes to 24,952.
Removing half the neurons made the pass 4.08 times faster (3.98 to 4.18) and the parameters 27,688 bytes, at 91.0%
against 91.75%: a difference McNemar's test leaves unresolved on 2,000 points. Pruned and accelerated, 64.86 times
faster (59.3 to 70.94). The original against itself, the first row, came out 0.99 and unresolved, as it should. The
frontier dropped the original, which the accelerated model beats on time with the same bytes and accuracy, and the
pruned model, beaten by itself accelerated; it kept the quantised model, the smallest though the slowest. It also
kept the accelerated model for its 0.75 points of accuracy, a difference the test could not resolve: the frontier
takes every difference at its face value, and the intervals are there to say which to trust.
=#

# %% [markdown]
#=
## 📊 Systems Analysis: The Noise of a Machine

### The Shape of a Timing

200 timings of Module 01's `matmul` of two 64 × 64 matrices, after a warm-up, and the cost of reading the clock
itself.
=#

# %%
function analyze_timing_shape()
	println("📊 The Shape of a Timing (Module 01's matmul, 64 × 64, 200 runs)")
	a, b = rand(Xoshiro(150), Float32, 64, 64), rand(Xoshiro(151), Float32, 64, 64)
	result = benchmark(() -> matmul(a, b); warmup = 10, runs = 200, name = "matmul 64")
	println(result)
	for (label, value) in (("minimum", result.minimum), ("median", result.median), ("mean", result.mean),
			("90th percentile", percentile(result, 90)), ("99th percentile", percentile(result, 99)),
			("maximum", result.maximum))
		println(rpad(label, 18), lpad(round(value; digits = 3), 9), " ms", lpad(round(value / result.median; digits = 2), 8),
			"× the median")
	end
	println("Coefficient of variation: ", round(100result.std / result.mean; digits = 1), "%")
	clock = benchmark(() -> time_ns(); runs = 20, inner = 100_000)
	println("One reading of the clock: ", round(1e6 * clock.median; digits = 1), " ns")
end

analyze_timing_shape()

# %% [markdown]
#=
**What the measurement shows**: the median was 0.167 ms and the minimum 0.164, 2% below; the 90th percentile 6%
above the median, the 99th 49% above, and the maximum 3.07 ms, 18.4 times the median: one run interrupted. That one
run pulled the mean 12% above the median and the coefficient of variation to 110%: the mean and the standard
deviation describe the interruption more than the product, and the median does not see it. A reading of the clock
costs about 14 ns.
=#

# %% [markdown]
#=
### How Many Runs

The same product timed 100 times; the 95% interval of the mean from the first 5, 10, 20, 50 and all 100 runs, with
Student's $t$ and with the normal 1.96.
=#

# %%
function analyze_runs_needed()
	println("📊 How Many Runs (Module 01's matmul, 64 × 64)")
	a, b = rand(Xoshiro(152), Float32, 64, 64), rand(Xoshiro(153), Float32, 64, 64)
	all_runs = benchmark(() -> matmul(a, b); warmup = 10, runs = 100).values
	println(rpad("Runs", 6), lpad("Mean (ms)", 11), lpad("t", 8), lpad("Interval ± (ms)", 17), lpad("± of the mean", 15),
		lpad("With 1.96", 11))
	for n in (5, 10, 20, 50, 100)
		result = BenchmarkResult("first $(n)", all_runs[1:n])
		margin = result.mean - result.interval[1]
		println(rpad(n, 6), lpad(round(result.mean; digits = 4), 11), lpad(round(t_critical_95(n - 1); digits = 3), 8),
			lpad(round(margin; digits = 4), 17), lpad(string(round(100margin / result.mean; digits = 1), "%"), 15),
			lpad(string(round(100 * 1.96 * result.std / sqrt(n) / result.mean; digits = 1), "%"), 11))
	end
end

analyze_runs_needed()

# %% [markdown]
#=
**What the measurement shows**: the interval of the first 5 runs was ±1.9% of the mean, of 10 runs ±0.9%, of all
100 ±0.4%: roughly as $1/\sqrt n$, but not exactly, as the 20 runs gave a wider interval than the 10 (±1.1%), one slow
run having fallen among runs 11 to 20. With 5 runs, 1.96 would have given ±1.3% in place of ±1.9%, an interval 30%
too narrow; at 50 runs and more the two agree.
=#

# %% [markdown]
#=
### A Program Against Itself

The test of a comparison: the same product as baseline and candidate, 20 times. Each time, the ratio of one run of
each, which is what a single timing of each would report, and `compare_timings`' verdict from 10 pairs.
=#

# %%
function analyze_same_program()
	println("📊 A Program Against Itself (Module 01's matmul, 64 × 64, 20 comparisons)")
	a, b = rand(Xoshiro(154), Float32, 64, 64), rand(Xoshiro(155), Float32, 64, 64)
	f() = matmul(a, b)
	single = Float64[]
	verdicts = Symbol[]
	for trial in 1:20
		push!(single, measure_latency(f; warmup = 1, iterations = 1).median / measure_latency(f; warmup = 0,
			iterations = 1).median)
		push!(verdicts, compare_timings(f, f; pairs = 10, rng = Xoshiro(160 + trial)).verdict)
	end
	println("One run against one run: from ", round(minimum(single); digits = 2), " to ", round(maximum(single); digits = 2),
		"; ", count(r -> abs(r - 1) > 0.05, single), " of 20 more than 5% apart")
	println("compare_timings: ", join(["$(count(==(v), verdicts)) $(v)" for v in (:unresolved, :faster, :slower)], ", "))
end

analyze_same_program()

# %% [markdown]
#=
**What the measurement shows**: one run against one run of the same product gave ratios from 0.98 to 1.08, and 2
of the 20 more than 5% from 1: a single timing of each would have reported an 8% speedup of a program over itself.
`compare_timings` called all 20 comparisons unresolved. A 95% interval is expected to miss 1 in about one comparison
of 20 of a program with itself; here none did.
=#

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again; then a whole decision: two classifiers on the same 2,000 points, the larger trained longer;
their accuracies with intervals, McNemar's verdict, the speedup of the smaller, and the frontier, which keeps both,
since each wins on one count.
=#

# %% test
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

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: An Interval by Hand

**Question**: 20 runs have a mean of 5.2 ms and a standard deviation of 0.8 ms. What is the 95% interval of the mean,
and how many runs would halve it?

**Consider**:
- $t_{0.975, 19} = 2.093$; $0.8/\sqrt{20} = 0.179$; the interval is $5.2 \pm 0.374$ ms, $[4.83, 5.57]$
- With 1.96 it would be $\pm 0.351$: 6% too narrow
- Half the width needs four times the runs: 80

### Question 2: The Clock's Own Cost

**Question**: 📊 measured the cost of one reading of the clock. Below what duration does it exceed 1% of a timing,
and what does `inner` do about it?

**Consider**:
- Two readings a timing, about 28 ns: they are 1% of a timing of 2.8 µs, and more of a shorter one
- `inner = 1000` divides the clock's cost by a thousand, but not the interruptions: one inside the loop is still in
  the timing
- The clock's resolution: Module 14 found steps of 41 ns

### Question 3: Paired, in Random Order

**Question**: why does `compare_timings` run the two programs in pairs, in an order drawn at random, and not 20 runs of
the baseline followed by 20 of the candidate?

**Consider**:
- A machine that slows over a minute, as it heats or as another program starts, would make whichever runs second
  look slower
- A pair shares its moment: both programs meet the same load, and the ratio cancels it
- Random order removes the advantage of running first or second, warm caches included (the textbook's 12.8.1)

### Question 4: A Regression, or Not

**Question**: a pruned model scores 91.0% against the original's 91.75% on 2,000 points. Is it worse?

**Consider**:
- Each accuracy's interval is about ±1.2 points: they overlap
- McNemar's test looks at the disagreements only: if the pruned model made all the original's errors and 15 more,
  $\chi^2 = 15$, a regression; if they disagree on 100 points, $\chi^2 = 2.25$, unresolved
- "Unresolved" is not "the same": a larger test set could resolve it

### Question 5: The Frontier and the Constraints

**Question**: 🔧's frontier kept three variants. A device allows 25,000 bytes of parameters; a server needs the
fastest answer. Which variant does each take, and what would a device of 10,000 bytes need?

**Consider**:
- The frontier removes the variants nothing could justify; the constraints then remove those that do not fit: only
  the quantised model fits in 25,000 bytes, and the pruned, accelerated one is the fastest
- What remains, if more than one, needs a weighting, and the weighting is a statement about the deployment, not about
  the models
- Optimisations combine: Module 16 pruned and then quantised; `accelerate` does not take a `QuantisedLinear`, whose
  product is of integers

After these, consider: what surprised you most? Which of Modules 14 to 18's numbers would you now measure again?
=#

# %% [markdown]
#=
## ⭐ Aha Moment: A Speedup That Is Not There

**What you built:** a harness that gives each measurement its interval, and comparisons that say when a difference is
real.

**Why it matters:** one run of the classifier against one run of itself showed speedups of up to 16%; 20 pairs in
random order put it at 0.999, between 0.998 and 1.001, unresolved; and the same comparison put the accelerated
classifier at 33.9 times faster, between 29.9 and 38.4.
=#

# %%
function demo_benchmarking()
	println("🎯 AHA MOMENT: A Speedup That Is Not There")
	forward() = classifier(test_x, classifier_ps, classifier_st)
	fast = accelerate(classifier)
	forward_fast() = fast(test_x, classifier_ps, classifier_st)
	forward()
	ratios = [measure_latency(forward; warmup = 0, iterations = 1).median / measure_latency(forward; warmup = 0,
		iterations = 1).median for _ in 1:10]
	println("The classifier against itself, one run each, 10 times: speedups from ", round(minimum(ratios); digits = 2),
		" to ", round(maximum(ratios); digits = 2))
	same = compare_timings(forward, forward; pairs = 20, rng = Xoshiro(170))
	println("Paired, 20 pairs: ", round(same.speedup; digits = 3), " in ", round.(same.interval; digits = 3), ": ",
		same.verdict)
	accelerated = compare_timings(forward, forward_fast; pairs = 20, rng = Xoshiro(171))
	println("Accelerated, 20 pairs: ", round(accelerated.speedup; digits = 1), "× in ",
		round.(accelerated.interval; digits = 1), ": ", accelerated.verdict)
	println("✨ A measurement says how sure it is!")
end

demo_benchmarking()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Benchmarking

Congratulations! Your measurements now come with their uncertainty, and your comparisons with a verdict.

### Key Accomplishments
- `t_critical_95`, `BenchmarkResult` and `percentile`: the statistics of a series of runs, with Student's interval
- `benchmark`: a harness that warms up, runs, and amortises the clock over `inner` calls
- `compare_timings`: two programs in pairs, in random order, a speedup with its interval and a verdict
- `proportion_interval` and `mcnemar`: an accuracy's interval, and whether two classifiers really differ
- `pareto_frontier`: the variants among which a choice is a real trade-off
- All tests pass (`test_module()`), up to a decision between two trained classifiers

### Systems Insights Discovered
- **Timings**: Module 01's product, median 0.167 ms, had a maximum 18.4 times that; one interrupted run put the mean 12% above the median
- **Runs**: the interval fell from ±1.9% with 5 runs to ±0.4% with 100; with 1.96 in place of $t$, the 5 runs' would have been 30% too narrow
- **Comparisons**: one run against one gave a program up to 8% over itself, the classifier up to 16%; in pairs, every such comparison was unresolved
- **Optimisations**: acceleration 37.3 times faster, pruning 4.08, both 64.9; quantisation no faster but 3.5 times smaller; no change of accuracy McNemar's test could resolve

### Ready for Next Steps
You can now say not only how fast and how accurate, but how sure.

**Next**: Module 20, the capstone, puts Modules 01 to 19 together: a model trained, optimised, measured, and chosen
by these instruments.
=#
