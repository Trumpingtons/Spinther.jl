# Written by scripts/build_course.jl from course/15_quantisation.jl: edit that file, not this one.

using Random: Xoshiro

function test_unit_quantisation_parameters()
	println("🧪 Unit Test: Scale and Zero Point...")
	@assert quantisation_parameters(-1, 2) == (Float32(3 / 255), Int32(-43))
	@assert quantisation_parameters(-1, 2; symmetric = true) == (Float32(2 / 127), Int32(0))
	@assert quantisation_parameters(0.5, 2) == (Float32(2 / 255), Int32(-128)) "Widened to [0, 2]"
	@assert quantisation_parameters(-3, -1) == (Float32(3 / 255), Int32(127)) "Widened to [-3, 0]"
	@assert quantisation_parameters(0, 0) == (1.0f0, Int32(0))
	@assert try quantisation_parameters(NaN, 1); false catch e; e isa ArgumentError end
	println("  ✓ Parameters of a range")
	scale, zero_point = quantisation_parameters(-1, 2)
	codes = quantise_codes(Float32[-1, 0, 2, 5, -9], scale, zero_point)
	@assert codes == Int8[-128, -43, 127, 127, -128] "0 on the zero point; 5 and -9 clamped"
	@assert eltype(codes) == Int8
	@assert quantise_codes(Float32[1 1; 2 2], Float32[1, 2], Int32[0, 0]) == Int8[1 1; 1 1] "A scale for each row"
	println("  ✓ Codes")
	println("✅ Scale and zero point work correctly!")
end

test_unit_quantisation_parameters()

function test_unit_quantise_int8()
	println("🧪 Unit Test: Quantised Arrays...")
	x = Float32[-1 0 2; 0.5 1.5 -0.5]
	q = quantise_int8(x)
	@assert q.codes isa Matrix{Int8} && extrema(q.codes) == (-128, 127)
	@assert q.scale == [Float32(3 / 255)] && q.zero_point == Int32[-43]
	x̂ = dequantise(q)
	@assert x̂ isa Matrix{Float32} && maximum(abs, x - x̂) <= q.scale[1] / 2 + 1.0f-6 "Within half a step"
	@assert x̂[1, 2] == 0 "0 comes back as 0"
	@assert sizeof(q.codes) == 6 && sizeof(x) == 24 "One byte a code, against four"
	println("  ✓ One range for the matrix")
	rows = Float32[0.01 -0.02 0.03; 10 -20 30]
	tensor, row = quantise_int8(rows), quantise_int8(rows; per_row = true)
	@assert length(row.scale) == 2 && length(tensor.scale) == 1
	@assert relative_error(rows[1, :], dequantise(row)[1, :]) < 0.02 "The small row keeps its precision"
	@assert relative_error(rows[1, :], dequantise(tensor)[1, :]) > 0.5 "One range: the small row rounds to almost nothing"
	@assert sqnr(rows, dequantise(row)) > sqnr(rows, dequantise(tensor))
	println("  ✓ A range for each row")
	symmetric = quantise_int8(x; symmetric = true)
	@assert symmetric.zero_point == Int32[0] && maximum(abs, symmetric.codes) == 127
	@assert try quantise_int8(zeros(Float32, 2, 2, 2); per_row = true); false catch e; e isa ArgumentError end
	@assert try QuantisedArray(zeros(Int8, 3, 2), Float32[1, 1], Int32[0, 0]); false catch e; e isa DimensionMismatch end
	@assert relative_error(Float32[3, 4], Float32[3, 4]) == 0 && isinf(sqnr(Float32[3, 4], Float32[3, 4]))
	println("  ✓ Symmetric codes, and the errors refused")
	println("✅ Quantised arrays work correctly!")
end

test_unit_quantise_int8()

function test_unit_integer_matmul()
	println("🧪 Unit Test: Multiplying Codes...")
	rng = Xoshiro(1)
	A, B = rand(rng, Int8, 5, 40), rand(rng, Int8, 40, 3)
	for a_zero in (Int32[7], Int32[-3, 0, 12, -128, 127])
		expected = (Float64.(A) .- a_zero) * (Float64.(B) .- 5)
		@assert integer_matmul(A, a_zero, B, 5) == round.(Int32, expected)
	end
	@assert integer_matmul(fill(Int8(-128), 1, 2), Int32[127], fill(Int8(127), 2, 1), -128) == fill(Int32(-2 * 255^2), 1, 1)
	@assert eltype(integer_matmul(A, Int32[0], B, 0)) == Int32
	@assert try integer_matmul(A, Int32[0], A, 0); false catch e; e isa DimensionMismatch end
	@assert try integer_matmul(A, Int32[0, 0], B, 0); false catch e; e isa DimensionMismatch end
	println("✅ Multiplying codes works correctly!")
end

test_unit_integer_matmul()

function test_unit_quantised_linear()
	println("🧪 Unit Test: QuantisedLinear...")
	layer = Linear(64 => 32, relu)
	ps, st = setup(Xoshiro(2), layer)
	x = randn(Xoshiro(3), Float32, 64, 16)
	y, _ = layer(x, ps, st)
	qlayer, qps = quantise(layer, ps)
	@assert qlayer isa QuantisedLinear && qps.input === nothing && qps.weight.codes isa Matrix{Int8}
	ŷ, _ = qlayer(x, qps, st)
	@assert size(ŷ) == size(y) && relative_error(y, ŷ) < 0.01 "Weights alone: $(relative_error(y, ŷ))"
	println("  ✓ Weights in Int8, arithmetic in Float32")
	clayer, cps = quantise(layer, ps; input_range = extrema(x))
	c, _ = clayer(x, cps, st)
	@assert relative_error(y, c) < 0.03 "Weights and inputs: $(relative_error(y, c))"
	println("  ✓ Weights and inputs in Int8, an integer product")
	@assert parameter_bytes(ps) == 4 * (64 * 32 + 32) == 8320
	@assert parameter_bytes(qps) == 64 * 32 + 4 + 4 + 4 * 32 == 2184 "Codes, one scale, one zero point, the bias"
	@assert parameter_bytes(cps) == 2184 + 8 == 2192 "And the input's scale and zero point"
	@assert parameter_count(qlayer) == parameter_count(layer)
	@assert try qlayer(randn(Float32, 63, 2), qps, st); false catch e; e isa DimensionMismatch end
	println("  ✓ Bytes, parameters, and a wrong input")
	println("✅ QuantisedLinear works correctly!")
end

test_unit_quantised_linear()

function test_unit_quantise_model()
	println("🧪 Unit Test: Calibration and a Whole Model...")
	model = Sequential(Linear(16 => 32), relu, Linear(32 => 4))
	ps, st = setup(Xoshiro(4), model)
	batches = [randn(Xoshiro(5), Float32, 16, 8), 3 .* randn(Xoshiro(6), Float32, 16, 8)]
	ranges = input_ranges(model, ps, st, batches)
	@assert ranges[1] == extrema(reduce(hcat, batches)) && ranges[2] === nothing
	@assert ranges[3][1] == 0 && ranges[3][2] > 0 "After a ReLU"
	println("  ✓ The ranges of the inputs")
	x = randn(Xoshiro(7), Float32, 16, 20)
	y, _ = model(x, ps, st)
	for calibration in (nothing, batches), per_row in (false, true)
		qmodel, qps = quantise_model(model, ps, st; per_row, calibration)
		@assert qmodel.layers[1] isa QuantisedLinear && qmodel.layers[2] === relu && qmodel.layers[3] isa QuantisedLinear
		@assert (qps.layer_1.input === nothing) == (calibration === nothing)
		@assert length(qps.layer_1.weight.scale) == (per_row ? 32 : 1)
		ŷ, _ = qmodel(x, qps, st)
		@assert relative_error(y, ŷ) < 0.05 "$(calibration === nothing ? "W8" : "W8A8"), per_row = $(per_row)"
	end
	println("  ✓ A chain quantised, by weights alone and with inputs, by tensor and by row")
	println("✅ Calibration and a whole model work correctly!")
end

test_unit_quantise_model()

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_quantisation_parameters()
	test_unit_quantise_int8()
	test_unit_integer_matmul()
	test_unit_quantised_linear()
	test_unit_quantise_model()
	println("Running integration scenarios...")
	model = Sequential(Linear(128 => 256, relu), Linear(256 => 128, relu), Linear(128 => 10))
	ps, st = setup(Xoshiro(140), model)
	x = randn(Xoshiro(141), Float32, 128, 64)
	y, _ = model(x, ps, st)
	calibration = [randn(Xoshiro(142 + i), Float32, 128, 32) for i in 1:4]
	for per_row in (false, true), calibrated in (false, true)
		qmodel, qps = quantise_model(model, ps, st; per_row, calibration = calibrated ? calibration : nothing)
		ŷ, _ = qmodel(x, qps, st)
		@assert relative_error(y, ŷ) < 0.05
		@assert parameter_bytes(qps) < 0.3 * parameter_bytes(ps)
	end
	println("  ✓ A network of three layers, four ways, within 5% and under 30% of the bytes")
	@assert try quantise_int8(Float32[]); false catch e; e isa ArgumentError end
	@assert try quantise_int8(Float32[1, NaN]); false catch e; e isa ArgumentError end
	println("  ✓ Empty and non-finite arrays refused")
	println("🎉 ALL TESTS PASSED! Module 15 is complete.")
end

test_module()
