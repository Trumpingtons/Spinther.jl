# Written by scripts/build_course.jl from course/03_layers.jl: edit that file, not this one.

using Random: Xoshiro

function test_unit_linear_layer()
	println("🧪 Unit Test: Linear Layer...")
	rng = Xoshiro(3)
	layer = Linear(784 => 256)
	@assert layer.in_features == 784 && layer.out_features == 256 && layer.use_bias
	ps, st = setup(rng, layer)
	@assert size(ps.weight) == (256, 784) && size(ps.bias) == (256,) && eltype(ps.weight) == Float32
	spread = sqrt(sum(abs2, ps.weight) / length(ps.weight))
	expected = sqrt(1 / 784)
	@assert 0.95 * expected < spread < 1.05 * expected "Weight scale $(spread), not close to sqrt(1/784) = $(expected)"
	@assert all(iszero, ps.bias) "Biases start at zero"
	@assert st == NamedTuple()
	x = randn(rng, Float32, 784, 32)
	y, st_after = layer(x, ps, st)
	@assert size(y) == (256, 32) && y ≈ ps.weight * x .+ ps.bias
	@assert st_after == st
	ps_no_bias, _ = setup(rng, Linear(10 => 5; bias = false))
	@assert keys(ps_no_bias) == (:weight,)
	with_relu = Linear(3 => 2, relu)
	ps_relu = (weight = Float32[1 -1 0; -1 1 0], bias = Float32[0.5, -0.5])
	@assert first(with_relu(Float32[2, 1, 7], ps_relu, NamedTuple())) == Float32[1.5, 0]
	@assert sprint(show, with_relu) == "Linear(3 => 2, relu)"
	println("✅ Linear layer works correctly!")
end

test_unit_linear_layer()

function test_unit_edge_cases_linear()
	println("🧪 Unit Test: Linear Edge Cases...")
	rng = Xoshiro(4)
	layer = Linear(10 => 5)
	ps, st = setup(rng, layer)
	@assert size(first(layer(randn(rng, Float32, 10), ps, st))) == (5,) "One sample, a vector"
	@assert size(first(layer(randn(rng, Float32, 10, 1), ps, st))) == (5, 1) "A batch of one"
	@assert size(first(layer(zeros(Float32, 10, 0), ps, st))) == (5, 0) "An empty batch"
	large = (weight = fill(100.0f0, 5, 10), bias = zeros(Float32, 5))
	@assert first(layer(ones(Float32, 10), large, st)) == fill(1000.0f0, 5) "Ten inputs of 1 times ten weights of 100"
	wrong_size = try
		layer(randn(rng, Float32, 7, 4), ps, st)
		false
	catch error
		error isa DimensionMismatch && occursin("expects 10 features", sprint(showerror, error))
	end
	@assert wrong_size "An input of 7 features must be refused by a layer of 10"
	no_bias = Linear(10 => 5; bias = false)
	ps_no_bias, _ = setup(rng, no_bias)
	x = randn(rng, Float32, 10, 4)
	@assert first(no_bias(x, ps_no_bias, st)) ≈ ps_no_bias.weight * x
	println("✅ Edge cases handled correctly!")
end

test_unit_edge_cases_linear()

function test_unit_parameter_count_linear()
	println("🧪 Unit Test: Linear Parameter Count...")
	@assert parameter_count(Linear(10 => 5)) == 55
	@assert parameter_count(Linear(10 => 5; bias = false)) == 50
	@assert parameter_count(Linear(784 => 256)) == 200_960
	ps, _ = setup(Xoshiro(5), Linear(10 => 5))
	arrays = parameter_arrays(ps)
	@assert length(arrays) == 2 && arrays[1] === ps.weight && arrays[2] === ps.bias
	@assert sum(length, arrays) == parameter_count(Linear(10 => 5))
	println("✅ Parameter count works correctly!")
end

test_unit_parameter_count_linear()

function test_unit_should_apply_dropout()
	println("🧪 Unit Test: Dropout Decision Logic...")
	@assert should_apply_dropout(Dropout(0.5), true) === true "Dropout(0.5) applies while training"
	@assert should_apply_dropout(Dropout(0.5), false) === false "Dropout does not apply at inference"
	@assert should_apply_dropout(Dropout(0.0), true) === false "Dropout(0) never applies: there is nothing to drop"
	@assert should_apply_dropout(Dropout(1.0), true) === true "Dropout(1) applies while training"
	@assert should_apply_dropout(Dropout(1.0), false) === false "Even Dropout(1) does not apply at inference"
	println("✅ Dropout decision logic works correctly!")
end

test_unit_should_apply_dropout()

function test_unit_dropout_mask()
	println("🧪 Unit Test: Dropout Mask Generation...")
	mask = dropout_mask(Xoshiro(7), Dropout(0.5), (1000,))
	@assert size(mask) == (1000,) && eltype(mask) == Float32
	@assert Set(mask) ⊆ Set(Float32[0, 2]) "The values of the mask are 0 and 1 / (1 - 0.5) = 2"
	standard_error = sqrt(1000 * 0.5 * 0.5)
	@assert 500 - 3standard_error < count(!iszero, mask) < 500 + 3standard_error
	mask_30 = dropout_mask(Xoshiro(8), Dropout(0.3), (2000,))
	@assert all(v -> v ≈ 1 / 0.7, filter(!iszero, mask_30)) "Kept values are 1 / (1 - 0.3)"
	@assert 0.6 < count(!iszero, mask_30) / 2000 < 0.8
	@assert all(iszero, dropout_mask(Xoshiro(9), Dropout(1.0), (100,))) "Dropout(1) drops everything, with no NaN"
	@assert dropout_mask(Xoshiro(10), Dropout(0.5), (3, 4)) == dropout_mask(Xoshiro(10), Dropout(0.5), (3, 4))
	println("✅ Dropout mask generation works correctly!")
end

test_unit_dropout_mask()

function test_unit_dropout_layer()
	println("🧪 Unit Test: Dropout Layer...")
	@assert Dropout(0.5).p == 0.5f0 && Dropout().p == 0.5f0
	refused(p) = try
		Dropout(p)
		false
	catch error
		error isa ArgumentError
	end
	@assert refused(-0.1) && refused(1.1) "A probability outside [0, 1] must be refused"
	dropout = Dropout(0.5)
	ps, st = setup(Xoshiro(7), dropout)
	@assert ps == NamedTuple() && parameter_count(dropout) == 0 "Dropout has no parameters"
	@assert st.training === true && st.rng isa Xoshiro
	x = Float32[1, 2, 3, 4]
	@assert first(dropout(x, ps, testmode(st))) === x "At inference, the input itself"
	_, st_zero = setup(Xoshiro(7), Dropout(0.0))
	@assert first(Dropout(0.0)(x, ps, st_zero)) == x
	_, st_full = setup(Xoshiro(7), Dropout(1.0))
	@assert all(iszero, first(Dropout(1.0)(x, ps, st_full)))
	ones_in = ones(Float32, 1000)
	y, st_next = dropout(ones_in, ps, st)
	standard_error = sqrt(1000 * 0.5 * 0.5)
	@assert 500 - 3standard_error < count(!iszero, y) < 500 + 3standard_error
	@assert all(==(2.0f0), filter(!iszero, y)) "Kept values are scaled by 1 / (1 - 0.5) = 2"
	@assert first(dropout(ones_in, ps, st)) == y "The same state gives the same mask"
	@assert first(dropout(ones_in, ps, st_next)) != y "The state returned gives a new mask"
	println("✅ Dropout layer works correctly!")
end

test_unit_dropout_layer()

function test_unit_sequential()
	println("🧪 Unit Test: Sequential...")
	model = Sequential(Linear(4 => 3, relu), Dropout(0.5), Linear(3 => 2), softmax)
	ps, st = setup(Xoshiro(11), model)
	@assert keys(ps) == (:layer_1, :layer_2, :layer_3, :layer_4)
	@assert size(ps.layer_1.weight) == (3, 4) && ps.layer_2 == NamedTuple() && ps.layer_4 == NamedTuple()
	@assert parameter_count(model) == 4 * 3 + 3 + 3 * 2 + 2 == sum(length, parameter_arrays(ps))
	@assert st.layer_2.training === true
	x = randn(Xoshiro(12), Float32, 4, 5)
	y, st_after = model(x, ps, testmode(st))
	by_hand = softmax(ps.layer_3.weight * relu(ps.layer_1.weight * x .+ ps.layer_1.bias) .+ ps.layer_3.bias)
	@assert size(y) == (2, 5) && y ≈ by_hand "At inference, the chain is its layers called by hand"
	@assert st_after.layer_2.training === false
	@assert first(model(x, ps, st)) != y "While training, dropout changes the output"
	nested = Sequential(Linear(4 => 4), Sequential(Dropout(0.1), Linear(4 => 2)))
	ps_nested, st_nested = setup(Xoshiro(13), nested)
	@assert testmode(st_nested).layer_2.layer_1.training === false
	@assert trainmode(testmode(st_nested)) == st_nested
	twice = Linear(3 => 3)
	ps_twice, _ = setup(Xoshiro(14), Sequential(twice, twice))
	@assert ps_twice.layer_1.weight != ps_twice.layer_2.weight "Each place of a layer gets its own parameters"
	@assert sprint(show, model) == "Sequential(Linear(4 => 3, relu), Dropout(0.5), Linear(3 => 2), softmax)"
	println("✅ Sequential works correctly!")
end

test_unit_sequential()

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_linear_layer()
	test_unit_edge_cases_linear()
	test_unit_parameter_count_linear()
	test_unit_should_apply_dropout()
	test_unit_dropout_mask()
	test_unit_dropout_layer()
	test_unit_sequential()
	println("Running integration scenarios...")
	layers = (Linear(784 => 128), relu, Dropout(0.5), Linear(128 => 64), relu, Dropout(0.3), Linear(64 => 10))
	model = Sequential(layers...)
	ps, st = setup(Xoshiro(21), model)
	x = randn(Xoshiro(22), Float32, 784, 16)
	# By hand, each layer with its own parameters and state, as the chain calls them
	h = x
	for (i, layer) in enumerate(layers)
		h, _ = apply(layer, h, ps[i], st[i])
	end
	y, _ = model(x, ps, st)
	@assert size(y) == (10, 16) && y == h "The chain computes what its layers compute by hand"
	@assert parameter_count(model) == 784 * 128 + 128 + 128 * 64 + 64 + 64 * 10 + 10 == 109_386
	@assert length(parameter_arrays(ps)) == 6 "Three weights and three biases"
	y_test, _ = model(x, ps, testmode(st))
	reference = ps.layer_7.weight * max.(0, ps.layer_4.weight * max.(0, ps.layer_1.weight * x .+ ps.layer_1.bias) .+
		ps.layer_4.bias) .+ ps.layer_7.bias
	@assert y_test ≈ reference "At inference, the network is Julia's own arithmetic"
	@assert first(model(x, ps, testmode(st))) == y_test "Inference is repeatable"
	println("🎉 ALL TESTS PASSED! Module 03 is complete.")
end

test_module()
