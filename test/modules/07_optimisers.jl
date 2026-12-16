# Written by scripts/build_course.jl from course/07_optimisers.jl: edit that file, not this one.

using Random: Xoshiro

function test_unit_sgd()
	println("🧪 Unit Test: SGD...")
	x, dx = Float32[1, 2], Float32[0.1, 0.2]
	state, step = apply!(SGD(0.1), init(SGD(0.1), x), x, dx)
	@assert state === nothing && step ≈ Float32[0.01, 0.02] "x - 0.1 × [0.1, 0.2]"
	@assert eltype(step) == Float32 "A Float32 step for Float32 weights"
	println("  ✓ A plain step")
	rule = SGD(0.1; momentum = 0.9)
	velocity = init(rule, x)
	@assert velocity == zeros(Float32, 2) "The velocity starts at zero"
	velocity, step = apply!(rule, velocity, x, dx)
	@assert step ≈ Float32[0.01, 0.02] "The first step: v = g"
	kept = velocity
	velocity, step = apply!(rule, velocity, x, dx)
	@assert velocity ≈ Float32[0.19, 0.38] && step ≈ Float32[0.019, 0.038] "The second: v = 0.9 × [0.1, 0.2] + [0.1, 0.2]"
	@assert velocity === kept "The velocity is changed in place"
	println("  ✓ Momentum")
	_, step = apply!(SGD(0.1; weight_decay = 0.01), nothing, x, dx)
	@assert step ≈ 0.1f0 .* Float32[0.11, 0.22] "The gradient plus 0.01 × [1, 2]"
	println("  ✓ Weight decay")
	@assert try SGD(-0.1); false catch error; error isa ArgumentError end "A negative learning rate is refused"
	@assert try SGD(0.1; momentum = 1); false catch error; error isa ArgumentError end "A momentum of one is refused"
	println("  ✓ Hyperparameters checked")
	println("✅ SGD works correctly!")
end

test_unit_sgd()

function test_unit_adam_moments()
	println("🧪 Unit Test: Adam's Moments...")
	x, dx = Float32[1, 2], Float32[0.1, 0.2]
	state = init(Adam(0.01), x)
	@assert state.m == zeros(Float32, 2) && state.v == zeros(Float32, 2) && state.t == 0 "Zeros, and no step yet"
	@assert state.m !== state.v "Two arrays, not one"
	m, v = state.m, state.v
	state, m̂, v̂ = update_moments!(Adam(0.01), state, dx)
	@assert state.m ≈ Float32[0.01, 0.02] && state.v ≈ Float32[1.0f-5, 4.0f-5] "m = 0.1 g, v = 0.001 g²"
	@assert m̂ ≈ dx && isapprox(v̂, dx .^ 2; rtol = 1.0f-3) "Corrected, the gradient and its square"
	@assert state.t == 1 && state.m === m && state.v === v "One step, counted; the moments changed in place"
	println("  ✓ The first step")
	state, m̂, v̂ = update_moments!(Adam(0.01), state, dx)
	@assert state.t == 2 && m̂ ≈ dx "A steady gradient stays the gradient, corrected"
	println("  ✓ The second")
	_, m̂W, v̂W = update_moments!(AdamW(0.01), init(AdamW(0.01), x), dx)
	@assert m̂W ≈ dx && isapprox(v̂W, dx .^ 2; rtol = 1.0f-3) "AdamW's moments are Adam's"
	println("  ✓ AdamW alike")
	@assert try Adam(; betas = (1, 0.999)); false catch error; error isa ArgumentError end "β₁ = 1 is refused"
	println("✅ Adam's moments work correctly!")
end

test_unit_adam_moments()

function test_unit_adam()
	println("🧪 Unit Test: Adam...")
	rule = Adam(0.01)
	x = Float32[1, 2]
	state, step = apply!(rule, init(rule, x), x, Float32[0.1, -20])
	@assert isapprox(step, Float32[0.01, -0.01]; rtol = 1.0f-4) "Both weights move by the learning rate"
	@assert state.t == 1
	println("  ✓ A step of the learning rate, at any scale of gradient")
	state, step = apply!(rule, state, x, Float32[0.1, -20])
	@assert state.t == 2 && isapprox(step, Float32[0.01, -0.01]; rtol = 1.0f-4) "A steady gradient, the same step"
	println("  ✓ A second step")
	decayed = Adam(0.01; weight_decay = 0.5)
	_, plain = apply!(rule, init(rule, x), x, Float32[0.1, 0.2])
	_, with_decay = apply!(decayed, init(decayed, x), x, Float32[-0.1, 0.2])
	@assert with_decay[1] > 0 && plain[1] > 0 "The decay, 0.5 × 1, outweighs a gradient of -0.1"
	println("  ✓ Weight decay, added to the gradient")
	println("✅ Adam works correctly!")
end

test_unit_adam()

function test_unit_adamw()
	println("🧪 Unit Test: AdamW...")
	x, dx = Float32[2], Float32[1]
	decoupled = AdamW(0.1; betas = (0, 0), weight_decay = 0.5)
	coupled = Adam(0.1; betas = (0, 0), weight_decay = 0.5)
	_, step = apply!(decoupled, init(decoupled, x), x, dx)
	@assert step ≈ Float32[0.2] "AdamW: 0.1 × (1 + 0.5 × 2)"
	_, step = apply!(coupled, init(coupled, x), x, dx)
	@assert step ≈ Float32[0.1] "Adam: (1 + 1) / √(1 + 1)², the decay divided away"
	println("  ✓ The decay kept by AdamW, lost by Adam")
	x, dx = Float32[1, 2], Float32[0.1, 0.2]
	_, adam = apply!(Adam(0.01), init(Adam(0.01), x), x, dx)
	_, adamw = apply!(AdamW(0.01; weight_decay = 0), init(AdamW(0.01), x), x, dx)
	@assert adam ≈ adamw "Without decay, AdamW is Adam"
	_, adamw = apply!(AdamW(0.01), init(AdamW(0.01), x), x, dx)
	@assert adamw ≈ adam .+ 0.01f0 .* 0.01f0 .* x "The default decay, 0.01, adds η λ x"
	println("  ✓ Without decay, Adam")
	println("✅ AdamW works correctly!")
end

test_unit_adamw()

function test_unit_setup()
	println("🧪 Unit Test: The Optimiser's State...")
	ps, _ = setup(Xoshiro(1), Sequential(Linear(4 => 3), tanh_activation, Linear(3 => 2)))
	state = setup(SGD(0.1; momentum = 0.9), ps)
	@assert keys(state) == keys(ps) && keys(state.layer_1) == (:weight, :bias) "The shape of the parameters"
	@assert state.layer_1.weight isa Leaf && size(state.layer_1.weight.state) == (3, 4) "A velocity of the weight's size"
	@assert state.layer_2 == NamedTuple() "A layer without parameters, nothing to keep"
	@assert setup(SGD(0.1), ps).layer_3.bias.state === nothing "Without momentum, no state"
	println("  ✓ A Leaf for each array")
	W = randn(Xoshiro(2), Float32, 2, 2)
	@assert setup(Adam(), (w = W, labels = [1, 2])).labels === nothing "Integers are not trained"
	@assert try setup(Adam(), (a = W, b = W)); false catch error; error isa ArgumentError end "A shared array is refused"
	println("  ✓ Integers left out, a shared array refused")
	println("✅ The optimiser's state works correctly!")
end

test_unit_setup()

function test_unit_update()
	println("🧪 Unit Test: update!...")
	ps = (a = Float32[1, 2], b = Float32[3 4; 5 6])
	a, b = ps.a, ps.b
	state = setup(SGD(0.1), ps)
	@assert update!(state, ps, (a = Float32[1, 1], b = Float32[1 0; 0 1])) === ps
	@assert ps.a === a && a ≈ Float32[0.9, 1.9] && b ≈ Float32[2.9 4; 5 5.9] "Every array, in place"
	println("  ✓ Every array, one step, in place")
	state = setup(Adam(0.01), ps)
	update!(state, ps, (a = Float32[1, 1], b = nothing))
	@assert state.a.state.t == 1 && state.b.state.t == 0 && b ≈ Float32[2.9 4; 5 5.9] "No gradient, no step, no count"
	println("  ✓ A gradient of nothing")
	@assert try update!(state, ps, (a = Float32[1, 1, 1], b = nothing)); false catch error; error isa DimensionMismatch end
	println("  ✓ A gradient of the wrong size refused")
	println("✅ update! works correctly!")
end

test_unit_update()

function test_unit_checkpoint()
	println("🧪 Unit Test: Resuming from a Checkpoint...")
	gradients = [randn(Xoshiro(3 + k), Float32, 3, 2) for k in 1:5]
	ps = (w = randn(Xoshiro(3), Float32, 3, 2),)
	state = setup(Adam(0.01), ps)
	for k in 1:3
		update!(state, ps, (w = gradients[k],))
	end
	saved_state, saved_ps = deepcopy(state), deepcopy(ps)
	for k in 4:5
		update!(state, ps, (w = gradients[k],))
	end
	resumed = deepcopy(saved_ps)
	for k in 4:5
		update!(saved_state, resumed, (w = gradients[k],))
	end
	@assert resumed.w == ps.w "Resumed from the copy, the same weights to the last bit"
	println("  ✓ Resumed, the same run")
	restarted, fresh = deepcopy(saved_ps), setup(Adam(0.01), saved_ps)
	for k in 4:5
		update!(fresh, restarted, (w = gradients[k],))
	end
	@assert restarted.w != ps.w "Fresh moments, another run"
	println("  ✓ Without the optimiser's state, another run")
	println("✅ Checkpoints work correctly!")
end

test_unit_checkpoint()

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_sgd()
	test_unit_adam_moments()
	test_unit_adam()
	test_unit_adamw()
	test_unit_setup()
	test_unit_update()
	test_unit_checkpoint()
	println("Running integration scenarios...")
	x = randn(Xoshiro(40), Float32, 2, 64)
	y = sin.(x[1:1, :]) .+ 0.5f0 .* x[2:2, :] .^ 2
	model = Sequential(Linear(2 => 16, tanh_activation), Linear(16 => 1))
	for rule in (SGD(0.05; momentum = 0.9), Adam(0.01), AdamW(0.01))
		ps, st = setup(Xoshiro(41), model)
		loss_of(ps) = mse_loss(first(model(x, ps, st)), y)
		state = setup(rule, ps)
		before = loss_of(ps)
		for _ in 1:300
			update!(state, ps, gradient(loss_of, ps)[1])
		end
		after = loss_of(ps)
		@assert after < before / 10 "$(nameof(typeof(rule))): the loss falls tenfold, from $before to $after"
		println("  ✓ ", nameof(typeof(rule)), ": the loss from ", round(before; digits = 3), " to ",
			round(after; digits = 4), " in 300 steps")
	end
	println("🎉 ALL TESTS PASSED! Module 07 is complete.")
end

test_module()
