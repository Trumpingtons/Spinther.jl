# Written by scripts/build_course.jl from course/13_transformers.jl: edit that file, not this one.

using Random: Xoshiro

function test_unit_layernorm()
	println("🧪 Unit Test: Layer Normalisation...")
	x = randn(Xoshiro(1), Float32, 8, 5, 3) .* 4 .+ 2
	y = layernorm(x, ones(Float32, 8), zeros(Float32, 8))
	@assert size(y) == size(x)
	@assert all(abs.(sum(y; dims = 1) ./ 8) .< 1e-5) "Each column of mean 0"
	@assert all(abs.(sqrt.(sum(abs2, y; dims = 1) ./ 8) .- 1) .< 1e-3) "And of standard deviation 1"
	scale, bias = collect(Float32, 1:8), fill(0.5f0, 8)
	@assert layernorm(x, scale, bias) ≈ scale .* y .+ bias "Scaled and shifted, feature by feature"
	@assert layernorm(Float32[1 5; 2 6; 3 7; 4 8], ones(Float32, 4), zeros(Float32, 4))[:, 1] ≈
		Float32[-1.3416, -0.4472, 0.4472, 1.3416] "The example"
	println("  ✓ Normalised down each column")
	x, scale, bias = randn(Xoshiro(2), 4, 3), randn(Xoshiro(3), 4), randn(Xoshiro(4), 4)
	weights = randn(Xoshiro(5), 4, 3)
	loss(x, scale, bias) = sum(weights .* layernorm(x, scale, bias; epsilon = 1e-5))
	_, pullback = rrule(layernorm, x, scale, bias; epsilon = 1e-5)
	Δx, Δscale, Δbias = pullback(weights)
	for (gradient, argument) in ((Δx, 1), (Δscale, 2), (Δbias, 3))
		arguments = [copy(x), copy(scale), copy(bias)]
		for i in eachindex(arguments[argument])
			up, down = deepcopy(arguments), deepcopy(arguments)
			up[argument][i] += 1e-6
			down[argument][i] -= 1e-6
			@assert abs((loss(up...) - loss(down...)) / 2e-6 - gradient[i]) < 1e-6 "Argument $argument, element $i"
		end
	end
	println("  ✓ The rule, against finite differences")
	println("✅ Layer normalisation works correctly!")
end

test_unit_layernorm()

function test_unit_mlp()
	println("🧪 Unit Test: The Feed-Forward Network...")
	mlp = MLP(64)
	ps, st = setup(Xoshiro(6), mlp)
	@assert mlp.hidden == 256 && size(ps.up.weight) == (256, 64) && size(ps.down.weight) == (64, 256)
	@assert parameter_count(mlp) == 8 * 64^2 + 5 * 64
	@assert MLP(64; hidden = 128).hidden == 128
	x = randn(Xoshiro(7), Float32, 64, 10, 2)
	ps.up.bias .= randn(Xoshiro(8), Float32, 256)
	ps.down.bias .= randn(Xoshiro(9), Float32, 64)
	y, _ = mlp(x, ps, st)
	@assert size(y) == (64, 10, 2)
	h = ps.up.weight * reshape(x, 64, :) .+ ps.up.bias
	h = h ./ (1 .+ exp.(-1.702f0 .* h))
	@assert isapprox(y, reshape(ps.down.weight * h .+ ps.down.bias, 64, 10, 2); atol = 1e-4) "W₂ GELU(W₁x + b₁) + b₂"
	println("✅ The feed-forward network works correctly!")
end

test_unit_mlp()

function test_unit_transformer_block()
	println("🧪 Unit Test: The Transformer Block...")
	block = TransformerBlock(64; heads = 4)
	ps, st = setup(Xoshiro(10), block)
	@assert keys(ps) == (:norm1, :attention, :norm2, :mlp)
	@assert parameter_count(block) == 2 * 128 + 4 * (64^2 + 64) + 8 * 64^2 + 5 * 64
	@assert TransformerBlock(128; heads = 8, hidden = 256).mlp.hidden == 256
	x = randn(Xoshiro(11), Float32, 64, 8, 2)
	for norm in (ps.norm1, ps.norm2)
		norm.scale .= 1 .+ 0.1f0 .* randn(Xoshiro(12), Float32, 64)
		norm.bias .= 0.1f0 .* randn(Xoshiro(13), Float32, 64)
	end
	mask = causal_mask(8)
	y, _ = block(x, ps, st; mask)
	@assert size(y) == (64, 8, 2)
	h = x .+ first(block.attention(layernorm(x, ps.norm1.scale, ps.norm1.bias), ps.attention, st; mask))
	expected = h .+ first(block.mlp(layernorm(h, ps.norm2.scale, ps.norm2.bias), ps.mlp, st))
	@assert isapprox(y, expected; atol = 1e-4) "h + MLP(LN₂(h)), h = x + MHA(LN₁(x))"
	println("  ✓ Pre-norm, two residual additions")
	changed = copy(x)
	changed[:, 8, :] = 5 .* randn(Xoshiro(14), Float32, 64, 2)
	@assert isapprox(first(block(changed, ps, st; mask))[:, 1:7, :], y[:, 1:7, :]; atol = 1e-5) "No leak from the future"
	@assert !isapprox(first(block(changed, ps, st))[:, 1:7, :], first(block(x, ps, st))[:, 1:7, :]) "Without the mask, a leak"
	println("  ✓ The causal mask holds through the block")
	println("✅ The transformer block works correctly!")
end

test_unit_transformer_block()

function test_unit_gpt()
	println("🧪 Unit Test: The Language Model...")
	model = GPT(50 => 32; layers = 2, heads = 4, max_length = 16)
	ps, st = setup(Xoshiro(15), model)
	@assert keys(ps) == (:embedding, :blocks, :norm, :head) && length(ps.blocks) == 2
	@assert parameter_count(model) == 50 * 32 + 16 * 32 + 2 * parameter_count(TransformerBlock(32; heads = 4)) +
		64 + 32 * 50 + 50
	ids = rand(Xoshiro(16), 1:50, 10, 3)
	logits, _ = model(ids, ps, st)
	@assert size(logits) == (50, 10, 3) && size(first(model(ids[:, 1], ps, st))) == (50, 10)
	@assert first(model(ids[:, 1], ps, st)) ≈ logits[:, :, 1] "One sequence, (T,)"
	println("  ✓ Logits (V, T, B)")
	changed = copy(ids)
	changed[10, :] .= 1
	@assert first(model(changed, ps, st))[:, 1:9, :] ≈ logits[:, 1:9, :] "The causal mask, through the model"
	println("  ✓ No later token changes an earlier logit")
	loss = next_token_loss(logits, ids)
	@assert loss ≈ cross_entropy_loss(reshape(logits[:, 1:9, :], 50, :), vec(ids[2:10, :]))
	@assert abs(loss - log(50)) < 1 "Untrained: near log V = $(round(log(50); digits = 2)), got $loss"
	_, (gradient,) = value_and_gradient(p -> next_token_loss(first(model(ids, p, st)), ids), ps)
	@assert all(any(!iszero, g) for g in (gradient.head.weight, gradient.norm.scale, gradient.blocks[1].mlp.up.weight,
		gradient.blocks[2].attention.query.weight, gradient.embedding.token.weight)) "Every part gets a gradient"
	println("  ✓ The loss, and a gradient for every part")
	println("✅ The language model works correctly!")
end

test_unit_gpt()

"""A model for the tests: logits of 10 tokens, with token 7 far the most likely, for every position."""
struct SevensModel <: Layer end

function (model::SevensModel)(ids, ps, st)
	logits = zeros(Float32, 10, size(ids)...)
	logits[7, ntuple(_ -> :, ndims(ids))...] .= 10
	return logits, st
end

function test_unit_generation()
	println("🧪 Unit Test: Generation and Sampling...")
	logits = Float32[1, 2, 3, 4, 5]
	@assert sample_next_token(Xoshiro(1), logits; temperature = 0) == 5 "Greedy"
	for temperature in (0.5, 1.0, 2.0)
		rng = Xoshiro(17)
		counts = zeros(Int, 5)
		for _ in 1:20_000
			counts[sample_next_token(rng, logits; temperature)] += 1
		end
		p = exp.(logits ./ temperature) ./ sum(exp.(logits ./ temperature))
		@assert all(abs.(counts ./ 20_000 .- p) .< 0.015) "τ = $temperature: $(counts ./ 20_000) against $p"
	end
	@assert all(sample_next_token(Xoshiro(2), Float32[0, 100, 0]; temperature = 0.01) == 2 for _ in 1:10) "Small τ"
	@assert try sample_next_token(Xoshiro(1), logits; temperature = -1); false catch e; e isa ArgumentError end
	println("  ✓ Greedy, and samples at the tempered probabilities")
	tokens = generate(SevensModel(), NamedTuple(), NamedTuple(), [1, 2, 3]; max_new_tokens = 4, temperature = 0)
	@assert tokens == [1, 2, 3, 7, 7, 7, 7] "The prompt, then the model's choices"
	@assert generate(SevensModel(), NamedTuple(), NamedTuple(), [4]; max_new_tokens = 0) == [4]
	println("  ✓ The generation loop")
	println("✅ Generation and sampling work correctly!")
end

test_unit_generation()

"""Windows of `length` tokens of `stream`, starting at the positions `starts`: a matrix `(length, B)`."""
windows(stream, starts, length) = reduce(hcat, [stream[s:(s + length - 1)] for s in starts])

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_layernorm()
	test_unit_mlp()
	test_unit_transformer_block()
	test_unit_gpt()
	test_unit_generation()
	println("Running integration scenarios...")
	text = repeat("the cat sat on the mat. ", 20)
	tokeniser = build_vocabulary!(CharTokeniser(), [text])
	V = vocabulary_size(tokeniser)
	stream = encode(tokeniser, text)
	model = GPT(V => 32; layers = 2, heads = 4, max_length = 32)
	ps, st = setup(Xoshiro(50), model)
	optimiser = setup(Adam(0.01f0), ps)
	rng = Xoshiro(51)
	losses = Float32[]
	for _ in 1:40
		ids = windows(stream, rand(rng, 1:(length(stream) - 24), 8), 24)
		loss, (gradient,) = value_and_gradient(p -> next_token_loss(first(model(ids, p, st)), ids), ps)
		update!(optimiser, ps, gradient)
		push!(losses, loss)
	end
	@assert abs(losses[1] - log(V)) < 1 "Untrained, near log V"
	@assert sum(losses[(end - 4):end]) / 5 < 0.5 * log(V) "Trained: $(losses[1]) → $(losses[end])"
	println("  ✓ Trained: the loss fell from ", round(losses[1]; digits = 2), " to ", round(losses[end]; digits = 2))
	prompt = encode(tokeniser, "the ")
	tokens = generate(model, ps, st, prompt; max_new_tokens = 10, rng = Xoshiro(52))
	@assert length(tokens) == 14 && tokens[1:4] == prompt && all(in(1:V), tokens)
	println("  ✓ Generation keeps the prompt and gives tokens of the vocabulary")
	println("🎉 ALL TESTS PASSED! Module 13 is complete.")
end

test_module()
