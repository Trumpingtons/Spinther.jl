# Written by scripts/build_course.jl from course/18_memoisation.jl: edit that file, not this one.

using Random: Xoshiro

function test_unit_kv_cache()
	println("🧪 Unit Test: The Cache...")
	model = GPT(30 => 32; layers = 2, heads = 4, max_length = 16)
	cache = KVCache(model)
	@assert length(cache.keys) == length(cache.values) == 2 && size(cache.keys[1]) == (8, 16, 4, 1)
	@assert cache.length == 0 && cache_bytes(cache) == kv_cache_bytes(2, 4, 8, 16) == 2 * 2 * 4 * 16 * 8 * 4 == 8192
	@assert kv_cache_bytes(12, 12, 64, 1024) == 75_497_472 "GPT-2 small, Float32"
	@assert kv_cache_bytes(12, 12, 64, 1024; batch = 8, bytes_per_number = 2) == 4 * 75_497_472
	@assert size(KVCache(model; batch = 3, max_length = 10).keys[2]) == (8, 10, 4, 3)
	cache.length = 5
	@assert reset!(cache).length == 0
	println("  ✓ Sizes, bytes and reset!")
	@assert causal_offset_mask(0, 5) == causal_mask(5) "No tokens before: the causal mask"
	@assert causal_offset_mask(2, 2) == BitMatrix([1 1; 1 1; 1 1; 0 1])
	@assert causal_offset_mask(7, 1) == trues(8, 1) "One new token sees every key"
	@assert try causal_offset_mask(3, 0); false catch e; e isa ArgumentError end
	@assert try KVCache(0, 1, 1, 1); false catch e; e isa ArgumentError end
	println("  ✓ The shifted mask")
	println("✅ The cache works correctly!")
end

test_unit_kv_cache()

function test_unit_cached_attention()
	println("🧪 Unit Test: Attention with a Cache...")
	layer = MultiHeadAttention(16; heads = 4)
	ps, st = setup(Xoshiro(1), layer)
	x = randn(Xoshiro(2), Float32, 16, 6, 2)
	full, _ = layer(x, ps, st; mask = causal_mask(6))
	cache = KVCache(1, 4, 4, 8; batch = 2)
	first_four = cached_attention!(cache, 1, layer, ps, x[:, 1:4, :])
	@assert cache.length == 0 "cached_attention! leaves the length to cached_forward!"
	cache.length = 4
	@assert first_four ≈ full[:, 1:4, :]
	for t in 5:6
		y = cached_attention!(cache, 1, layer, ps, x[:, t:t, :])
		cache.length += 1
		@assert y ≈ full[:, t:t, :] "Token $(t), alone, against the cache"
	end
	@assert cache.keys[1][:, 7:8, :, :] == zeros(Float32, 4, 2, 4, 2) "Nothing written past the tokens"
	println("  ✓ Four together, then one by one: the outputs of the full pass")
	@assert try cached_attention!(cache, 1, layer, ps, x[:, 1:3, :]); false catch e; e isa ArgumentError end
	@assert try cached_attention!(cache, 1, layer, ps, x[:, 1:1, 1:1]); false catch e; e isa DimensionMismatch end
	println("  ✓ A full cache and a wrong batch refused")
	println("✅ Attention with a cache works correctly!")
end

test_unit_cached_attention()

function test_unit_generate_cached()
	println("🧪 Unit Test: A Model with a Cache, and Generation...")
	model = GPT(30 => 32; layers = 2, heads = 4, max_length = 12)
	ps, st = setup(Xoshiro(3), model)
	for ids in (rand(Xoshiro(4), 1:30, 9), rand(Xoshiro(5), 1:30, 9, 2))
		full, _ = model(ids, ps, st)
		cache = KVCache(model; batch = size(ids, 2))
		prefill = cached_forward!(model, ps, st, ids[1:5, :], cache)
		@assert cache.length == 5 && prefill ≈ full[:, 1:5, :]
		for t in 6:9
			@assert cached_forward!(model, ps, st, ids[t:t, :], cache) ≈ full[:, t:t, :] "Token $(t)"
		end
		@assert cache.length == 9
	end
	println("  ✓ The logits of the full pass, from the prefill and one token at a time, for one and two sequences")
	prompt = [3, 14, 15]
	@assert generate_cached(model, ps, st, prompt; max_new_tokens = 9, temperature = 0) ==
		generate(model, ps, st, prompt; max_new_tokens = 9, temperature = 0) "Greedy"
	@assert generate_cached(model, ps, st, prompt; max_new_tokens = 9, rng = Xoshiro(6)) ==
		generate(model, ps, st, prompt; max_new_tokens = 9, rng = Xoshiro(6)) "Sampled, with the same random numbers"
	@assert generate_cached(model, ps, st, prompt; max_new_tokens = 0) == prompt
	println("  ✓ The tokens of Module 13's generate, greedy and sampled")
	@assert try generate_cached(model, ps, st, prompt; max_new_tokens = 11); false catch e; e isa ArgumentError end
	@assert try generate_cached(model, ps, st, Int[]); false catch e; e isa ArgumentError end
	println("  ✓ A text longer than the model's positions, and an empty prompt, refused")
	println("✅ A model with a cache, and generation, work correctly!")
end

test_unit_generate_cached()

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_kv_cache()
	test_unit_cached_attention()
	test_unit_generate_cached()
	println("Running integration scenarios...")
	model = GPT(12 => 16; layers = 2, heads = 2, max_length = 24)
	ps, st = setup(Xoshiro(40), model)
	stream = repeat(collect(1:12), 4)
	optimiser = setup(Adam(0.01f0), ps)
	for step in 1:30
		ids = reshape(stream[step % 12 .+ (1:16)], 16, 1)
		_, (gradient,) = value_and_gradient(p -> next_token_loss(first(model(ids, p, st)), ids), ps)
		update!(optimiser, ps, gradient)
	end
	cache = KVCache(model)
	for (prompt, seed) in (([1, 2, 3], 41), ([7], 42), ([5, 6, 7, 8, 9], 43))
		@assert generate_cached(model, ps, st, prompt; max_new_tokens = 15, temperature = 0, cache) ==
			generate(model, ps, st, prompt; max_new_tokens = 15, temperature = 0)
		@assert generate_cached(model, ps, st, prompt; max_new_tokens = 15, rng = Xoshiro(seed), cache) ==
			generate(model, ps, st, prompt; max_new_tokens = 15, rng = Xoshiro(seed))
	end
	println("  ✓ A trained model, three prompts, greedy and sampled, one cache reused: the same texts")
	println("🎉 ALL TESTS PASSED! Module 18 is complete.")
end

test_module()
