# Written by scripts/build_course.jl from course/12_attention.jl: edit that file, not this one.

using Random: Xoshiro

function test_unit_attention_scores()
	println("🧪 Unit Test: Attention Scores...")
	@assert attention_scores(ones(Float32, 4, 3), ones(Float32, 4, 2)) == fill(4.0f0, 2, 3) "(T_k, T_q), ones give d"
	Q = randn(Xoshiro(1), Float32, 5, 3, 2)
	K = randn(Xoshiro(2), Float32, 5, 4, 2)
	scores = attention_scores(Q, K)
	@assert size(scores) == (4, 3, 2) "(T_k, T_q, B)"
	@assert all(scores[j, i, b] ≈ sum(K[:, j, b] .* Q[:, i, b]) for j in 1:4, i in 1:3, b in 1:2) "Key j ⋅ query i"
	@assert size(attention_scores(randn(Float32, 5, 3, 2, 2), randn(Float32, 5, 3, 2, 2))) == (3, 3, 2, 2) "Heads"
	println("✅ Attention scores work correctly!")
end

test_unit_attention_scores()

function test_unit_scale_scores()
	println("🧪 Unit Test: Scaling the Scores...")
	@assert scale_scores(Float32[4 8], 16) == Float32[1 2] "Divided by √16 = 4"
	@assert eltype(scale_scores(Float32[4 8], 16)) == Float32
	println("✅ Scaling the scores works correctly!")
end

test_unit_scale_scores()

function test_unit_masks()
	println("🧪 Unit Test: Masks...")
	@assert causal_mask(3) == Bool[1 1 1; 0 1 1; 0 0 1] "Keys down the rows: an upper triangle"
	@assert causal_mask(3) isa BitMatrix
	padding = padding_mask(Bool[1 1; 1 0; 1 0])
	@assert size(padding) == (3, 1, 2) && padding[:, 1, 2] == [true, false, false] "(T, 1, B)"
	@assert size(causal_mask(3) .& padding) == (3, 3, 2) "The two together"
	println("  ✓ Causal and padding masks")
	masked = apply_mask(ones(Float32, 3, 3), causal_mask(3))
	@assert masked[2, 1] == -Inf32 && masked[3, 2] == -Inf32 "Future keys hidden"
	@assert masked[1, 1] == masked[1, 3] == masked[3, 3] == 1 "Past and present kept"
	@assert size(apply_mask(ones(Float32, 3, 3, 2), padding)) == (3, 3, 2) "Broadcast over the queries"
	println("  ✓ -Inf where a key is hidden")
	@assert try apply_mask(ones(Float32, 2, 2), Float32[1 1; 0 1]); false catch e; e isa ArgumentError end "Bools only"
	@assert try apply_mask(ones(Float32, 2, 2), Bool[1 0; 0 0]); false catch e; e isa ArgumentError end "Query 2 sees nothing"
	println("✅ Masks work correctly!")
end

test_unit_masks()

"""Attention written out with loops, for the tests: `(d_v, T_q, B)` and `(T_k, T_q, B)`."""
function attention_with_loops(Q, K, V, keep = nothing)
	d, T_q, B = size(Q)
	T_k = size(K, 2)
	weights = zeros(Float32, T_k, T_q, B)
	output = zeros(Float32, size(V, 1), T_q, B)
	for b in 1:B, i in 1:T_q
		s = [keep === nothing || keep[j, i] ? sum(K[:, j, b] .* Q[:, i, b]) / sqrt(d) : -Inf for j in 1:T_k]
		w = exp.(s .- maximum(s))
		weights[:, i, b] = w ./ sum(w)
		output[:, i, b] = sum(weights[j, i, b] .* V[:, j, b] for j in 1:T_k)
	end
	return output, weights
end

function test_unit_scaled_dot_product_attention()
	println("🧪 Unit Test: Scaled Dot-Product Attention...")
	Q, K, V = (randn(Xoshiro(seed), Float32, 8, 4, 2) for seed in 3:5)
	output, weights = scaled_dot_product_attention(Q, K, V)
	@assert size(output) == (8, 4, 2) && size(weights) == (4, 4, 2)
	@assert all(isapprox.(sum(weights; dims = 1), 1; atol = 1e-6)) "Each query's weights sum to 1"
	expected_output, expected_weights = attention_with_loops(Q, K, V)
	@assert isapprox(weights, expected_weights; atol = 1e-5) "softmax(KᵀQ/√d) down each column: is the scale there?"
	@assert isapprox(output, expected_output; atol = 1e-5) "V × weights, the values weighted"
	println("  ✓ Sizes, sums, and the values of the loops")
	output, weights = scaled_dot_product_attention(Q, K, V; mask = causal_mask(4))
	@assert all(weights[j, i, b] == 0 for j in 1:4, i in 1:4, b in 1:2 if j > i) "No weight on the future"
	expected_output, expected_weights = attention_with_loops(Q, K, V, causal_mask(4))
	@assert isapprox(weights, expected_weights; atol = 1e-5) && isapprox(output, expected_output; atol = 1e-5)
	@assert output[:, 1, :] ≈ V[:, 1, :] "The first token sees only itself"
	println("  ✓ The causal mask")
	_, (ΔQ, ΔK, ΔV) = value_and_gradient((q, k, v) -> sum_along(
		first(scaled_dot_product_attention(q, k, v; mask = causal_mask(4)))[:, 1, :]), Q, K, V)
	@assert iszero(ΔK[:, 2:end, :]) && iszero(ΔV[:, 2:end, :]) "Nothing flows back from the future"
	@assert ΔV[:, 1, :] == ones(Float32, 8, 2) "The first token's value gets it all"
	println("  ✓ The walk back respects the mask")
	@assert size(first(scaled_dot_product_attention(Q[:, :, 1], K[:, :, 1], V[:, :, 1]))) == (8, 4) "One sequence"
	@assert try scaled_dot_product_attention(Q, randn(Float32, 6, 4, 2), V); false catch e; e isa DimensionMismatch end
	println("✅ Scaled dot-product attention works correctly!")
end

test_unit_scaled_dot_product_attention()

function test_unit_split_merge_heads()
	println("🧪 Unit Test: Splitting and Merging the Heads...")
	x = randn(Xoshiro(6), Float32, 64, 10, 2)
	heads = split_heads(x, 8)
	@assert size(heads) == (8, 10, 8, 2) "(d, T, H, B)"
	@assert all(heads[:, t, h, b] == x[((h - 1) * 8 + 1):(h * 8), t, b] for t in 1:10, h in 1:8, b in 1:2) "Head h's rows"
	println("  ✓ Each head holds its rows")
	@assert merge_heads(heads) == x "A merge undoes a split"
	@assert size(merge_heads(randn(Float32, 8, 10, 8, 2))) == (64, 10, 2)
	@assert size(split_heads(x[:, :, 1], 4)) == (16, 10, 4, 1) "One sequence, a batch of 1"
	println("✅ Splitting and merging the heads work correctly!")
end

test_unit_split_merge_heads()

"""Multi-head attention written out head by head, for the tests, with the weights of `ps`."""
function multihead_with_loops(x, ps, heads, keep = nothing)
	D, T = size(x)
	d = D ÷ heads
	project(p) = p.weight * x .+ p.bias
	q, k, v = project(ps.query), project(ps.key), project(ps.value)
	stacked = zeros(Float32, D, T)
	for h in 1:heads
		rows = ((h - 1) * d + 1):(h * d)
		output, _ = attention_with_loops(reshape(q[rows, :], d, T, 1), reshape(k[rows, :], d, T, 1),
			reshape(v[rows, :], d, T, 1), keep)
		stacked[rows, :] = output[:, :, 1]
	end
	return ps.output.weight * stacked .+ ps.output.bias
end

function test_unit_multihead_attention()
	println("🧪 Unit Test: Multi-Head Attention...")
	layer = MultiHeadAttention(64; heads = 8)
	ps, st = setup(Xoshiro(7), layer)
	@assert keys(ps) == (:query, :key, :value, :output) && size(ps.query.weight) == (64, 64)
	@assert parameter_count(layer) == 4 * (64 * 64 + 64) == 16_640
	x = randn(Xoshiro(8), Float32, 64, 6, 2)
	y, _ = layer(x, ps, st)
	@assert size(y) == (64, 6, 2) "The size of the input"
	println("  ✓ Parameters and sizes")
	for (name, p) in pairs(ps)
		p.bias .= randn(Xoshiro(length(string(name))), Float32, 64)
	end
	y, _ = layer(x, ps, st)
	@assert all(isapprox(y[:, :, b], multihead_with_loops(x[:, :, b], ps, 8); atol = 1e-4) for b in 1:2) "Head by head"
	y, _ = layer(x, ps, st; mask = causal_mask(6))
	@assert all(isapprox(y[:, :, b], multihead_with_loops(x[:, :, b], ps, 8, causal_mask(6)); atol = 1e-4) for b in 1:2)
	println("  ✓ The values of the loops, with and without the causal mask")
	@assert first(layer(x[:, :, 1], ps, st)) ≈ first(layer(x, ps, st))[:, :, 1] "One sequence, (D, T)"
	@assert size(first(MultiHeadAttention(32; heads = 4)(randn(Float32, 32, 5, 1),
		setup(Xoshiro(9), MultiHeadAttention(32; heads = 4))...))) == (32, 5, 1)
	@assert try MultiHeadAttention(64; heads = 7); false catch e; e isa ArgumentError end "64 ÷ 7"
	@assert try layer(randn(Float32, 32, 6, 2), ps, st); false catch e; e isa DimensionMismatch end
	println("✅ Multi-head attention works correctly!")
end

test_unit_multihead_attention()

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_attention_scores()
	test_unit_scale_scores()
	test_unit_masks()
	test_unit_scaled_dot_product_attention()
	test_unit_split_merge_heads()
	test_unit_multihead_attention()
	println("Running integration scenarios...")
	corpus = ["the cat sat on the mat", "the dog chased the ball", "a big cat sat here"]
	tokeniser = train!(BPETokeniser(; vocabulary_size = 60), corpus)
	pad_id = vocabulary_size(tokeniser) + 1
	ids, present = pad_sequences([encode(tokeniser, text) for text in corpus], pad_id)
	T, B = size(ids)
	embedding = EmbeddingLayer(pad_id => 32; max_length = 64)
	attention = MultiHeadAttention(32; heads = 4)
	(pe, se), (pa, sa) = setup(Xoshiro(20), embedding), setup(Xoshiro(21), attention)
	attend(ids, mask) = first(attention(first(embedding(ids, pe, se)), pa, sa; mask))
	causal = causal_mask(T)
	y = attend(ids, causal)
	@assert size(y) == (32, T, B) "(D, T, B)"
	println("  ✓ Text, tokenised, padded and embedded, attended as (D, T, B)")
	changed = copy(ids)
	changed[T, :] .= 1
	@assert attend(changed, causal)[:, 1:(T - 1), :] ≈ y[:, 1:(T - 1), :] "A later token changes no earlier output"
	println("  ✓ The causal mask: the last token changed, the others' outputs the same")
	padding = padding_mask(present)
	b = findfirst(!all, eachcol(present))
	n = count(present[:, b])
	other = copy(ids)
	other[(n + 1):T, b] .= 2
	@assert attend(other, padding)[:, 1:n, b] ≈ attend(ids, padding)[:, 1:n, b] "Real tokens do not see the padding"
	@assert !(attend(other, nothing)[:, 1:n, b] ≈ attend(ids, nothing)[:, 1:n, b]) "Without the mask, they do"
	println("  ✓ The padding mask: the padding changed, the real tokens' outputs the same")
	mask = causal .& padding
	_, (gradient,) = value_and_gradient(p -> sum_along(first(attention(first(embedding(ids, p, se)), pa, sa; mask))), pe)
	@assert any(!iszero, gradient.token.weight) && iszero(gradient.positions.positions[:, (T + 1):end])
	println("  ✓ The gradient reaches the embeddings")
	println("🎉 ALL TESTS PASSED! Module 12 is complete.")
end

test_module()
