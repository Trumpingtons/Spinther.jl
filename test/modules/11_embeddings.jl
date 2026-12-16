# Written by scripts/build_course.jl from course/11_embeddings.jl: edit that file, not this one.

using Random: Xoshiro

function test_unit_embedding_lookup()
	println("🧪 Unit Test: The Lookup...")
	weight = Float32[1 2 3; 4 5 6]
	@assert embedding_lookup(weight, [3, 1, 3]) == Float32[3 1 3; 6 4 6] "Columns 3, 1, 3"
	table = randn(Xoshiro(1), Float32, 8, 50)
	batch = [1 4; 2 5; 3 1]
	vectors = embedding_lookup(table, batch)
	@assert size(vectors) == (8, 3, 2) "(D, T, B)"
	@assert vectors[:, 1, 2] == table[:, 4] && vectors[:, 3, 2] == vectors[:, 1, 1] == table[:, 1] "The same token"
	@assert size(embedding_lookup(table, [7])) == (8, 1) "One token"
	println("  ✓ Columns gathered, for a sequence and a batch")
	@assert check_token_ids([1, 50], 50) === nothing
	@assert try check_token_ids([0, 2], 50); false catch e; e isa ArgumentError end "Numbers count from 1"
	@assert try check_token_ids([51], 50); false catch e; e isa ArgumentError end "51 is past the table"
	@assert try check_token_ids([1.0], 50); false catch e; e isa ArgumentError end "Integers only"
	println("  ✓ Token numbers checked")
	println("✅ The lookup works correctly!")
end

test_unit_embedding_lookup()

function test_unit_embedding_backward()
	println("🧪 Unit Test: The Walk Back...")
	_, pullback = rrule(embedding_lookup, zeros(Float32, 2, 4), [1, 3, 1])
	Δweight, Δids = pullback(Float32[1 10 100; 2 20 200])
	@assert Δweight == Float32[101 0 10 0; 202 0 20 0] "Column 1 adds its two uses, 1 + 100 and 2 + 200"
	@assert Δids === nothing "Token numbers have no gradient"
	println("  ✓ The rule adds the gradients of a token used twice")
	table = randn(Xoshiro(2), Float32, 3, 5)
	loss, (gradient,) = value_and_gradient(w -> sum_along(embedding_lookup(w, [2 5; 2 1])), table)
	@assert loss ≈ sum(table[:, [2, 2, 5, 1]])
	@assert gradient[:, 2] == fill(2.0f0, 3) && gradient[:, 1] == gradient[:, 5] == fill(1.0f0, 3) "Through autograd"
	@assert iszero(gradient[:, 3]) && iszero(gradient[:, 4]) "Columns not looked up get nothing"
	println("  ✓ Through autograd, for a batch")
	println("✅ The walk back works correctly!")
end

test_unit_embedding_backward()

function test_unit_embedding_layer()
	println("🧪 Unit Test: The Embedding Layer...")
	layer = Embedding(100 => 64)
	ps, st = setup(Xoshiro(3), layer)
	limit = sqrt(6.0f0 / 164)
	@assert size(ps.weight) == (64, 100) "A column for each token"
	@assert all(abs.(ps.weight) .<= limit) && maximum(abs, ps.weight) > 0.9limit "Uniform within the limit"
	@assert parameter_count(layer) == 6400 == length(ps.weight)
	println("  ✓ The table: its size, its bounds, its count")
	vectors, st2 = layer([1 2; 3 4], ps, st)
	@assert size(vectors) == (64, 2, 2) && vectors[:, 2, 1] == ps.weight[:, 3] && st2 === st
	@assert try layer([101], ps, st); false catch e; e isa ArgumentError end "101 is past the table"
	@assert try Embedding(0 => 4); false catch e; e isa ArgumentError end
	println("  ✓ The forward pass")
	println("✅ The embedding layer works correctly!")
end

test_unit_embedding_layer()

function test_unit_positional_encoding()
	println("🧪 Unit Test: Learned Positions...")
	layer = PositionalEncoding(512, 64)
	ps, st = setup(Xoshiro(4), layer)
	@assert size(ps.positions) == (64, 512) && all(abs.(ps.positions) .<= sqrt(2.0f0 / 64))
	@assert parameter_count(layer) == 64 * 512
	println("  ✓ The table")
	x = randn(Xoshiro(5), Float32, 64, 10, 2)
	h, _ = layer(x, ps, st)
	@assert h ≈ x .+ ps.positions[:, 1:10] "Each sample gets the first 10 positions"
	@assert first(layer(zeros(Float32, 64, 5), ps, st)) == ps.positions[:, 1:5] "Zeros in, the positions out"
	later, _ = layer(x[:, 1:3, :], ps, st; start = 8)
	@assert later ≈ x[:, 1:3, :] .+ ps.positions[:, 8:10] "Positions 8, 9 and 10"
	println("  ✓ Positions added, from the first and from a later start")
	@assert try layer(zeros(Float32, 64, 513), ps, st); false catch e; e isa ArgumentError end "Too long"
	@assert try layer(zeros(Float32, 64, 3), ps, st; start = 511); false catch e; e isa ArgumentError end
	@assert try layer(zeros(Float32, 32, 3), ps, st); false catch e; e isa DimensionMismatch end
	println("  ✓ Too long, and the wrong dimension")
	_, (gradient,) = value_and_gradient(p -> sum_along(first(layer(x, (; positions = p), st))), ps.positions)
	@assert gradient[:, 1:10] == fill(2.0f0, 64, 10) && iszero(gradient[:, 11:end]) "The batch's two samples summed"
	println("  ✓ The gradient reaches the positions used, summed over the batch")
	println("✅ Learned positions work correctly!")
end

test_unit_positional_encoding()

function test_unit_sinusoidal_table()
	println("🧪 Unit Test: The Sinusoidal Table...")
	table = sinusoidal_table(10, 8)
	@assert size(table) == (8, 10) && eltype(table) == Float32
	@assert table[1:2:end, 1] == zeros(Float32, 4) && table[2:2:end, 1] == ones(Float32, 4) "Position 0"
	@assert isapprox(table[1:4, 2], [sin(1), cos(1), sin(0.1), cos(0.1)]; atol = 1e-6) "📐's second column"
	println("  ✓ Position 0 and 📐's table")
	reference(r, t, d) = (angle = (t - 1) / 10000.0^((r - 1 - (r - 1) % 2) / d); isodd(r) ? sin(angle) : cos(angle))
	for (n, d) in ((10, 8), (50, 16), (5, 7))
		@assert isapprox(sinusoidal_table(n, d), [reference(r, t, d) for r in 1:d, t in 1:n]; atol = 1e-5) "($n, $d)"
	end
	println("  ✓ The formula, element by element, an odd dimension too")
	slow = sinusoidal_table(100, 16)
	@assert sum(abs, diff(slow[1, 1:10])) > sum(abs, diff(slow[end, 1:10])) "The first rows turn fastest"
	@assert all(slow[:, t] != slow[:, t + 1] for t in 1:99) "Every position its own column"
	println("✅ The sinusoidal table works correctly!")
end

test_unit_sinusoidal_table()

function test_unit_embedding_layer_of_transformer()
	println("🧪 Unit Test: The Embedding Layer of a Transformer...")
	ids = [1 4; 2 5; 3 6]
	learned = EmbeddingLayer(100 => 64; max_length = 128)
	ps, st = setup(Xoshiro(6), learned)
	@assert keys(ps) == (:token, :positions) && st == NamedTuple() "Learned: two tables of parameters, no state"
	@assert parameter_count(learned) == 6400 + 128 * 64
	h, _ = learned(ids, ps, st)
	@assert size(h) == (64, 3, 2) && h[:, 2, 1] ≈ ps.token.weight[:, 2] .+ ps.positions.positions[:, 2]
	println("  ✓ Learned positions, among the parameters")
	sinusoidal = EmbeddingLayer(100 => 64; max_length = 128, positions = :sinusoidal)
	ps, st = setup(Xoshiro(6), sinusoidal)
	@assert keys(ps) == (:token,) && size(st.table) == (64, 128) "Sinusoidal: the table in the state"
	@assert parameter_count(sinusoidal) == 6400
	h, _ = sinusoidal([7, 8], ps, st; start = 3)
	@assert h ≈ ps.token.weight[:, [7, 8]] .+ sinusoidal_table(4, 64)[:, 3:4] "Positions 3 and 4 of the table"
	println("  ✓ Sinusoidal positions, in the state")
	plain = EmbeddingLayer(100 => 64; positions = :none)
	scaled = EmbeddingLayer(100 => 64; positions = :none, scale = true)
	ps, st = setup(Xoshiro(7), plain)
	@assert first(scaled(ids, ps, st)) ≈ 8 .* first(plain(ids, ps, st)) "Scaled by √64 = 8"
	println("  ✓ No positions, and the scale")
	@assert try EmbeddingLayer(100 => 64; positions = :rotary); false catch e; e isa ArgumentError end
	@assert try learned(ones(Int, 129), setup(Xoshiro(1), learned)...); false catch e; e isa ArgumentError end
	println("✅ The embedding layer of a transformer works correctly!")
end

test_unit_embedding_layer_of_transformer()

function test_unit_pad_sequences()
	println("🧪 Unit Test: A Batch of Sequences...")
	ids, mask = pad_sequences([[5, 6, 7], [8]], 1)
	@assert ids == [5 8; 6 1; 7 1] && mask == Bool[1 1; 1 0; 1 0] "Padded to the longest"
	ids, mask = pad_sequences([[5, 6, 7], [8]], 9; length = 2)
	@assert ids == [5 8; 6 9] && mask == Bool[1 1; 1 0] "Cut to 2, padded with 9"
	ids, mask = pad_sequences([[5], Int[]], 1)
	@assert ids == [5 1] && mask == Bool[1 0] "An empty sequence is all padding"
	println("  ✓ Padded, cut, and masked")
	println("✅ A batch of sequences works correctly!")
end

test_unit_pad_sequences()

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_embedding_lookup()
	test_unit_embedding_backward()
	test_unit_embedding_layer()
	test_unit_positional_encoding()
	test_unit_sinusoidal_table()
	test_unit_embedding_layer_of_transformer()
	test_unit_pad_sequences()
	println("Running integration scenarios...")
	corpus = ["the cat sat on the mat", "the dog chased the ball", "a big cat sat here"]
	tokeniser = train!(BPETokeniser(; vocabulary_size = 60), corpus)
	pad_id = table_size = vocabulary_size(tokeniser) + 1   # a column of its own for padding
	ids, mask = pad_sequences([encode(tokeniser, text) for text in corpus], pad_id)
	layer = EmbeddingLayer(table_size => 16; max_length = 32, scale = true)
	ps, st = setup(Xoshiro(20), layer)
	h, _ = layer(ids, ps, st)
	@assert size(h) == (16, size(ids)...) "(D, T, B) for the padded batch"
	println("  ✓ Text, tokenised and padded, embedded as (D, T, B)")
	keep = reshape(Float32.(mask), 1, size(mask)...)
	unmasked = first(value_and_gradient(p -> sum_along(first(layer(ids, p, st))), ps)[2])
	masked = first(value_and_gradient(p -> sum_along(multiply(first(layer(ids, p, st)), keep)), ps)[2])
	@assert any(!iszero, unmasked.token.weight[:, pad_id]) "Unmasked, padding trains its column"
	@assert iszero(masked.token.weight[:, pad_id]) "Masked, it does not"
	@assert iszero(masked.positions.positions[:, (size(ids, 1) + 1):end]) "Positions past the batch get nothing"
	println("  ✓ The mask keeps the padding's column out of training")
	for kind in (:learned, :sinusoidal, :none)
		other = EmbeddingLayer(table_size => 16; max_length = 32, positions = kind)
		@assert size(first(other(ids, setup(Xoshiro(21), other)...))) == (16, size(ids)...)
	end
	println("  ✓ The three kinds of positions")
	println("🎉 ALL TESTS PASSED! Module 11 is complete.")
end

test_module()
