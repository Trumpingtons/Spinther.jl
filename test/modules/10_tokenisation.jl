# Written by scripts/build_course.jl from course/10_tokenisation.jl: edit that file, not this one.

"""A tokeniser with no methods, for the test of the interface."""
struct UnwrittenTokeniser <: Tokeniser
	vocabulary::Vector{String}
end

function test_unit_interface()
	println("🧪 Unit Test: The Interface...")
	unwritten = UnwrittenTokeniser([UNKNOWN_TOKEN, "a"])
	@assert vocabulary_size(unwritten) == 2 "The vocabulary's size"
	@assert try encode(unwritten, "a"); false catch e; e isa MethodError end "No method of encode"
	@assert try decode(unwritten, [1]); false catch e; e isa MethodError end "No method of decode"
	println("  ✓ A tokeniser without methods gives a MethodError")
	@assert check_ids(unwritten, [1, 2]) === nothing
	@assert try check_ids(unwritten, [3]); false catch e; e isa ArgumentError end "3 is not in 1:2"
	@assert try check_ids(unwritten, [0]); false catch e; e isa ArgumentError end "Numbers count from 1"
	println("  ✓ A number outside the vocabulary is refused")
	println("✅ The interface works correctly!")
end

test_unit_interface()

function test_unit_char_tokeniser()
	println("🧪 Unit Test: The Character Tokeniser...")
	tokeniser = CharTokeniser(['h', 'e', 'l', 'o', ' ', 'w', 'r', 'd'])
	@assert vocabulary_size(tokeniser) == 9 "8 characters and <UNK>"
	@assert tokeniser.vocabulary[1] == UNKNOWN_TOKEN "<UNK> is number 1"
	@assert vocabulary_size(CharTokeniser("hello")) == 5 "A repeated character once: <UNK>, h, e, l, o"
	@assert encode(tokeniser, "hello") == [2, 3, 4, 4, 5] "h, e, l, l, o in the vocabulary's order"
	@assert decode(tokeniser, encode(tokeniser, "hello world")) == "hello world" "The way back"
	println("  ✓ Encoding and decoding")
	@assert encode(tokeniser, "hello!")[end] == UNKNOWN_ID "An unknown character is 1"
	@assert decode(tokeniser, [2, 1]) == "h" * UNKNOWN_TOKEN "And decodes as <UNK>"
	println("  ✓ An unknown character")
	build_vocabulary!(tokeniser, ["hola mundo", "test text"])
	@assert !haskey(tokeniser.ids, 'w') && haskey(tokeniser.ids, 't') && haskey(tokeniser.ids, 'x') "Replaced"
	@assert tokeniser.vocabulary == [UNKNOWN_TOKEN, " ", "a", "d", "e", "h", "l", "m", "n", "o", "s", "t", "u", "x"]
	println("  ✓ A vocabulary built from a corpus, sorted")
	@assert encode(CharTokeniser(), "abc") == [1, 1, 1] "An empty vocabulary knows nothing"
	println("✅ The character tokeniser works correctly!")
end

test_unit_char_tokeniser()

function test_unit_count_pairs()
	println("🧪 Unit Test: Counting the Pairs...")
	@assert word_symbols("hello") == ["h", "e", "l", "l", "o" * END_OF_WORD] "Characters, the last the word's end"
	@assert word_symbols("a") == ["a" * END_OF_WORD] && isempty(word_symbols("")) "One character, and none"
	@assert word_symbols("héllo")[2] == "é" "A character of two bytes is one symbol"
	println("  ✓ A word's symbols")
	symbols = Dict("hello" => word_symbols("hello"), "help" => word_symbols("help"))
	counts = count_pairs(symbols, Dict("hello" => 3, "help" => 1))
	@assert counts[("h", "e")] == 4 && counts[("e", "l")] == 4 "In both words: 3 + 1"
	@assert counts[("l", "l")] == 3 "Only in hello"
	@assert counts[("l", "p" * END_OF_WORD)] == 1 "Only in help"
	@assert length(counts) == 5 "Five different pairs"
	@assert isempty(count_pairs(Dict{String, Vector{String}}(), Dict{String, Int}())) "No words, no pairs"
	println("  ✓ Pairs counted by their words' frequencies")
	@assert most_frequent_pair(counts) == ("e", "l") "A tie at 4 goes to the smaller pair"
	println("✅ Counting the pairs works correctly!")
end

test_unit_count_pairs()

function test_unit_merge_pair()
	println("🧪 Unit Test: Merging a Pair...")
	@assert merge_symbols(["a", "a", "a"], ("a", "a")) == ["aa", "a"] "From the left, each symbol merged once"
	@assert merge_symbols(["a", "b", "a", "b"], ("a", "b")) == ["ab", "ab"] "Every occurrence"
	original = ["h", "e"]
	merge_symbols(original, ("h", "e"))
	@assert original == ["h", "e"] "The symbols given are left as they were"
	println("  ✓ Merging in one word")
	symbols = Dict("hello" => word_symbols("hello"), "help" => word_symbols("help"))
	@assert merge_pair!(symbols, ("h", "e")) == "he" "The new token"
	@assert symbols["hello"] == ["he", "l", "l", "o" * END_OF_WORD] && symbols["help"] == ["he", "l", "p" * END_OF_WORD]
	@assert merge_pair!(symbols, ("l", "l")) == "ll"
	@assert symbols["hello"] == ["he", "ll", "o" * END_OF_WORD] && symbols["help"] == ["he", "l", "p" * END_OF_WORD]
	println("  ✓ Merging in every word")
	unchanged = Dict("ab" => ["a", "b" * END_OF_WORD])
	merge_pair!(unchanged, ("x", "y"))
	@assert unchanged["ab"] == ["a", "b" * END_OF_WORD] "A pair that is nowhere changes nothing"
	println("✅ Merging a pair works correctly!")
end

test_unit_merge_pair()

function test_unit_bpe_tokeniser()
	println("🧪 Unit Test: The BPE Tokeniser...")
	tokeniser = train!(BPETokeniser(; vocabulary_size = 16), ["hello", "hello", "help"])
	@assert tokeniser.vocabulary[1:11] == [UNKNOWN_TOKEN, "e", "e ", "h", "h ", "l", "l ", "o", "o ", "p", "p "] "The alphabet"
	@assert tokeniser.merges == [("e", "l"), ("h", "el"), ("hel", "l"), ("hell", "o "), ("hel", "p ")] "📐's merges"
	@assert vocabulary_size(tokeniser) == 16
	println("  ✓ 📐's merges, in order")
	@assert encode(tokeniser, "hello help") == [15, 16] "Each word one token"
	@assert decode(tokeniser, [15, 16]) == "hello help"
	@assert tokeniser.vocabulary[encode(tokeniser, "hell")] == ["hel", "l "] "A new word, in known pieces"
	@assert encode(tokeniser, "hex")[end] == UNKNOWN_ID "x was never seen"
	@assert decode(tokeniser, encode(tokeniser, "  hello \n help ")) == "hello help" "Spaces become one"
	println("  ✓ Encoding and decoding, and the unknown")
	small = train!(BPETokeniser(; vocabulary_size = 5), ["hello"])
	@assert vocabulary_size(small) == 9 && isempty(small.merges) "The alphabet is kept, even past the size asked"
	single = train!(BPETokeniser(; vocabulary_size = 100), ["ab ab"])
	@assert single.merges == [("a", "b ")] && vocabulary_size(single) == 6 "Training stops when no pair is left"
	@assert try encode(BPETokeniser(), "a"); false catch e; e isa ArgumentError end "Not trained"
	@assert try BPETokeniser(; vocabulary_size = 0); false catch e; e isa ArgumentError end "A size of 0"
	println("  ✓ Small vocabularies, and the errors")
	println("✅ The BPE tokeniser works correctly!")
end

test_unit_bpe_tokeniser()

function test_unit_tokenisation_tools()
	println("🧪 Unit Test: The Tools of a Dataset...")
	corpus = ["hello world", "test text", "more examples"]
	characters = create_tokeniser(:char; corpus)
	@assert characters isa CharTokeniser && vocabulary_size(characters) == 15 "14 characters and <UNK>"
	subwords = create_tokeniser(:bpe; vocabulary_size = 50, corpus)
	@assert subwords isa BPETokeniser && 27 < vocabulary_size(subwords) <= 50 "Merges, up to 50 tokens"
	@assert try create_tokeniser(:words); false catch e; e isa ArgumentError end "An unknown strategy"
	println("  ✓ Both strategies")
	sequences = tokenise_dataset(["hello", "world", "test"], characters; max_length = 3)
	@assert sequences == [encode(characters, "hel"), encode(characters, "wor"), encode(characters, "tes")]
	@assert length.(tokenise_dataset(["hello", "hi"], characters)) == [5, 2] "No length at most: all of them"
	println("  ✓ A length at most")
	statistics = tokenisation_statistics(["hello", "world"], characters)
	@assert statistics.total_tokens == 10 && statistics.compression_ratio == 1.0 && statistics.max_length == 5
	@assert statistics.unique_tokens == 7 && statistics.unknown_fraction == 0.0
	@assert tokenisation_statistics(["zz"], characters).unknown_fraction == 1.0 "z was never seen"
	@assert tokenisation_statistics(String[], characters).total_tokens == 0 "No texts"
	println("  ✓ The statistics")
	println("✅ The tools of a dataset work correctly!")
end

test_unit_tokenisation_tools()

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_interface()
	test_unit_char_tokeniser()
	test_unit_count_pairs()
	test_unit_merge_pair()
	test_unit_bpe_tokeniser()
	test_unit_tokenisation_tools()
	println("Running integration scenarios...")
	corpus = ["Natural language processing", "Machine learning models", "Neural networks learn",
		"Tokenisation enables text processing", "Embeddings represent meaning"]
	characters = create_tokeniser(:char; corpus)
	subwords = create_tokeniser(:bpe; vocabulary_size = 200, corpus)
	sentence = "Neural language models"
	@assert decode(characters, encode(characters, sentence)) == sentence "The way back, characters"
	@assert decode(subwords, encode(subwords, sentence)) == sentence "The way back, subwords"
	@assert length(encode(subwords, sentence)) < length(encode(characters, sentence)) "Subwords are fewer"
	println("  ✓ A sentence never seen, both ways")
	texts = ["hello world", "tokenise this", "neural networks"]
	@assert all(length.(tokenise_dataset(texts, characters; max_length = 20)) .<= 20)
	@assert all(length.(tokenise_dataset(texts, subwords; max_length = 10)) .<= 10)
	@assert tokenisation_statistics(texts, characters).compression_ratio <
		tokenisation_statistics(texts, subwords).compression_ratio "Subwords hold more characters each"
	println("  ✓ A dataset, cut to a length, and its statistics")
	println("🎉 ALL TESTS PASSED! Module 10 is complete.")
end

test_module()
