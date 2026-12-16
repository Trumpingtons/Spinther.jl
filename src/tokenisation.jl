# Written by scripts/build_course.jl from course/10_tokenisation.jl: edit that file, not this one.

export Tokeniser, UNKNOWN_TOKEN, UNKNOWN_ID, END_OF_WORD, encode, decode, vocabulary_size, check_ids
export CharTokeniser, build_vocabulary!
export word_symbols, count_pairs, most_frequent_pair, merge_symbols, merge_pair!
export BPETokeniser, train!, apply_merges
export create_tokeniser, tokenise_dataset, tokenisation_statistics

"""
    Tokeniser

The type of every tokeniser: a type below it has a method of `encode(tokeniser, text)`, which returns its token
numbers, from 1 to its vocabulary's size, and of `decode(tokeniser, ids)`, which returns the text. Its field
`vocabulary` holds its tokens, the token of number `i` at `vocabulary[i]`.
"""
abstract type Tokeniser end

"""The token of what a vocabulary lacks: the first of every vocabulary."""
const UNKNOWN_TOKEN = "<UNK>"

"""The number of `UNKNOWN_TOKEN`."""
const UNKNOWN_ID = 1

"""
The end of a word, at the end of its last symbol in `BPETokeniser`: a space, which `split` has already taken out of
every word, so that it cannot be mistaken for a character of one. The textbook draws it `</w>`.
"""
const END_OF_WORD = " "

"""
    encode(tokeniser, text) -> Vector{Int}

The token numbers of `text`, each from 1 to `vocabulary_size(tokeniser)`; `UNKNOWN_ID` for what the vocabulary lacks.
"""
function encode end

"""
    decode(tokeniser, ids) -> String

The text of the token numbers `ids`.
"""
function decode end

"""
    vocabulary_size(tokeniser)

The number of tokens in the vocabulary of `tokeniser`, `<UNK>` included: the rows of its embedding table.
"""
vocabulary_size(tokeniser::Tokeniser) = length(tokeniser.vocabulary)

"""
    check_ids(tokeniser, ids)

Throws an `ArgumentError` when a number of `ids` is not that of a token of `tokeniser`.
"""
function check_ids(tokeniser::Tokeniser, ids)
	size = vocabulary_size(tokeniser)
	for id in ids
		1 <= id <= size || throw(ArgumentError(
			"token number $(id) is not in the vocabulary, which has $(size) tokens, numbered from 1\n" *
			"  💡 A number comes from encode with the same tokeniser; a model's output is one of 1:$(size)"))
	end
	return nothing
end

"""
    CharTokeniser(characters = Char[])

A tokeniser of characters: `<UNK>` and each of `characters`, numbered from 1 in that order, a character repeated
taking the number of its first place. `build_vocabulary!` replaces them by those of a corpus.

```julia
tokeniser = CharTokeniser(['h', 'e', 'l', 'o'])
encode(tokeniser, "hello")   # [2, 3, 4, 4, 5]
```
"""
mutable struct CharTokeniser <: Tokeniser
	vocabulary::Vector{String}
	ids::Dict{Char, Int}
end

function CharTokeniser(characters = Char[])
	# TODO: The vocabulary, `UNKNOWN_TOKEN` and then each character once, as a string, and the dictionary from each
	# character to its number.
	#
	# APPROACH:
	# 1. The characters without repeats, in their order: `unique(characters)`
	# 2. The vocabulary: `[UNKNOWN_TOKEN; string.(those)]`
	# 3. The dictionary: the `i`-th character has the number `i + 1`, as `<UNK>` is 1
	#
	# EXAMPLE:
	# >>> vocabulary_size(CharTokeniser(['a', 'b', 'c']))
	# 4
	#
	# HINT: `Dict(c => i + 1 for (i, c) in enumerate(those))`
	distinct = unique(collect(Char, characters))
	return CharTokeniser([UNKNOWN_TOKEN; string.(distinct)], Dict(c => i + 1 for (i, c) in enumerate(distinct)))
end

"""
    build_vocabulary!(tokeniser::CharTokeniser, corpus) -> tokeniser

Replaces the vocabulary of `tokeniser` by `<UNK>` and the characters of the texts of `corpus`, sorted.
"""
function build_vocabulary!(tokeniser::CharTokeniser, corpus)
	# TODO: The characters of every text, each once and sorted, as the tokeniser's new vocabulary.
	#
	# APPROACH:
	# 1. Every character of every text: a `Set{Char}`, to which each text's characters are added (`union!`)
	# 2. Sorted, so that the same corpus always gives the same numbers: `sort!(collect(set))`
	# 3. A new `CharTokeniser` of them; its two fields become those of `tokeniser`
	#
	# HINT: The constructor you just wrote already builds both fields
	characters = Set{Char}()
	for text in corpus
		union!(characters, text)
	end
	fresh = CharTokeniser(sort!(collect(characters)))
	tokeniser.vocabulary, tokeniser.ids = fresh.vocabulary, fresh.ids
	return tokeniser
end

function encode(tokeniser::CharTokeniser, text::AbstractString)
	# TODO: The number of each character of `text`, `UNKNOWN_ID` for one the dictionary lacks.
	#
	# EXAMPLE:
	# >>> encode(CharTokeniser(['h', 'e', 'l', 'o']), "hello!")
	# [2, 3, 4, 4, 5, 1]
	#
	# HINT: `get(dictionary, key, default)`, over the characters of `text`
	return [get(tokeniser.ids, character, UNKNOWN_ID) for character in text]
end

function decode(tokeniser::CharTokeniser, ids)
	check_ids(tokeniser, ids)
	# TODO: The tokens of the numbers, joined into one string.
	#
	# EXAMPLE:
	# >>> decode(CharTokeniser(['h', 'e', 'l', 'o']), [2, 3, 4, 4, 5])
	# "hello"
	return join(tokeniser.vocabulary[id] for id in ids)
end

Base.show(io::IO, tokeniser::CharTokeniser) = print(io, "CharTokeniser(", vocabulary_size(tokeniser), " tokens)")

"""
    word_symbols(word) -> Vector{String}

The symbols a word starts from: its characters, as strings, the last joined to `END_OF_WORD`; none for an empty word.
"""
function word_symbols(word::AbstractString)
	# TODO: Each character of `word` as a string, the last with `END_OF_WORD` after it.
	#
	# EXAMPLE:
	# >>> word_symbols("hello")
	# ["h", "e", "l", "l", "o "]
	#
	# HINT: `string(c)` for each character `c`; `*` joins two strings
	isempty(word) && return String[]
	symbols = [string(character) for character in word]
	symbols[end] *= END_OF_WORD
	return symbols
end

"""
    count_pairs(symbols, frequencies) -> Dict{Tuple{String, String}, Int}

The count of every pair of neighbouring symbols: `symbols[word]` is the symbols of `word`, `frequencies[word]` how
often it occurs, which each of its pairs counts.
"""
function count_pairs(symbols::AbstractDict, frequencies::AbstractDict)
	# TODO: Add, for each word, its frequency to the count of each pair of neighbours in its symbols.
	#
	# APPROACH:
	# 1. An empty `Dict{Tuple{String, String}, Int}()`
	# 2. For each `(word, frequency)` of `frequencies`, and each `i` from 1 to the word's number of symbols less 1:
	#    the pair `(s[i], s[i + 1])` counts `frequency` more
	#
	# EXAMPLE:
	# >>> count_pairs(Dict("hello" => word_symbols("hello")), Dict("hello" => 3))[("h", "e")]
	# 3
	#
	# HINT: `get(counts, pair, 0) + frequency`
	counts = Dict{Tuple{String, String}, Int}()
	for (word, frequency) in frequencies
		pieces = symbols[word]
		for i in 1:(length(pieces) - 1)
			pair = (pieces[i], pieces[i + 1])
			counts[pair] = get(counts, pair, 0) + frequency
		end
	end
	return counts
end

"""
    most_frequent_pair(counts)

The pair of the highest count; of pairs tied, the smallest, so that training gives the same merges on every machine.
"""
function most_frequent_pair(counts::AbstractDict)
	isempty(counts) && throw(ArgumentError("there is no pair to merge: every word is a single symbol"))
	best, best_count = first(keys(counts)), 0
	for (pair, count) in counts
		if count > best_count || (count == best_count && pair < best)
			best, best_count = pair, count
		end
	end
	return best
end

"""
    merge_symbols(symbols, pair) -> Vector{String}

The symbols with each occurrence of `pair`, two neighbours, made one symbol, from left to right.
"""
function merge_symbols(symbols::AbstractVector{<:AbstractString}, pair::Tuple{AbstractString, AbstractString})
	# TODO: Walk along `symbols` with an index `i`: where `symbols[i]` and `symbols[i + 1]` are the pair, push the
	# two joined and step by 2; else push `symbols[i]` and step by 1.
	#
	# EXAMPLE:
	# >>> merge_symbols(["h", "e", "l", "l", "o "], ("l", "l"))
	# ["h", "e", "ll", "o "]
	#
	# HINT: A `while i <= length(symbols)` loop; check `i < length(symbols)` before looking at `symbols[i + 1]`
	merged = String[]
	i = 1
	while i <= length(symbols)
		if i < length(symbols) && symbols[i] == pair[1] && symbols[i + 1] == pair[2]
			push!(merged, pair[1] * pair[2])
			i += 2
		else
			push!(merged, symbols[i])
			i += 1
		end
	end
	return merged
end

"""
    merge_pair!(symbols, pair) -> String

Merges `pair` in the symbols of every word of `symbols`, a dictionary from each word to its symbols, in place, and
returns the new token.
"""
function merge_pair!(symbols::AbstractDict, pair::Tuple{AbstractString, AbstractString})
	# TODO: Each word's symbols merged by `merge_symbols`; the new token is the pair joined.
	#
	# EXAMPLE:
	# >>> symbols = Dict("hello" => ["h", "e", "l", "l", "o "]); merge_pair!(symbols, ("h", "e"))
	# "he"
	# >>> symbols["hello"]
	# ["he", "l", "l", "o "]
	#
	# HINT: `map!(f, values(dictionary))` replaces each value by `f` of it
	map!(pieces -> merge_symbols(pieces, pair), values(symbols))
	return pair[1] * pair[2]
end

"""
    BPETokeniser(; vocabulary_size = 1000)

A tokeniser of subwords, learned from a corpus by byte-pair encoding, `train!`, up to `vocabulary_size` tokens.
Its fields: `target_size`, the size asked for; `vocabulary`, its tokens, `<UNK>` first, then the alphabet, then a
token for each merge; `merges`, the pairs merged, in order; `ids`, the number of each token.

```julia
tokeniser = train!(BPETokeniser(; vocabulary_size = 100), ["hello world", "hello there"])
decode(tokeniser, encode(tokeniser, "hello world"))   # "hello world"
```
"""
mutable struct BPETokeniser <: Tokeniser
	target_size::Int
	vocabulary::Vector{String}
	merges::Vector{Tuple{String, String}}
	ids::Dict{String, Int}
end

"""Throws an `ArgumentError` unless `size` is a positive integer."""
function check_vocabulary_size(size)
	size isa Integer && !(size isa Bool) && size >= 1 ||
		throw(ArgumentError("the vocabulary's size must be a positive integer, got $(repr(size))"))
	return Int(size)
end

function BPETokeniser(; vocabulary_size = 1000)
	return BPETokeniser(check_vocabulary_size(vocabulary_size), String[], Tuple{String, String}[], Dict{String, Int}())
end

Base.show(io::IO, tokeniser::BPETokeniser) =
	print(io, "BPETokeniser(", vocabulary_size(tokeniser), " tokens, ", length(tokeniser.merges), " merges)")

"""
    train!(tokeniser::BPETokeniser, corpus; vocabulary_size = tokeniser.target_size) -> tokeniser

Learns the vocabulary and the merges of `tokeniser` from the texts of `corpus`, each cut into words at its spaces, as
`encode` cuts them: the alphabet, each character both inside a word and at its end, then the most frequent pair
merged until the vocabulary has `vocabulary_size` tokens or no pair is left. The alphabet is kept whole even when it
is larger than `vocabulary_size`.
"""
function train!(tokeniser::BPETokeniser, corpus; vocabulary_size = tokeniser.target_size)
	tokeniser.target_size = check_vocabulary_size(vocabulary_size)
	# TODO: The greedy loop of byte-pair encoding.
	#
	# APPROACH:
	# 1. `frequencies`, a `Dict{String, Int}`: how often each word occurs, the words of every text from `split(text)`
	#    (each a `SubString`: `String(word)` makes it a key of its own)
	# 2. `symbols`: each word's `word_symbols`
	# 3. The alphabet: a `Set{String}` with each character of each word, both `string(c)` and `string(c) * END_OF_WORD`;
	#    the vocabulary is `[UNKNOWN_TOKEN; sort!(collect(alphabet))]`, and there are no merges yet
	# 4. While the vocabulary is smaller than `tokeniser.target_size`: count the pairs (stop when there are none),
	#    take the `most_frequent_pair`, merge it with `merge_pair!`, add the new token to the vocabulary unless it is
	#    there already, and the pair to the merges
	# 5. `build_ids!(tokeniser)`, given below, numbers the tokens; return the tokeniser
	#
	# EXAMPLE:
	# >>> tokeniser = train!(BPETokeniser(; vocabulary_size = 16), ["hello", "hello", "help"])
	# >>> tokeniser.merges
	# [("e", "l"), ("h", "el"), ("hel", "l"), ("hell", "o "), ("hel", "p ")]
	frequencies = Dict{String, Int}()
	for text in corpus, word in split(text)
		frequencies[String(word)] = get(frequencies, String(word), 0) + 1
	end
	symbols = Dict(word => word_symbols(word) for word in keys(frequencies))
	alphabet = Set{String}()
	for word in keys(frequencies), character in word
		push!(alphabet, string(character), string(character) * END_OF_WORD)
	end
	tokeniser.vocabulary = [UNKNOWN_TOKEN; sort!(collect(alphabet))]
	tokeniser.merges = Tuple{String, String}[]
	while length(tokeniser.vocabulary) < tokeniser.target_size
		counts = count_pairs(symbols, frequencies)
		isempty(counts) && break
		pair = most_frequent_pair(counts)
		token = merge_pair!(symbols, pair)
		token in tokeniser.vocabulary || push!(tokeniser.vocabulary, token)
		push!(tokeniser.merges, pair)
	end
	build_ids!(tokeniser)
	return tokeniser
end

"""Numbers the tokens of the vocabulary of `tokeniser`: `ids[token]` is the place of `token` in it."""
function build_ids!(tokeniser::BPETokeniser)
	tokeniser.ids = Dict(token => id for (id, token) in enumerate(tokeniser.vocabulary))
	return tokeniser
end

"""
    apply_merges(tokeniser::BPETokeniser, symbols) -> Vector{String}

The symbols of a word after every merge of `tokeniser`, replayed in the order training learned them.
"""
function apply_merges(tokeniser::BPETokeniser, symbols::AbstractVector{<:AbstractString})
	# TODO: Replay each merge of `tokeniser.merges`, in order, on the symbols.
	#
	# EXAMPLE:
	# >>> # merges [("h", "e"), ("l", "l")]
	# >>> apply_merges(tokeniser, ["h", "e", "l", "l", "o "])
	# ["he", "ll", "o "]
	#
	# HINT: `merge_symbols` for each merge, each on the symbols of the last
	for pair in tokeniser.merges
		symbols = merge_symbols(symbols, pair)
	end
	return symbols
end

"""Throws an `ArgumentError` when `tokeniser` has not been trained."""
function check_trained(tokeniser::BPETokeniser)
	isempty(tokeniser.vocabulary) && throw(ArgumentError(
		"the tokeniser has no vocabulary yet\n  💡 train!(tokeniser, corpus) learns it from a corpus of texts"))
	return nothing
end

function encode(tokeniser::BPETokeniser, text::AbstractString)
	check_trained(tokeniser)
	# TODO: The numbers of the tokens of each word of `text`.
	#
	# APPROACH:
	# 1. The words: `split(text)`, as training cut them
	# 2. Each word's symbols, `word_symbols`, after the merges, `apply_merges`
	# 3. Each token's number from `tokeniser.ids`, `UNKNOWN_ID` for a token it lacks
	#
	# EXAMPLE:
	# >>> encode(tokeniser, "hello help")   # trained on hello, hello, help
	# [15, 16]
	ids = Int[]
	for word in split(text), token in apply_merges(tokeniser, word_symbols(word))
		push!(ids, get(tokeniser.ids, token, UNKNOWN_ID))
	end
	return ids
end

function decode(tokeniser::BPETokeniser, ids)
	check_trained(tokeniser)
	check_ids(tokeniser, ids)
	# TODO: The tokens joined; then the words, cut at the spaces that end them, joined by one space.
	#
	# EXAMPLE:
	# >>> decode(tokeniser, encode(tokeniser, "hello help"))
	# "hello help"
	#
	# HINT: `join(split(text), " ")` turns every run of spaces into one, and drops the last
	return join(split(join(tokeniser.vocabulary[id] for id in ids)), " ")
end

"""
    create_tokeniser(strategy = :char; vocabulary_size = 1000, corpus = nothing) -> Tokeniser

A `CharTokeniser`, for `:char`, or a `BPETokeniser` of `vocabulary_size` tokens, for `:bpe`, built from `corpus`
when it is given.
"""
function create_tokeniser(strategy::Symbol = :char; vocabulary_size = 1000, corpus = nothing)
	# TODO: The tokeniser of `strategy`, built from `corpus` unless it is `nothing`.
	#
	# APPROACH:
	# 1. `:char`: a `CharTokeniser()`, and `build_vocabulary!` from the corpus
	# 2. `:bpe`: a `BPETokeniser` of `vocabulary_size`, and `train!` on the corpus
	# 3. Any other symbol: an `ArgumentError` that names the two
	if strategy == :char
		tokeniser = CharTokeniser()
		corpus === nothing || build_vocabulary!(tokeniser, corpus)
	elseif strategy == :bpe
		tokeniser = BPETokeniser(; vocabulary_size)
		corpus === nothing || train!(tokeniser, corpus)
	else
		throw(ArgumentError("unknown strategy :$(strategy)\n  💡 :char for characters, :bpe for byte-pair encoding"))
	end
	return tokeniser
end

"""
    tokenise_dataset(texts, tokeniser; max_length = nothing) -> Vector{Vector{Int}}

The token numbers of each text, the first `max_length` of them when it is given.
"""
function tokenise_dataset(texts, tokeniser::Tokeniser; max_length = nothing)
	max_length === nothing || (max_length isa Integer && max_length >= 0) ||
		throw(ArgumentError("max_length must be a nonnegative integer or nothing, got $(repr(max_length))"))
	# TODO: Each text encoded, cut to `max_length` tokens unless it is `nothing`.
	#
	# HINT: `first(ids, n)` is the first `n` of `ids`, or all of them when there are fewer
	return [max_length === nothing ? encode(tokeniser, text) : first(encode(tokeniser, text), max_length)
		for text in texts]
end

"""
    tokenisation_statistics(texts, tokeniser)

What `tokeniser` makes of `texts`, as a named tuple: `vocabulary_size`; `mean_length` and `max_length`, of the texts'
sequences of tokens; `total_tokens`; `compression_ratio`, characters for each token; `unique_tokens`; and
`unknown_fraction`, the share of tokens that are `<UNK>`.
"""
function tokenisation_statistics(texts, tokeniser::Tokeniser)
	# TODO: Encode each text once, then the statistics from the sequences.
	#
	# APPROACH:
	# 1. `sequences`: each text encoded; `lengths`: their lengths
	# 2. The characters of the texts: `length(text)` counts characters, not bytes
	# 3. Each statistic from these, 0 when there is no token, as a named tuple with the fields of the docstring
	#
	# EXAMPLE:
	# >>> tokenisation_statistics(["hello", "world"], CharTokeniser("helowrd")).compression_ratio
	# 1.0
	sequences = [encode(tokeniser, text) for text in texts]
	lengths = length.(sequences)
	total = sum(lengths; init = 0)
	characters = sum(length, texts; init = 0)
	tokens = reduce(vcat, sequences; init = Int[])
	return (vocabulary_size = vocabulary_size(tokeniser),
		mean_length = isempty(lengths) ? 0.0 : total / length(lengths),
		max_length = maximum(lengths; init = 0),
		total_tokens = total,
		compression_ratio = total == 0 ? 0.0 : characters / total,
		unique_tokens = length(unique(tokens)),
		unknown_fraction = total == 0 ? 0.0 : count(==(UNKNOWN_ID), tokens) / total)
end
