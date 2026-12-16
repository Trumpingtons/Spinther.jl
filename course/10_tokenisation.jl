# Module 10 of Spinther: Tokenisation.
# The source of notebooks/10_tokenisation.ipynb, src/tokenisation.jl and test/modules/10_tokenisation.jl, written from
# it by scripts/build_course.jl: edit this file, never those. Its cells are as those of course/01_tensor.jl.

# %% [markdown]
#=
# Module 10: Tokenisation

Welcome to Module 10! You are about to build the bridge from text to numbers: a tokeniser cuts a text into pieces,
tokens, and gives each its number in a vocabulary, the numbers a language model reads and writes.

*Spinther is a Julia port of [TinyTorch](https://mlsysbook.ai/tinytorch/), the companion of the textbook
[Machine Learning Systems](https://mlsysbook.ai) by Vijay Janapa Reddi (Harvard University). This module follows
TinyTorch's Module 10: its text, adapted from TinyTorch's, is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); its code is MIT.*

## 🔗 Prerequisites & Progress
**You've Built**: Tensors, layers, losses, autograd, optimisers, the training loop and convolutions (Modules 01 to
09), all of them on numbers.
**You'll Build**: `CharTokeniser`, a character for each token, and `BPETokeniser`, which learns its tokens from a
corpus by byte-pair encoding (BPE), with the functions that tokenise a dataset and measure a tokeniser.
**You'll Enable**: Language models: Module 11 turns each token's number into a vector.

**Connection Map**:
```
Text → Tokenisation → token numbers → Embeddings (Module 11) → Attention (Module 12) → Transformers (Module 13)
```

## 🎯 Learning Objectives
By the end of this module, you will:
1. Write a character tokeniser, with a number for every character a corpus holds and one for those it does not
2. Write byte-pair encoding: count the pairs of neighbouring tokens, merge the most frequent, and again
3. Encode new text by replaying the merges in the order they were learned, and decode it back
4. Measure the trade-off of a vocabulary's size: fewer tokens for each text, a larger table for each token
5. Measure what encoding and training cost, and two ways production tokenisers make them cheaper
=#

# %% [markdown]
#=
## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `notebooks/10_tokenisation.ipynb`.
**Building Side:** The same code is in the package, in `src/tokenisation.jl`.

```julia
using Spinther   # CharTokeniser, BPETokeniser, encode, decode, train!, and Modules 01 to 09
```

**Why this matters:**
- **Learning:** the whole of a tokeniser, training and encoding, in plain loops over strings
- **Building:** its output, a vector of token numbers, is the input of Module 11's embedding
- **Comparison:** TinyTorch's tokenisers are Python classes with `encode` and `decode` methods. Here a tokeniser is
  a type and `encode` and `decode` are functions with a method for each, as in Julia's own tokenisers (BytePairEncoding.jl,
  a part of the Transformers.jl ecosystem). Token numbers count from 1, as Julia's indices do, so that a token's
  number is its row of the embedding table, and `<UNK>`, the token of what the vocabulary lacks, is number 1
=#

# %% [markdown]
#=
## 📋 Module Dependencies

**Prerequisites**: none. This module works on strings, vectors and dictionaries of Julia itself.

**External Dependencies**: none.

**Spinther Dependencies**: none. Module 11 is the first to put token numbers into an array.

**Dependency Flow**:
```
String → split into words → symbols → merges → token strings → numbers (Vector{Int}) → Module 11
```
=#

# %% [markdown]
#=
## 📖 Read in the Textbook

In *Introduction to Machine Learning Systems* (Reddi), version 0.8.3,
[mlsysbook.ai](https://mlsysbook.ai/vol1/), by section and page of its PDF:

- **8.4.2.2 Preprocessing** (p. 426): tokenisation as one of the transformations a training pipeline runs on the
  host's processors while the accelerator waits for its batches.
- **Example 8.1, GPT-2 language model data pipeline** (p. 427): a BPE tokeniser of 50,257 tokens on one core at
  50,000 tokens a second takes 655.4 ms for a batch of 32 sequences of 1,024 tokens, longer than the accelerator's
  step; 📊 measures your tokeniser against that rate.

In *Speech and Language Processing* (Jurafsky and Martin), draft of 2026-08-19,
[web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/):

- **2.3 Unicode** (p. 39): code points and UTF-8, where a character takes one to four bytes, which is why a
  production tokeniser starts from bytes rather than characters.
- **2.4 Subword Tokenization: Byte-Pair Encoding** (p. 42): the training algorithm (2.4.1, p. 43), worked on a corpus
  of six words, and the encoder (2.4.2, p. 45), which replays the merges on new text in the order they were learned.
  The book marks a word's leading space, as GPT's tokenisers do; this module marks its end, as TinyTorch does.
=#

# %% export
export Tokeniser, UNKNOWN_TOKEN, UNKNOWN_ID, END_OF_WORD, encode, decode, vocabulary_size, check_ids
export CharTokeniser, build_vocabulary!
export word_symbols, count_pairs, most_frequent_pair, merge_symbols, merge_pair!
export BPETokeniser, train!, apply_merges
export create_tokeniser, tokenise_dataset, tokenisation_statistics

# %% [markdown]
#=
## 💡 Introduction: Why Tokenisation?

A network computes on numbers; a text is a sequence of characters of any length, from an alphabet without end
(names, typing errors, other scripts). A tokeniser does four things:

1. **Segmentation**: cut the text into tokens: characters, pieces of words, or words
2. **Lookup**: give each token its number in a vocabulary of $V$ tokens, from 1 to $V$
3. **The unknown**: give a token the vocabulary lacks the number of `<UNK>`, 1
4. **Decoding**: turn numbers back into text, which is how a language model's output is read

| | Text | Network | The tokeniser's answer |
|:---|:---|:---|:---|
| **Unit** | characters | vectors of numbers | a token, then its number, then (Module 11) its vector |
| **Vocabulary** | without end | a table of $V$ rows | pieces of words, so that a rare word is made of known pieces |
| **Length** | any | the sequence length $T$ of a batch | shorter sequences when tokens are longer |
| **Cost** | reading | attention grows with $T^2$ (Module 12) | fewer tokens make it quadratically cheaper |
=#

# %% [markdown]
#=
## 📐 Foundations: Tokenisation Strategies

The choice of tokens trades the size of the vocabulary, $V$, against the length of the sequences, $T$.

### Characters

The vocabulary of a corpus $\{\text{"hello"}, \text{"world"}\}$ is `<UNK>` and its characters, sorted:

| Token | `<UNK>` | `d` | `e` | `h` | `l` | `o` | `r` | `w` |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Number** | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |

$$\text{"hello"} \xrightarrow{\text{encode}} [4, 3, 5, 5, 6] \xrightarrow{\text{decode}} \text{"hello"}$$

### Characters, Subwords and Words

| | Characters | Subwords (BPE) | Words |
|:---|:---|:---|:---|
| **Vocabulary $V$** | about 100 to 300 | about 10,000 to 200,000 | hundreds of thousands |
| **Tokens for 1,000 words** | about 5,000 | about 1,300 | 1,000 |
| **Unknown tokens** | only unseen characters | none, with a byte for every character | every unseen word, plural or name |
| **Embedding table, $D = 4{,}096$, `Float32`** | about 1.6 MB | about 0.16 to 3.3 GB | more |
| **Attention's $T^2$ for 1,000 words** | 25 million | 1.7 million | 1 million |

Subwords are the compromise of every large language model: a vocabulary of a few tens of thousands of tokens makes
sequences about four times shorter than characters, and a word never seen is still made of pieces that were.
=#

# %% [markdown]
#=
## 🏗️ Implementation: Building Tokenisers

### The Interface

A tokeniser is any type below `Tokeniser` with two methods:

| Function | Takes | Returns | Promise |
|:---|:---|:---|:---|
| `encode(tokeniser, text)` | a string | `Vector{Int}` | every number between 1 and $V$; 1 for what is unknown |
| `decode(tokeniser, ids)` | numbers | a string | known tokens come back as they were |

In Julia an interface is a set of functions, not a class to inherit from: a type that lacks a method gives a
`MethodError` that names the function and the type, so the base type needs no method that only raises an error, as
TinyTorch's does. These pieces are given, with `vocabulary_size` and `check_ids`, which refuses a number outside the
vocabulary rather than decode it as something it is not.
=#

# %% export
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

# %% [markdown]
#=
### 🧪 Unit Test: The Interface

**What we're testing**: a tokeniser without methods, and numbers outside a vocabulary
**Why it matters**: the interface is what Module 11 relies on
**Expected**: a `MethodError` for the missing methods, an `ArgumentError` for a number out of range
=#

# %% test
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

# %% [markdown]
#=
## 🏗️ The Character Tokeniser: an Alphabet as Vocabulary

For the corpus $[\text{"hello"}, \text{"world"}]$:

1. **The alphabet**: its characters, each once, sorted: `d e h l o r w`. Neither word has a space, so no space token;
   a corpus of sentences would have one
2. **The vocabulary**: `<UNK>` first, then the alphabet: 8 tokens
3. **Encoding**: each character to its number, `"hello"` to `[4, 3, 5, 5, 6]`; a character not in the alphabet, as
   `!`, to 1
4. **Decoding**: each number to its token, joined

A Julia `String` is UTF-8 and iterating over it gives its characters, `Char`s, whatever their number of bytes:
`"héllo"` has 5 characters and 6 bytes, `length` counts the first and `ncodeunits` the second. A character tokeniser
in Julia is therefore a tokeniser of Unicode characters, not of bytes.

The tokeniser holds its vocabulary as strings, `vocabulary[i]` the token of number `i`, and a dictionary from each
character to its number:
=#

# %% export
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
	# BEGIN SOLUTION
	distinct = unique(collect(Char, characters))
	return CharTokeniser([UNKNOWN_TOKEN; string.(distinct)], Dict(c => i + 1 for (i, c) in enumerate(distinct)))
	# END SOLUTION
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
	# BEGIN SOLUTION
	characters = Set{Char}()
	for text in corpus
		union!(characters, text)
	end
	fresh = CharTokeniser(sort!(collect(characters)))
	tokeniser.vocabulary, tokeniser.ids = fresh.vocabulary, fresh.ids
	return tokeniser
	# END SOLUTION
end

function encode(tokeniser::CharTokeniser, text::AbstractString)
	# TODO: The number of each character of `text`, `UNKNOWN_ID` for one the dictionary lacks.
	#
	# EXAMPLE:
	# >>> encode(CharTokeniser(['h', 'e', 'l', 'o']), "hello!")
	# [2, 3, 4, 4, 5, 1]
	#
	# HINT: `get(dictionary, key, default)`, over the characters of `text`
	# BEGIN SOLUTION
	return [get(tokeniser.ids, character, UNKNOWN_ID) for character in text]
	# END SOLUTION
end

function decode(tokeniser::CharTokeniser, ids)
	check_ids(tokeniser, ids)
	# TODO: The tokens of the numbers, joined into one string.
	#
	# EXAMPLE:
	# >>> decode(CharTokeniser(['h', 'e', 'l', 'o']), [2, 3, 4, 4, 5])
	# "hello"
	# BEGIN SOLUTION
	return join(tokeniser.vocabulary[id] for id in ids)
	# END SOLUTION
end

Base.show(io::IO, tokeniser::CharTokeniser) = print(io, "CharTokeniser(", vocabulary_size(tokeniser), " tokens)")

# %% [markdown]
#=
### 🧪 Unit Test: The Character Tokeniser

**What we're testing**: the vocabulary, encoding and decoding, an unknown character, and a vocabulary built again
**Why it matters**: the simplest tokeniser, and the base of every other
**Expected**: the numbers of the example, 1 for `!`, and a new vocabulary that replaces the old
=#

# %% test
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

# %% [markdown]
#=
A character tokeniser needs no training and knows every text written in the characters it saw; its price is length,
a token for every character, and tokens that carry little meaning of their own.

## 🏗️ Byte-Pair Encoding: Subwords Learned from Frequency

Byte-pair encoding (Sennrich, Haddow and Birch, 2016, after Gage's compression algorithm of 1994) builds a vocabulary
by merging, again and again, the two neighbouring tokens that occur together most often. Each word of the corpus
starts as its characters, the last marked as the end of the word; this module marks it by a space joined to the
last character, `END_OF_WORD`, which the textbook draws `</w>`. A space cannot be a character of a word, since
`split` has cut the text at its spaces.

### Training, Step by Step

The corpus $[\text{"hello"}, \text{"hello"}, \text{"help"}]$: "hello" twice, "help" once.

**Step 1, the alphabet**: every character, both as itself and as the end of a word, so that a new word ending in any
of them still has tokens:

$$\text{"hello"} \to [\texttt{h}, \texttt{e}, \texttt{l}, \texttt{l}, \texttt{o</w>}], \qquad \text{"help"} \to [\texttt{h}, \texttt{e}, \texttt{l}, \texttt{p</w>}]$$

$$V_{\text{base}} = [\texttt{<UNK>}, \texttt{e}, \texttt{e</w>}, \texttt{h}, \texttt{h</w>}, \texttt{l}, \texttt{l</w>}, \texttt{o}, \texttt{o</w>}, \texttt{p}, \texttt{p</w>}], \qquad |V_{\text{base}}| = 11$$

**Step 2, the pairs**: each pair of neighbours counts as often as its word:
$$\text{count}(p) = \sum_{w} \text{frequency}(w) \cdot \text{occurrences of } p \text{ in } w$$

| Pair | Words | Count |
|:---|:---|---:|
| `(e, l)` | hello, help | $2 + 1 = 3$ |
| `(h, e)` | hello, help | $2 + 1 = 3$ |
| `(l, l)` | hello | 2 |
| `(l, o</w>)` | hello | 2 |
| `(l, p</w>)` | help | 1 |

**Step 3, the merge**: the most frequent pair becomes a token, everywhere. Two pairs tie at 3. Python's `Counter`,
which TinyTorch uses, breaks a tie toward the pair it counted first; a Julia `Dict` has no such order, so here a tie
goes to the smaller pair, compared as strings, `(e, l)` before `(h, e)`, which makes training give the same merges on
every machine. Either rule gives a valid tokeniser; they give different ones.

**Step 4, again**, until the vocabulary has the size asked for or no pair is left:

| Merge | Pair | New token | hello | help | $V$ |
|:---|:---|:---|:---|:---|---:|
| | | | `h e l l o</w>` | `h e l p</w>` | 11 |
| 1 | `(e, l)` | `el` | `h el l o</w>` | `h el p</w>` | 12 |
| 2 | `(h, el)` | `hel` | `hel l o</w>` | `hel p</w>` | 13 |
| 3 | `(hel, l)` | `hell` | `hell o</w>` | `hel p</w>` | 14 |
| 4 | `(hell, o</w>)` | `hello</w>` | `hello</w>` | `hel p</w>` | 15 |
| 5 | `(hel, p</w>)` | `help</w>` | `hello</w>` | `help</w>` | 16 |

Merge 3 chose `(hel, l)` over `(l, o</w>)`, both at 2, by the same rule. Five merges, and each word of this corpus is
one token: on a real corpus, the merges find the frequent words, and the stems, prefixes and endings of the others.

### Counting the Pairs

The training holds the corpus as two dictionaries: from each word to its count, and from each word to its symbols,
the tokens it is made of so far. Counting the pairs is one walk over the words:
=#

# %% export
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
	# BEGIN SOLUTION
	isempty(word) && return String[]
	symbols = [string(character) for character in word]
	symbols[end] *= END_OF_WORD
	return symbols
	# END SOLUTION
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
	# BEGIN SOLUTION
	counts = Dict{Tuple{String, String}, Int}()
	for (word, frequency) in frequencies
		pieces = symbols[word]
		for i in 1:(length(pieces) - 1)
			pair = (pieces[i], pieces[i + 1])
			counts[pair] = get(counts, pair, 0) + frequency
		end
	end
	return counts
	# END SOLUTION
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

# %% [markdown]
#=
### 🧪 Unit Test: Counting the Pairs

**What we're testing**: a word's symbols, and the pairs of two words, each counted by its word's frequency
**Why it matters**: the most frequent pair is the next merge
**Expected**: "hello" 3 times and "help" once: `(h, e)` and `(e, l)` 4, `(l, l)` 3, `(l, p</w>)` 1
=#

# %% test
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

# %% [markdown]
#=
### Merging a Pair

Merging the pair $(a, b)$ in a word is one walk along its symbols: where the symbol and the next are $a$ and $b$, the
merged symbol $ab$, and a step of two; elsewhere the symbol, and a step of one.

| Position | Symbols | Same as `(h, e)`? | Out | Step |
|:---|:---|:---|:---|---:|
| 1 | `h`, `e` | yes | `he` | 2 |
| 3 | `l`, `l` | no | `l` | 1 |
| 4 | `l`, `o</w>` | no | `l` | 1 |
| 5 | `o</w>` | the last | `o</w>` | 1 |

Training merges the pair in every word; encoding (below) merges it in one. Both use `merge_symbols`, which leaves
the vector it is given as it was and returns a new one.
=#

# %% export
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
	# BEGIN SOLUTION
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
	# END SOLUTION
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
	# BEGIN SOLUTION
	map!(pieces -> merge_symbols(pieces, pair), values(symbols))
	return pair[1] * pair[2]
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: Merging a Pair

**What we're testing**: a pair merged in every word, a second merge on the first, and a pair that is nowhere
**Why it matters**: merging is how the vocabulary grows
**Expected**: TinyTorch's cases: `(h, e)`, then `(l, l)`, which only "hello" has
=#

# %% test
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

# %% [markdown]
#=
### The BPE Tokeniser

The tokeniser keeps three things: its vocabulary, the merges in the order they were learned, and a dictionary from
each token to its number.

| Stage | Function | What it does |
|:---|:---|:---|
| **Training** | `train!(tokeniser, corpus)` | counts the words, then merges the most frequent pair until the vocabulary has its size |
| **Encoding** | `encode(tokeniser, text)` | cuts the text into words, each into its symbols, and replays every merge on them, in order |
| **Decoding** | `decode(tokeniser, ids)` | joins the tokens; the ends of words are spaces already |

#### The Merges Are Replayed in Their Order

A merge builds on those before it: `(h, el)` needs the `el` of an earlier merge. Encoding replays the merges in the
order training learned them, as the textbook's encoder does (2.4.2); in another order, a later merge finds nothing
to merge, and the text stays in short pieces.

#### What the Way Back Keeps

`decode(encode(text))` keeps the words and their order, but not the spaces between them: encoding cuts the text at
any run of spaces, tabs or new lines, and decoding puts one space between words. `"hello  world"` and
`"hello\nworld"` both come back as `"hello world"`. GPT-2's tokeniser keeps them by making a word's leading space part
of its first token; the character tokeniser keeps them, as a space is one of its characters.

The type and its constructor are given; you write the training, the replay, encoding and decoding.
=#

# %% export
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
	# BEGIN SOLUTION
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
	# END SOLUTION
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
	# BEGIN SOLUTION
	for pair in tokeniser.merges
		symbols = merge_symbols(symbols, pair)
	end
	return symbols
	# END SOLUTION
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
	# BEGIN SOLUTION
	ids = Int[]
	for word in split(text), token in apply_merges(tokeniser, word_symbols(word))
		push!(ids, get(tokeniser.ids, token, UNKNOWN_ID))
	end
	return ids
	# END SOLUTION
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
	# BEGIN SOLUTION
	return join(split(join(tokeniser.vocabulary[id] for id in ids)), " ")
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: The BPE Tokeniser

**What we're testing**: the merges of 📐's example, a word never seen, a character never seen, and the way back
**Why it matters**: BPE is the tokeniser of every large language model
**Expected**: 📐's five merges and 16 tokens; "hell", never seen, in two known tokens; "x", never seen, as `<UNK>`
=#

# %% test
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

# %% [markdown]
#=
### Subwords on Real Text

On a real corpus, the first merges find the frequent pairs of letters and the most frequent words: on this course's
text, `th`, then `the</w>`, `at`, `in`, `er`, and Markdown's `**` as tenth. Endings follow, `ing</w>`, `tion</w>`,
and then longer words. A rare word is cut into the pieces it shares with frequent ones:
📊 trains a tokeniser on the text of this course's first seven modules, and the ⭐ Aha moment shows how it cuts a
sentence it never saw.

## 🔧 Integration: Bringing It Together

A tokeniser runs on the host's processor before anything reaches the accelerator (the textbook's 8.4.2.2):

| Stage | In | Out | Here |
|:---|:---|:---|:---|
| **1. Tokenisation** | a text | token numbers | `encode` |
| **2. A length at most** | sequences of any length | sequences of $T_{\max}$ at most | `tokenise_dataset` |
| **3. A batch** | sequences of different lengths | a matrix $(T, B)$ | Module 11, with a token for padding |
| **4. Embedding** | $(T, B)$ numbers | $(D, T, B)$ vectors | Module 11 |

Stage 2 cuts the long sequences and leaves the short ones short, so its sequences are not yet a matrix: filling the
rest of each needs a padding token, which Module 11 adds beside its embedding table.

- **`create_tokeniser(strategy; vocabulary_size, corpus)`**: a character tokeniser, `:char`, or a BPE one, `:bpe`,
  trained on `corpus` when it is given
- **`tokenise_dataset(texts, tokeniser; max_length)`**: each text encoded, cut to `max_length` tokens
- **`tokenisation_statistics(texts, tokeniser)`**: the vocabulary's size, the sequences' lengths, and the
  characters for each token
=#

# %% export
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
	# BEGIN SOLUTION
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
	# END SOLUTION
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
	# BEGIN SOLUTION
	return [max_length === nothing ? encode(tokeniser, text) : first(encode(tokeniser, text), max_length)
		for text in texts]
	# END SOLUTION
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
	# BEGIN SOLUTION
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
	# END SOLUTION
end

# %% [markdown]
#=
### 🧪 Unit Test: The Tools of a Dataset

**What we're testing**: both strategies, the length at most, and the statistics
**Why it matters**: these are the tokeniser's interface to a training pipeline
**Expected**: the right types, no sequence longer than asked, and a compression ratio of 1 for characters
=#

# %% test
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

# %% [markdown]
#=
## 📊 Systems Analysis: The Costs of a Vocabulary

A tokeniser is measured on text it was not trained on. The corpus here is the text of this course: the text cells of
Modules 01 to 07 to train on, about 32,318 words, and those of Modules 08 and 09, about
10,868 words, to measure on; English with the mathematics, Julia names and symbols of a technical text.
The text cells are read from the files of `course/` in the package.
=#

# %%
import Spinther

"""The text cells of the course's modules `numbers`, from the files of `course/` in the package."""
function course_text(numbers)
	folder = joinpath(pkgdir(Spinther), "course")
	texts = String[]
	for file in sort(readdir(folder))
		occursin(r"^\d\d_.*\.jl$", file) && parse(Int, file[1:2]) in numbers || continue
		for cell in eachmatch(r"# %% \[markdown\]\n#=\n(.*?)\n=#"s, read(joinpath(folder, file), String))
			push!(texts, cell.captures[1])
		end
	end
	return texts
end

"""Milliseconds of the fastest of `runs` calls of `f`, after one to compile it."""
function milliseconds(f; runs = 3)
	f()
	return minimum(1000 * @elapsed(f()) for _ in 1:runs)
end

word_count(texts) = sum(text -> length(split(text)), texts)

training_texts, held_out_texts = course_text(1:7), course_text(8:9)
println("Training: ", word_count(training_texts), " words; held out: ", word_count(held_out_texts), " words")

# %% [markdown]
#=
### Vocabulary Size Against Sequence Length

Each tokeniser is trained on Modules 01 to 07 and measured on 08 and 09: its vocabulary, the tokens it makes of the
held-out text, the characters for each token, the share of `<UNK>`, and two costs downstream: an embedding table of
$D = 768$ (GPT-2's smallest) in `Float32`, which grows with $V$, and attention's $T^2$, relative to characters.
=#

# %%
function analyze_vocabulary_sizes()
	println("📊 Vocabulary Size Against Sequence Length")
	println(rpad("Tokeniser", 12), lpad("V", 7), lpad("Tokens", 9), lpad("Chars/token", 13), lpad("<UNK>", 8),
		lpad("Table (MB)", 12), lpad("T² vs chars", 13), lpad("Training", 11))
	baseline = nothing
	for (name, strategy, size) in (("Characters", :char, 0), ("BPE 500", :bpe, 500), ("BPE 1000", :bpe, 1000),
		("BPE 2000", :bpe, 2000), ("BPE 4000", :bpe, 4000))
		local tokeniser
		seconds = @elapsed tokeniser = create_tokeniser(strategy; vocabulary_size = size, corpus = training_texts)
		statistics = tokenisation_statistics(held_out_texts, tokeniser)
		baseline = something(baseline, statistics.total_tokens)
		table = vocabulary_size(tokeniser) * 768 * 4 / 1e6
		println(rpad(name, 12), lpad(vocabulary_size(tokeniser), 7), lpad(statistics.total_tokens, 9),
			lpad(round(statistics.compression_ratio; digits = 2), 13),
			lpad(string(round(100statistics.unknown_fraction; digits = 2), "%"), 8), lpad(round(table; digits = 2), 12),
			lpad(round((statistics.total_tokens / baseline)^2; digits = 3), 13),
			lpad(string(round(seconds; digits = 1), " s"), 11))
	end
end

analyze_vocabulary_sizes()

# %% [markdown]
#=
**What the measurement shows**: characters need 137 tokens and make 63,262 of the held-out text, one for each
character. BPE 500 halves that, 2.06 characters a token; BPE 4000 makes 3.69, 17,164 tokens, and attention's $T^2$ is
7.4% of the characters', 13.5 times less, for a table 29 times as large (12.29 MB against 0.42 MB at $D = 768$).
Each doubling of the vocabulary buys less: from 500 to 1,000 tokens, 20% fewer tokens; from 2,000 to 4,000, 14%.
`<UNK>` stays below 0.05% of the tokens: six characters of Modules 08 and 09 that 01 to 07 never used, the lines of a
diagram (`┐`, `├`, `┘`), two superscripts and `±`. Its share grows with the vocabulary only because the other tokens
become fewer. Training takes longer as the vocabulary grows, from 1.9 s to 9.7 s; the next measurements show why.
=#

# %% [markdown]
#=
### The Speed of Encoding: Replay, Ranks and a Cache

Your `encode` replays every merge on every word: its time grows with the number of merges, $M$, whatever the word.
Production tokenisers (GPT-2's, `tiktoken`) do two other things:

- **Ranks**: a dictionary from each pair to its place among the merges; a word merges, again and again, its pair of
  lowest rank, until none of its pairs is a merge. The work grows with the word's length, not with $M$, and gives the
  same tokens: a merge made from a token can only have been learned after that token, so no merge is skipped.
- **A cache**: a dictionary from each word to its numbers. Words repeat (the hundred most frequent make about half of
  an English text), so most words are looked up rather than encoded.

The three on the held-out text, with BPE 2000, against the textbook's 50,000 tokens a second for one core
(Example 8.1):
=#

# %%
"""`text` encoded by ranks: each word merges its pair of lowest rank until no pair is a merge."""
function encode_by_rank(tokeniser::BPETokeniser, text::AbstractString, ranks::Dict{Tuple{String, String}, Int})
	ids = Int[]
	for word in split(text)
		symbols = word_symbols(word)
		while length(symbols) > 1
			best, best_rank = 0, typemax(Int)
			for i in 1:(length(symbols) - 1)
				rank = get(ranks, (symbols[i], symbols[i + 1]), typemax(Int))
				rank < best_rank && ((best, best_rank) = (i, rank))
			end
			best_rank == typemax(Int) && break
			symbols = merge_symbols(symbols, (symbols[best], symbols[best + 1]))
		end
		append!(ids, get(tokeniser.ids, symbol, UNKNOWN_ID) for symbol in symbols)
	end
	return ids
end

"""
`text` encoded word by word through `cache`, a dictionary from each word to its numbers, filled as it goes: a word
not in it is encoded by ranks.
"""
function encode_cached(tokeniser::BPETokeniser, text::AbstractString, ranks::Dict{Tuple{String, String}, Int},
	cache::Dict{String, Vector{Int}})
	ids = Int[]
	for word in split(text)
		append!(ids, get!(() -> encode_by_rank(tokeniser, word, ranks), cache, word))
	end
	return ids
end

function analyze_encoding_speed()
	println("📊 The Speed of Encoding (BPE 2000, held-out text)")
	tokeniser = create_tokeniser(:bpe; vocabulary_size = 2000, corpus = training_texts)
	ranks = Dict(pair => rank for (rank, pair) in enumerate(tokeniser.merges))
	replayed = [encode(tokeniser, text) for text in held_out_texts]
	@assert [encode_by_rank(tokeniser, text, ranks) for text in held_out_texts] == replayed "Ranks give the same tokens"
	tokens = sum(length, replayed)
	cache = Dict{String, Vector{Int}}()
	times = [
		"Replay every merge (yours)" => milliseconds(() -> foreach(text -> encode(tokeniser, text), held_out_texts)),
		"Ranks" => milliseconds(() -> foreach(text -> encode_by_rank(tokeniser, text, ranks), held_out_texts)),
		"Ranks and a cache, empty" => milliseconds(() -> foreach(text -> encode_cached(tokeniser, text, ranks,
			Dict{String, Vector{Int}}()), held_out_texts)),
		"Ranks and a cache, filled" => milliseconds(() -> foreach(text -> encode_cached(tokeniser, text, ranks, cache),
			held_out_texts))]
	println(rpad("Encoder", 30), lpad("Time (ms)", 11), lpad("Tokens a second", 17), lpad("× textbook", 12))
	for (name, time) in times
		rate = tokens / (time / 1000)
		println(rpad(name, 30), lpad(round(time; digits = 1), 11), lpad(round(Int, rate), 17),
			lpad(round(rate / 50_000; digits = 1), 12))
	end
	words = sum(text -> length(split(text)), held_out_texts)
	println(tokens, " tokens, ", words, " words, ", length(cache), " different words: the cache encodes ",
		round(100length(cache) / words; digits = 1), "% of them")
end

analyze_encoding_speed()

# %% [markdown]
#=
**What the measurement shows**: your replay encoded 17,973 tokens a second, about a third of the textbook's core
(and 4,385 in another run, on a machine busy with other work: timings vary, their ratios less). It merged each word
1,733 times, once for each merge, and nearly every merge found nothing to merge. Ranks gave the same tokens 91 times
faster, 1.6 million a second, 33 times the textbook's rate. A cache adds nothing on a first pass, where 26.8% of the
words are new and each is encoded once; on a second pass it is 10 times faster again, as every word is looked up and
none encoded. The textbook's tokeniser is no slow one: GPT-2's vocabulary has 50,257 tokens, and a text's words are
not the words it has already seen.
=#

# %% [markdown]
#=
### The Cost of Training: Count Everything, or Only What Changed

Your `train!` counts every pair of every word again after each merge: its time grows as the number of merges times
the size of the corpus. A merge changes only the words that hold its pair, so a trainer can count once, keep a
dictionary from each pair to the words that hold it, and after each merge subtract the old pairs of those words and
add their new ones. The same merges, by less work:
=#

# %%
"""
Trains `tokeniser` as `train!` does, the pairs counted once and then only those of the words each merge changes.
"""
function train_incremental!(tokeniser::BPETokeniser, corpus)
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
	counts = count_pairs(symbols, frequencies)
	holders = Dict{Tuple{String, String}, Set{String}}()
	for (word, pieces) in symbols, i in 1:(length(pieces) - 1)
		push!(get!(Set{String}, holders, (pieces[i], pieces[i + 1])), word)
	end
	while length(tokeniser.vocabulary) < tokeniser.target_size && !isempty(counts)
		pair = most_frequent_pair(counts)
		for word in collect(holders[pair])
			old, frequency = symbols[word], frequencies[word]
			for i in 1:(length(old) - 1)
				neighbours = (old[i], old[i + 1])
				counts[neighbours] -= frequency
				counts[neighbours] == 0 && delete!(counts, neighbours)
			end
			new = symbols[word] = merge_symbols(old, pair)
			for i in 1:(length(new) - 1)
				neighbours = (new[i], new[i + 1])
				counts[neighbours] = get(counts, neighbours, 0) + frequency
				push!(get!(Set{String}, holders, neighbours), word)
			end
		end
		token = pair[1] * pair[2]
		token in tokeniser.vocabulary || push!(tokeniser.vocabulary, token)
		push!(tokeniser.merges, pair)
	end
	return build_ids!(tokeniser)
end

function analyze_bpe_training()
	println("📊 The Cost of Training (Modules 01 to 07)")
	println(rpad("V", 7), lpad("Merges", 8), lpad("Count all (s)", 15), lpad("Incremental (s)", 17), lpad("Faster", 9))
	for size in (500, 1000, 2000, 4000)
		full = train!(BPETokeniser(; vocabulary_size = size), training_texts)
		incremental = train_incremental!(BPETokeniser(; vocabulary_size = size), training_texts)
		all_time = milliseconds(() -> train!(BPETokeniser(; vocabulary_size = size), training_texts); runs = 1) / 1000
		incremental_time = milliseconds(() -> train_incremental!(BPETokeniser(; vocabulary_size = size),
			training_texts); runs = 3) / 1000
		@assert incremental.merges == full.merges "The same merges"
		println(rpad(size, 7), lpad(length(full.merges), 8), lpad(round(all_time; digits = 2), 15),
			lpad(round(incremental_time; digits = 3), 17), lpad(string(round(Int, all_time / incremental_time), "×"), 9))
	end
	words = length(unique(word for text in training_texts for word in split(text)))
	println("The corpus: ", words, " different words, each counted again after every merge by train!")
end

analyze_bpe_training()

# %% [markdown]
#=
**What the measurement shows**: counting everything again took 0.94 s for 233 merges and 9.68 s for 3,733: the
time grows with the merges, a little less than in proportion, as words merged into fewer symbols have fewer pairs.
Counting only what changed gave the same merges 12 to 29 times faster, 0.387 s for 3,733 merges. What remains of its
time is `most_frequent_pair`, which still reads every count at each merge; a priority queue, which production trainers
keep, removes that as well.
=#

# %% [markdown]
#=
### The Memory of a Tokeniser and of Its Table

| Vocabulary $V$ | Tokeniser in memory | Embedding table, $D = 4{,}096$, `Float32` | Ratio |
|:---|---:|---:|---:|
| 1,000 | 95.5 KB | 16.4 MB | 172 |
| 4,000 | 433.8 KB | 65.5 MB | 151 |

`Base.summarysize` measures the tokeniser: its strings, its merges and its dictionary. The embedding table that
goes with it is $V \times D \times 4$ bytes, on the accelerator, and an untied output layer is as large again. The
tokeniser is never what limits a deployment; its vocabulary's size, through the table, can be.
=#

# %%
function analyze_tokeniser_memory()
	println("📊 The Memory of a Tokeniser and of Its Table")
	for size in (1000, 4000)
		tokeniser = train_incremental!(BPETokeniser(; vocabulary_size = size), training_texts)
		bytes = Base.summarysize(tokeniser)
		table = vocabulary_size(tokeniser) * 4096 * 4
		println("V = ", vocabulary_size(tokeniser), ": tokeniser ", round(bytes / 1e3; digits = 1), " KB, table ",
			round(table / 1e6; digits = 1), " MB, ", round(Int, table / bytes), " times the tokeniser")
	end
end

analyze_tokeniser_memory()

# %% [markdown]
#=
## 🧪 Module Integration Test

Every unit test again; then both tokenisers trained on a few sentences, encoding a sentence they never saw, through
the tools of a dataset.
=#

# %% test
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

# %% [markdown]
#=
## 🤔 ML Systems Reflection Questions

### Question 1: Which Memory Does a Vocabulary Cost?

**Question**: a vocabulary costs memory twice: the tokeniser's dictionaries on the host, and the embedding table on
the accelerator. Which one decides what hardware a model needs?

**Consider**:
- 📊's tokeniser of 4,000 tokens against its table at $D = 4{,}096$: what is the ratio, and does it depend on $V$?
- Llama 3's 128,256 tokens at $D = 4{,}096$ in `Float32`: how many GB for the input table, and for an untied output
  layer as well?
- Halving $D$ or halving $V$: which saves more of the table, and what does each cost elsewhere?

### Question 2: Shorter Sequences, Quadratically Cheaper

**Question**: a 1,000-character document, with characters and with a BPE tokeniser of 4.5 characters a token: how
many tokens each, and how much attention?

**Consider**:
- $T_{\text{char}} = 1{,}000$ and $T_{\text{bpe}} \approx 222$; attention's work grows with $T^2$: about 20 times less
- The values a model keeps for each token while generating (Module 18's cache) grow with $T$ alone: 4.5 times less.
  Why does one quantity follow $T^2$ and the other $T$?
- 📊's tokenisers on the held-out text: their characters for each token, and their $T^2$ relative to characters

### Question 3: The Unknown, Bytes, and Fairness

**Question**: your tokenisers give `<UNK>` for a character they never saw. Byte-level BPE (GPT-2) starts from the 256
values of a byte, so that every text has tokens. What does that cost?

**Consider**:
- 📊's `<UNK>` share on the held-out text: which characters did Modules 08 and 09 use that 01 to 07 did not?
- `ncodeunits("é") == 2`: a character outside ASCII is two to four bytes, so two to four tokens before any merge
- Merges are learned from frequent text: a language rare in the corpus stays in short pieces, more tokens for the
  same sentence. What does that do to its price, when an API charges by the token, and to its speed, when a model
  writes one token at each step?

### Question 4: Is the Tokeniser a Bottleneck?

**Question**: the textbook's Example 8.1: one core tokenising at 50,000 tokens a second takes 655.4 ms for a batch
that the accelerator processes in 596 ms. What would your tokeniser do in its place?

**Consider**:
- 📊's rates: how long would each of your encoders take for the batch's 32,768 tokens?
- Eight processes for the tokenisation, and the next batch tokenised while the accelerator works on this one
  (textbook, section 8.6): what remains of the wait?
- A chat service whose every request begins with the same long instructions: tokenise them once and keep the
  numbers, or keep what the model computed from them (Module 18)? Which saves more?

After these, consider: what surprised you most? Which trade-offs did you meet, memory or time, vocabulary or length?
=#

# %% [markdown]
#=
## ⭐ Aha Moment: Text Becomes Tokens

**What you built:** tokenisers that turn text into the numbers a network reads.

**Why it matters:** every language model reads and writes tokens, never characters: what a model can say, how long
a text it can read, and what each request costs are all counted in them. Here a tokeniser of 2,000 tokens, trained on
the first seven modules of this course, cuts a sentence it never saw.
=#

# %%
"""The tokens of `ids` in `tokeniser`, an end of word shown as `</w>`."""
show_tokens(tokeniser, ids) = join((replace(tokeniser.vocabulary[id], END_OF_WORD => "</w>") for id in ids), " | ")

function demo_tokenisation()
	println("🎯 AHA MOMENT: Text Becomes Tokens")
	tokeniser = create_tokeniser(:bpe; vocabulary_size = 2000, corpus = course_text(1:7))
	characters = create_tokeniser(:char; corpus = course_text(1:7))
	sentence = "Tokenisers turn unfamiliar words into familiar pieces"
	ids = encode(tokeniser, sentence)
	println("Text:       ", sentence)
	println("Numbers:    ", ids)
	println("Tokens:     ", show_tokens(tokeniser, ids))
	println("Decoded:    ", decode(tokeniser, ids))
	@assert decode(tokeniser, ids) == sentence
	println(length(sentence), " characters: ", length(encode(characters, sentence)), " character tokens, ",
		length(ids), " subword tokens")
	println("\"familiar\" and \"unfamiliar\" have no token of their own: both are made of the same pieces,")
	println("the second after \"un\"")
	println("✨ Text becomes tokens: language models start here!")
end

demo_tokenisation()

# %% [markdown]
#=
## 🚀 MODULE SUMMARY: Tokenisation

Congratulations! You have built the first stage of every language model.

### Key Accomplishments
- `CharTokeniser`: a token for each character a corpus holds, `<UNK>` for the others
- `count_pairs`, `merge_symbols` and `merge_pair!`, the steps of byte-pair encoding, and `BPETokeniser`, trained by
  `train!` and encoding by replaying its merges in order
- `create_tokeniser`, `tokenise_dataset` and `tokenisation_statistics`, the tokeniser's interface to a pipeline
- All tests pass (`test_module()`)

### Systems Insights Discovered
- **Vocabulary against length**: on text it never saw, BPE of 4,000 tokens made 3.69 characters a token, 13.5 times
  less attention than characters, for an embedding table 29 times as large; each doubling of the vocabulary bought
  less
- **The merges' order is the algorithm; replaying them is not**: ranks gave the same tokens as your replay, 91 times
  faster
- **Words repeat**: a cache of words made a second pass 10 times faster again, 327 times the textbook's core
- **Training counts too much**: counting only the pairs a merge changed gave the same merges up to 29 times faster
- **The table, not the tokeniser, takes the memory**: at $D = 4{,}096$ the table is 150 to 170 times the tokeniser

### Ready for Next Steps
Text is now an input of Spinther, as a vector of token numbers.

**Next**: Module 11 gives each token number a vector, in an embedding table, and each position a vector of its own.
=#
