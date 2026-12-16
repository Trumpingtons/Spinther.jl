# Builds, from each module of the course, `course/NN_name.jl`, its three products:
#
# - `notebooks/NN_name.ipynb`, the notebook the learner works in: every cell, with the code between `# BEGIN SOLUTION`
#   and `# END SOLUTION` left for the learner to write;
# - `src/name.jl`, the module's code in the package: its `export` cells, solutions included;
# - `test/modules/NN_name.jl`, its tests: its `test` cells, which the package's tests run.
#
# A module's file is the only one to edit: the three products are written again from it, and the package's tests check
# that they are up to date.
#
#     julia scripts/build_course.jl            # every module
#     julia scripts/build_course.jl --check    # only check that the products are up to date

const ROOT = dirname(@__DIR__)
const BEGIN_SOLUTION = "# BEGIN SOLUTION"
const END_SOLUTION = "# END SOLUTION"

"""A cell of a module: its kind, `:markdown`, `:export`, `:test` or `:code`, and its text."""
struct Cell
	kind::Symbol
	text::String
end

"""The cells of the module in `file`: each begins with a line `# %%`, the lines before the first are left out."""
function cells(file)
	result = Cell[]
	kind, lines = nothing, String[]
	flush() = kind === nothing || push!(result, Cell(kind, cell_text(kind, lines)))
	for line in eachline(file)
		if startswith(line, "# %%")
			flush()
			tag = strip(line[5:end])
			kind = tag == "[markdown]" ? :markdown : tag == "export" ? :export : tag == "test" ? :test : tag == "" ? :code :
				error("$(file): unknown cell `$(line)`")
			lines = String[]
		elseif kind !== nothing
			push!(lines, line)
		end
	end
	flush()
	return result
end

"""The text of a cell from its lines: for a text cell, what is between `#=` and `=#`."""
function cell_text(kind, lines)
	if kind == :markdown
		first_line, last_line = findfirst(==("#="), lines), findlast(==("=#"), lines)
		(first_line === nothing || last_line === nothing) && error("a text cell must be between #= and =#: $(first(lines, 3))")
		lines = lines[(first_line + 1):(last_line - 1)]
	end
	return strip(join(lines, "\n"), '\n')
end

"""The code of an `export` cell as the learner gets it: each solution replaced by a line to write it."""
function student_code(text)
	out = String[]
	inside = false
	for line in split(text, '\n')
		if strip(line) == BEGIN_SOLUTION
			inside && error("$(BEGIN_SOLUTION) inside a solution")
			inside = true
			indent = line[1:(first(findfirst(BEGIN_SOLUTION, line)) - 1)]
			push!(out, indent * "# YOUR CODE HERE", indent * "error(\"Not written yet: see the TODO above\")")
		elseif strip(line) == END_SOLUTION
			inside || error("$(END_SOLUTION) without $(BEGIN_SOLUTION)")
			inside = false
		elseif !inside
			push!(out, line)
		end
	end
	inside && error("$(BEGIN_SOLUTION) without $(END_SOLUTION)")
	return join(out, "\n")
end

"""The code of the package from an `export` cell: the solutions in, their markers out."""
package_code(text) = join(filter(line -> strip(line) ∉ (BEGIN_SOLUTION, END_SOLUTION), split(text, '\n')), "\n")

"""`s` as a JSON string."""
function json_string(s)
	io = IOBuffer()
	print(io, '"')
	for c in s
		if c == '"'
			print(io, "\\\"")
		elseif c == '\\'
			print(io, "\\\\")
		elseif c == '\n'
			print(io, "\\n")
		elseif c == '\t'
			print(io, "\\t")
		elseif c == '\r'
			print(io, "\\r")
		elseif c < ' '
			print(io, "\\u", string(UInt16(c); base = 16, pad = 4))
		else
			print(io, c)
		end
	end
	print(io, '"')
	return String(take!(io))
end

"""The lines of `text` as a notebook keeps them: each with its newline but the last."""
function source_json(text)
	lines = split(text, '\n')
	parts = [json_string(i < length(lines) ? line * "\n" : line) for (i, line) in enumerate(lines)]
	return "[\n" * join(("    " * part for part in parts), ",\n") * "\n   ]"
end

"""The notebook of the cells, as the learner opens it."""
function notebook(cells)
	entries = map(cells) do cell
		if cell.kind == :markdown
			"  {\n   \"cell_type\": \"markdown\",\n   \"metadata\": {},\n   \"source\": $(source_json(cell.text))\n  }"
		else
			code = cell.kind == :export ? student_code(cell.text) : cell.text
			"  {\n   \"cell_type\": \"code\",\n   \"execution_count\": null,\n   \"metadata\": {},\n   \"outputs\": [],\n   \"source\": $(source_json(code))\n  }"
		end
	end
	metadata = "{\n  \"kernelspec\": {\n   \"display_name\": \"Julia\",\n   \"language\": \"julia\",\n   \"name\": \"julia\"\n  },\n  \"language_info\": {\n   \"name\": \"julia\"\n  }\n }"
	return "{\n \"cells\": [\n" * join(entries, ",\n") * "\n ],\n \"metadata\": $(metadata),\n \"nbformat\": 4,\n \"nbformat_minor\": 5\n}\n"
end

"""The header of a file written from the module `name`."""
header(name) = "# Written by scripts/build_course.jl from course/$(name).jl: edit that file, not this one.\n\n"

"""The three products of the module `name` (such as `01_tensor`): their paths and their contents."""
function products(name)
	all = cells(joinpath(ROOT, "course", "$(name).jl"))
	short = replace(name, r"^\d+_" => "")
	code = join((package_code(cell.text) for cell in all if cell.kind == :export), "\n\n")
	tests = join((cell.text for cell in all if cell.kind == :test), "\n\n")
	return [
		joinpath(ROOT, "notebooks", "$(name).ipynb") => notebook(all),
		joinpath(ROOT, "src", "$(short).jl") => header(name) * code * "\n",
		joinpath(ROOT, "test", "modules", "$(name).jl") => header(name) * tests * "\n",
	]
end

"""The modules of the course, in their order."""
modules() = sort([splitext(file)[1] for file in readdir(joinpath(ROOT, "course")) if occursin(r"^\d+_.*\.jl$", file)])

"""The products that are not as their modules would write them."""
stale() = [path for name in modules() for (path, content) in products(name) if !isfile(path) || read(path, String) != content]

if abspath(PROGRAM_FILE) == @__FILE__
	if "--check" in ARGS
		paths = stale()
		isempty(paths) || (println("Not up to date: ", join(relpath.(paths, ROOT), ", ")); exit(1))
		println("Every product is up to date.")
	else
		for name in modules(), (path, content) in products(name)
			mkpath(dirname(path))
			write(path, content)
			println("Wrote ", relpath(path, ROOT))
		end
	end
end
