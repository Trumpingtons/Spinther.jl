using Spinther
using Test

include(joinpath(dirname(@__DIR__), "scripts", "build_course.jl"))

"""Runs the tests of the course module `name` against the package, in a module of their own; each throws if it fails."""
function run_module_tests(name)
	sandbox = Module(Symbol("Tests_", name))
	Core.eval(sandbox, :(using Spinther))
	Base.include(sandbox, joinpath(@__DIR__, "modules", "$(name).jl"))
	return true
end

@testset "Spinther" begin
	@testset "Products up to date" begin
		# The notebook, the package's code and the tests of each module are written from its file in course/
		@test isempty(stale())
	end
	@testset "Module $(name)" for name in modules()
		@test run_module_tests(name)
	end
end
