using Kindling
using Test

include(joinpath(dirname(@__DIR__), "scripts", "build_course.jl"))

@testset "Kindling" begin
	@testset "Products up to date" begin
		# The notebook, the package's code and the tests of each module are written from its file in course/
		@test isempty(stale())
	end
	@testset "Module 01: Tensor" begin
		# The tests of the notebook, run against the package's own code; each throws if it fails
		@test (include(joinpath(@__DIR__, "modules", "01_tensor.jl")); true)
	end
end
