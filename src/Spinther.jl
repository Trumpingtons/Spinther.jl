"""
    Spinther

A machine-learning framework built from nothing, as a course: tensors, automatic differentiation, layers, training,
convolutions, attention and transformers, then profiling, quantisation and acceleration, each written in Julia by the
learner, module by module. A Julia port of TinyTorch, the companion of the textbook Machine Learning Systems by
Vijay Janapa Reddi (Harvard University).

The code of each module is written from its file in `course/` by `scripts/build_course.jl`: it is the code the
learner writes in the module's notebook, as Spinther's authors wrote it.
"""
module Spinther

include("tensor.jl")
include("activations.jl")
include("layers.jl")
include("losses.jl")
include("dataloader.jl")
include("autograd.jl")
include("optimisers.jl")
include("training.jl")
include("convolutions.jl")
include("tokenisation.jl")
include("embeddings.jl")
include("attention.jl")
include("transformers.jl")
include("profiling.jl")
include("quantisation.jl")
include("compression.jl")
include("acceleration.jl")
include("memoisation.jl")
include("benchmarking.jl")
include("capstone.jl")

end
