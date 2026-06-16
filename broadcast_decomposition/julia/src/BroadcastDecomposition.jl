module BroadcastDecomposition

using LinearAlgebra
using Printf
using Statistics

include("tensor_ops.jl")
include("bd.jl")
include("cpd.jl")
include("tkd.jl")
include("trd.jl")

export bd, bhals
export cpd, cpals
export tkd, hooi
export trd, trals

end
