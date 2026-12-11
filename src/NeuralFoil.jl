module NeuralFoil

using NPZ
using LsqFit
using LinearAlgebra

include("types.jl")
include("utilities.jl")
include("CST.jl")
include("net.jl")
include("analyze.jl")
include("derivatives.jl")
include("naca.jl")

export NetParameters, KulfanParameters, NeuralOutputs
export get_aero_from_dat_file, get_aero_from_coordinates, get_aero_from_kulfan_parameters
export DerivativeCache
export get_aero_jacobian_from_kulfan_parameters
export get_aero_alpha_re_derivatives_from_kulfan_parameters
export get_aero_coefficients_from_kulfan_parameters

end
