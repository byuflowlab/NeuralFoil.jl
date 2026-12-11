module NeuralFoilForwardDiffExt

using NeuralFoil
using ForwardDiff

"""
    input_partials(x, ::Type{ForwardDiff.Dual{Tg,V,N}})

Partials of input `x` as Float64, zero when `x` is not a Dual. A Dual with another tag is an error.
"""
function input_partials(
    x::ForwardDiff.Dual{Tg}, ::Type{ForwardDiff.Dual{Tg,V,N}}
) where {Tg,V,N}
    return convert(ForwardDiff.Partials{N,Float64}, ForwardDiff.partials(x))
end

function input_partials(
    x::ForwardDiff.Dual, ::Type{ForwardDiff.Dual{Tg,V,N}}
) where {Tg,V,N}
    throw(ArgumentError("input $(typeof(x)) does not have the tag $(Tg) of the outputs"))
end

function input_partials(x, ::Type{ForwardDiff.Dual{Tg,V,N}}) where {Tg,V,N}
    return zero(ForwardDiff.Partials{N,Float64})
end

"""
    aero_coefficients(::Type{ForwardDiff.Dual}, cache, kulfan_parameters, alpha, Re, n_crit, xtr_upper, xtr_lower)

Confidence, cl, cd, and cm of one case with ForwardDiff Duals as inputs. The values and the analytic Jacobian come from `aero_jacobian!`, and the partials of each output are the Jacobian times the partials of the inputs. The outputs are Float64 Duals, whatever the value type of the input Duals.

Only the Kulfan parameters, alpha, and Re may carry partials; with Duals in `n_crit`, `xtr_upper`, or `xtr_lower`, or nested Duals, the generic method differentiates through the network instead.
"""
function NeuralFoil.aero_coefficients(
    ::Type{D},
    cache,
    kulfan_parameters,
    alpha,
    Re,
    n_crit::AbstractFloat,
    xtr_upper::AbstractFloat,
    xtr_lower::AbstractFloat,
) where {Tg,V<:AbstractFloat,N,D<:ForwardDiff.Dual{Tg,V,N}}
    (; upper_weights, lower_weights, leading_edge_weight, TE_thickness) = kulfan_parameters

    # - Values and the analytic Jacobian - #
    values = KulfanParameters(
        ForwardDiff.value.(upper_weights),
        ForwardDiff.value.(lower_weights),
        ForwardDiff.value(leading_edge_weight[]),
        ForwardDiff.value(TE_thickness[]),
    )
    coefficients = NeuralFoil.aero_jacobian!(
        cache,
        values,
        ForwardDiff.value(alpha),
        ForwardDiff.value(Re),
        n_crit,
        xtr_upper,
        xtr_lower,
    )
    jacobian = cache.jacobian

    # - Chain rule: Jacobian times input partials (rows confidence, cl, cd, cm) - #
    partials = ntuple(_ -> zero(ForwardDiff.Partials{N,Float64}), 4)
    for row in 1:4
        p = partials[row]
        for i in 1:8
            p += input_partials(upper_weights[i], D) * jacobian[row, i]
            p += input_partials(lower_weights[i], D) * jacobian[row, i + 8]
        end
        p += input_partials(leading_edge_weight[], D) * jacobian[row, 17]
        p += input_partials(TE_thickness[], D) * jacobian[row, 18]
        p += input_partials(alpha, D) * jacobian[row, 19]
        p += input_partials(Re, D) * jacobian[row, 20]
        partials = Base.setindex(partials, p, row)
    end

    return (;
        analysis_confidence=ForwardDiff.Dual{Tg}(
            coefficients.analysis_confidence, partials[1]
        ),
        cl=ForwardDiff.Dual{Tg}(coefficients.cl, partials[2]),
        cd=ForwardDiff.Dual{Tg}(coefficients.cd, partials[3]),
        cm=ForwardDiff.Dual{Tg}(coefficients.cm, partials[4]),
    )
end

end
