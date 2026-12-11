#---------------------------------#
#       Derivative Workspace      #
#---------------------------------#

"""
    DerivativeCache

Network parameters and preallocated work arrays for the analytic derivatives of the confidence, lift, drag, and moment coefficients.

The work arrays are overwritten by every call, so one cache must not be used by two tasks or threads at once; calls without a `cache` allocate their own.

# Fields
- `weights::Vector{Matrix{Float64}}` : hidden layer weights
- `biases::Vector{Vector{Float64}}` : hidden layer biases
- `output_weights::Matrix{Float64}` : output layer weights for the confidence, cl, cd, and cm rows
- `output_biases::Vector{Float64}` : output layer biases for the confidence, cl, cd, and cm rows
- `mean_inputs_scaled::Vector{Float64}` : from saved model values
- `inv_cov_inputs_scaled::Matrix{Float64}` : from saved model values
- `inv_cov_sum::Matrix{Float64}` : `inv_cov_inputs_scaled` plus its transpose
- `n_cases::Int` : number of cases the work arrays hold
- `x::Matrix{Float64}` : network inputs and their tangents, 25 x (6 n_cases)
- `z::Vector{Matrix{Float64}}` : hidden layer values before the activation function
- `a::Vector{Matrix{Float64}}` : hidden layer values after the activation function
- `y::Matrix{Float64}` : network outputs and their tangents, 4 x (6 n_cases)
- `g::Vector{Matrix{Float64}}` : output derivatives w.r.t. the hidden layer values `z`, 8 x layer size
- `gx::Matrix{Float64}` : output derivatives w.r.t. the network inputs, 8 x 25
- `r::Vector{Float64}` : `inv_cov_sum` times the inputs minus their mean
- `x_minus_mean::Vector{Float64}` : the inputs minus their mean
- `jacobian::Matrix{Float64}` : derivatives of the confidence, cl, cd, and cm w.r.t. the Kulfan parameters, alpha, and Re
"""
struct DerivativeCache
    weights::Vector{Matrix{Float64}}
    biases::Vector{Vector{Float64}}
    output_weights::Matrix{Float64}
    output_biases::Vector{Float64}
    mean_inputs_scaled::Vector{Float64}
    inv_cov_inputs_scaled::Matrix{Float64}
    inv_cov_sum::Matrix{Float64}
    n_cases::Int
    x::Matrix{Float64}
    z::Vector{Matrix{Float64}}
    a::Vector{Matrix{Float64}}
    y::Matrix{Float64}
    g::Vector{Matrix{Float64}}
    gx::Matrix{Float64}
    r::Vector{Float64}
    x_minus_mean::Vector{Float64}
    jacobian::Matrix{Float64}
end

"""
    DerivativeCache(; model_size="xlarge", net_cache=nothing, n_cases=1)

Constructor for DerivativeCache type.

# Keyword Arguments
- `model_size::String="xlarge"` : NeuralFoil model size, see `NetParameters`
- `net_cache::NetParameters=nothing` : Neural net parameters, if not provided, is generated based on the `model_size`.
- `n_cases::Int=1` : largest number of angle of attack and Reynolds number pairs to be analyzed at once by `get_aero_alpha_re_derivatives_from_kulfan_parameters`

# Returns
- `cache::DerivativeCache` : DerivativeCache object
"""
function DerivativeCache(; model_size="xlarge", net_cache=nothing, n_cases=1)
    if isnothing(net_cache)
        net_cache = NetParameters(; model_size=model_size)
    end

    (; weights, biases, mean_inputs_scaled, inv_cov_inputs_scaled) = net_cache
    n_layers = length(weights)
    n_columns = 6 * n_cases
    hidden_sizes = [size(weights[i], 1) for i in 1:(n_layers - 1)]

    # Only the first four outputs: confidence, cl, cd, and cm
    return DerivativeCache(
        [Matrix{Float64}(weights[i]) for i in 1:(n_layers - 1)],
        [Vector{Float64}(biases[i]) for i in 1:(n_layers - 1)],
        Matrix{Float64}(weights[n_layers][1:4, :]),
        Vector{Float64}(biases[n_layers][1:4]),
        Vector{Float64}(mean_inputs_scaled),
        Matrix{Float64}(inv_cov_inputs_scaled),
        inv_cov_inputs_scaled + inv_cov_inputs_scaled',
        n_cases,
        zeros(25, n_columns),
        [zeros(n, n_columns) for n in hidden_sizes],
        [zeros(n, n_columns) for n in hidden_sizes],
        zeros(4, n_columns),
        [zeros(8, n) for n in hidden_sizes],
        zeros(8, 25),
        zeros(25),
        zeros(25),
        zeros(4, 20),
    )
end

#---------------------------------#
#        Scalar Activations       #
#---------------------------------#

"""
    swish_derivative(x)

Derivative of the swish activation function: s * (1 + x * (1 - s)), where s = 1 / (1 + exp(-x))
"""
function swish_derivative(x)
    s = 1.0 / (1.0 + exp(-x))
    return s * (1.0 + x * (1.0 - s))
end

"""
    sigmoid_derivative(x; ln_eps=log(10.0 / floatmax(Float64)))

Derivative of `sigmoid`, zero where `sigmoid` clips its input.
"""
function sigmoid_derivative(x; ln_eps=log(10.0 / floatmax(Float64)))
    if x < ln_eps || x > -ln_eps
        return 0.0
    end
    s = sigmoid(x; ln_eps=ln_eps)
    return s * (1.0 - s)
end

#---------------------------------#
#          Network Passes         #
#---------------------------------#

"""
    forward!(cache, n_columns, n_values)

Run the first `n_columns` columns of `cache.x` through the network. The first `n_values` columns are input values, which get the biases and the activation function. The rest are tangents, which get the activation function's derivative at the value they follow, given by `tangent_columns`.

# Returns
- `y::SubArray` : the confidence, cl, cd, and cm network outputs (and tangents), 4 x n_columns
"""
function forward!(cache, n_columns, n_values)
    (; weights, biases, output_weights, output_biases, x, z, a) = cache
    has_tangents = n_columns > n_values

    previous = view(x, :, 1:n_columns)
    for l in eachindex(weights)
        zl = view(z[l], :, 1:n_columns)
        al = view(a[l], :, 1:n_columns)
        mul!(zl, weights[l], previous)
        for j in 1:n_values
            if has_tangents
                (ja, jr) = tangent_columns(j, n_values)
            end
            for i in axes(zl, 1)
                zl[i, j] += biases[l][i]
                al[i, j] = zl[i, j] / (1.0 + exp(-zl[i, j]))
                if has_tangents
                    s = swish_derivative(zl[i, j])
                    al[i, ja] = s * zl[i, ja]
                    al[i, jr] = s * zl[i, jr]
                end
            end
        end
        previous = al
    end

    y = view(cache.y, :, 1:n_columns)
    mul!(y, output_weights, previous)
    for j in 1:n_values, i in 1:4
        y[i, j] += output_biases[i]
    end

    return y
end

"""
    tangent_columns(j, n_values)

Columns of the alpha and Re tangents of value column `j`. Tangent columns come in four blocks after the `n_values` value columns: the alpha tangents of each case, the Re tangents of each case, then the same for each flipped case.
"""
function tangent_columns(j, n_values)
    n_cases = div(n_values, 2)
    if j <= n_cases
        ja = n_values + j
    else
        ja = n_values + n_cases + j
    end
    return (ja, ja + n_cases)
end

"""
    mahalanobis_gradient!(cache, x)

Gradient of `squared_mahalanobis_distance` w.r.t. one network input vector `x`, stored in `cache.r`.
"""
function mahalanobis_gradient!(cache, x)
    cache.x_minus_mean .= x .- cache.mean_inputs_scaled
    mul!(cache.r, cache.inv_cov_sum, cache.x_minus_mean)
    return cache.r
end

"""
    mahalanobis(cache, x)

`squared_mahalanobis_distance` of one network input vector `x`.
"""
function mahalanobis(cache, x)
    cache.x_minus_mean .= x .- cache.mean_inputs_scaled
    return dot(cache.x_minus_mean, cache.inv_cov_inputs_scaled, cache.x_minus_mean)
end

"""
    fuse_coefficients(y, i, n_cases, distance, distance_flipped)

Blend the network outputs of case `i` and its flipped case `i + n_cases` into the confidence, cl, cd, and cm, as `get_aero_from_kulfan_parameters` does. `distance` and `distance_flipped` are the `squared_mahalanobis_distance` of their inputs.

# Returns
- `coefficients::NamedTuple` : analysis_confidence, cl, cd, cm, and the blended confidence before the sigmoid, `confidence_raw`
"""
function fuse_coefficients(y, i, n_cases, distance, distance_flipped)
    j = i + n_cases
    confidence_raw = (y[1, i] - distance / 50.0 + y[1, j] - distance_flipped / 50.0) / 2.0

    return (;
        analysis_confidence=sigmoid(confidence_raw),
        cl=(y[2, i] - y[2, j]) / 4.0,
        cd=exp(((y[3, i] + y[3, j]) / 2.0 - 2.0) * 2.0),
        cm=(y[4, i] - y[4, j]) / 40.0,
        confidence_raw=confidence_raw,
    )
end

"""
    coefficient_scales(coefficients)

Derivatives of the confidence, cl, cd, and cm w.r.t. the network outputs of the unflipped case. The flipped case's are the same times `FLIPPED_SIGNS`.
"""
function coefficient_scales(coefficients)
    return (
        sigmoid_derivative(coefficients.confidence_raw) / 2.0,
        1.0 / 4.0,
        coefficients.cd,
        1.0 / 40.0,
    )
end

"""
Sign of each of the confidence, cl, cd, and cm network outputs of the flipped case in the blended coefficients.
"""
const FLIPPED_SIGNS = (1.0, -1.0, 1.0, -1.0)

#---------------------------------#
#        Analytic Jacobian        #
#---------------------------------#

"""
    aero_jacobian!(cache, kulfan_parameters, alpha, Re, n_crit, xtr_upper, xtr_lower)

Confidence, cl, cd, and cm of one case, and their derivatives w.r.t. the Kulfan parameters, alpha, and Re in `cache.jacobian`.

The derivatives of the four outputs are carried backward through the network for the case and its flipped case together, eight rows, one product per layer.

# Returns
- `coefficients::NamedTuple` : analysis_confidence, cl, cd, cm, and confidence_raw
"""
function aero_jacobian!(cache, kulfan_parameters, alpha, Re, n_crit, xtr_upper, xtr_lower)
    (; weights, output_weights, z, g, gx, jacobian) = cache

    x = view(cache.x, :, 1:2)
    network_inputs!(x, kulfan_parameters, alpha, Re, n_crit, xtr_upper, xtr_lower, 1, 1)
    y = forward!(cache, 2, 2)
    coefficients = fuse_coefficients(
        y, 1, 1, mahalanobis(cache, view(x, :, 1)), mahalanobis(cache, view(x, :, 2))
    )

    # - Backward through the layers: rows 1:4 for the case, 5:8 for the flipped case - #
    n_layers = length(weights)
    gl = g[n_layers]
    for j in axes(output_weights, 2)
        s = swish_derivative(z[n_layers][j, 1])
        s_flipped = swish_derivative(z[n_layers][j, 2])
        for k in 1:4
            gl[k, j] = output_weights[k, j] * s
            gl[k + 4, j] = output_weights[k, j] * s_flipped
        end
    end
    for l in n_layers:-1:2
        gp = g[l - 1]
        mul!(gp, g[l], weights[l])
        for j in axes(gp, 2)
            s = swish_derivative(z[l - 1][j, 1])
            s_flipped = swish_derivative(z[l - 1][j, 2])
            for k in 1:4
                gp[k, j] *= s
                gp[k + 4, j] *= s_flipped
            end
        end
    end
    mul!(gx, g[1], weights[1])

    # - Confidence includes the squared Mahalanobis distance - #
    r = mahalanobis_gradient!(cache, view(x, :, 1))
    for i in 1:25
        gx[1, i] -= r[i] / 50.0
    end
    r = mahalanobis_gradient!(cache, view(x, :, 2))
    for i in 1:25
        gx[5, i] -= r[i] / 50.0
    end

    # - Chain through the flip and the input definitions to the Kulfan parameters, alpha, and Re - #
    scales = coefficient_scales(coefficients)
    dx19 = 2.0 * deg2rad(1.0) * cosd(2.0 * alpha)
    dx20 = -deg2rad(1.0) * sind(alpha)
    dx21 = 2.0 * deg2rad(1.0) * cosd(alpha) * sind(alpha)
    dx22 = 1.0 / (3.5 * Re)
    for k in 1:4
        flip_sign = FLIPPED_SIGNS[k]
        scale = scales[k]
        kf = k + 4
        for i in 1:8
            jacobian[k, i] = scale * (gx[k, i] - flip_sign * gx[kf, i + 8])
            jacobian[k, i + 8] = scale * (gx[k, i + 8] - flip_sign * gx[kf, i])
        end
        jacobian[k, 17] = scale * (gx[k, 17] - flip_sign * gx[kf, 17])
        jacobian[k, 18] = scale * 50.0 * (gx[k, 18] + flip_sign * gx[kf, 18])
        jacobian[k, 19] =
            scale * (
                (gx[k, 19] - flip_sign * gx[kf, 19]) * dx19 +
                (gx[k, 20] + flip_sign * gx[kf, 20]) * dx20 +
                (gx[k, 21] + flip_sign * gx[kf, 21]) * dx21
            )
        jacobian[k, 20] = scale * (gx[k, 22] + flip_sign * gx[kf, 22]) * dx22
    end

    return coefficients
end

"""
    get_aero_jacobian_from_kulfan_parameters(
        kulfan_parameters,
        alpha,
        Re;
        n_crit=9.0,
        xtr_upper=1.0,
        xtr_lower=1.0,
        model_size="xlarge",
        cache=nothing,
    )

Determine the confidence, lift, drag, and moment coefficients of an airfoil given Kulfan parameters, and their derivatives with respect to the Kulfan parameters, the angle of attack, and the Reynolds number, computed analytically.

# Arguments
- `kulfan_parameters::KulfanParameters` : KulfanParameters object containing upper and lower weights, leading edge weight, and trailing edge thickness inputs to the neural net.
- `alpha::Float` : angle of attack in degrees
- `Re::Float` : Reynolds number

# Keyword Arguments
- `n_crit::Float=9.0` : n for e^n model
- `xtr_upper::Float=1.0` : upper side laminar to turbulent forced transition location
- `xtr_lower::Float=1.0` : lower side laminar to turbulent forced transition location
- `model_size::String="xlarge"` : NeuralFoil model size, see `NetParameters`
- `cache::DerivativeCache=nothing` : network parameters and work arrays, if not provided, is generated based on the `model_size`.

# Returns
- `outputs::NamedTuple` : with fields
  - `analysis_confidence::Float` : confidence factor reported by NeuralFoil
  - `cl::Float` : lift coefficient
  - `cd::Float` : drag coefficient
  - `cm::Float` : moment coefficient
  - `jacobian::Matrix{Float}` : 4 x 20 derivatives of analysis_confidence, cl, cd, and cm (rows) w.r.t. the 8 upper weights, 8 lower weights, leading edge weight, trailing edge thickness, alpha (per degree), and Re (columns)
"""
function get_aero_jacobian_from_kulfan_parameters(
    kulfan_parameters,
    alpha,
    Re;
    n_crit=9.0,
    xtr_upper=1.0,
    xtr_lower=1.0,
    model_size="xlarge",
    cache=nothing,
)
    if isnothing(cache)
        cache = DerivativeCache(; model_size=model_size)
    end

    (; analysis_confidence, cl, cd, cm) = aero_jacobian!(
        cache, kulfan_parameters, alpha, Re, n_crit, xtr_upper, xtr_lower
    )

    return (;
        analysis_confidence=analysis_confidence,
        cl=cl,
        cd=cd,
        cm=cm,
        jacobian=copy(cache.jacobian),
    )
end

#---------------------------------#
#   Angle of Attack and Reynolds  #
#---------------------------------#

"""
    get_aero_alpha_re_derivatives_from_kulfan_parameters(
        kulfan_parameters,
        alpha,
        Re;
        n_crit=9.0,
        xtr_upper=1.0,
        xtr_lower=1.0,
        model_size="xlarge",
        cache=nothing,
    )

Determine the confidence, lift, drag, and moment coefficients of an airfoil given Kulfan parameters, and their derivatives with respect to the angle of attack and the Reynolds number only, computed analytically. This is cheaper than the full Jacobian, and analyzes many cases at once.

The derivatives are carried forward through the network as extra input columns, next to the values of every case and its flipped case, one product per layer.

# Arguments
- `kulfan_parameters::KulfanParameters` : KulfanParameters object containing upper and lower weights, leading edge weight, and trailing edge thickness inputs to the neural net.
- `alpha::Vector` : angles of attack in degrees
- `Re::Vector` : Reynolds numbers

# Keyword Arguments
- `n_crit::Float=9.0` : n for e^n model
- `xtr_upper::Float=1.0` : upper side laminar to turbulent forced transition location
- `xtr_lower::Float=1.0` : lower side laminar to turbulent forced transition location
- `model_size::String="xlarge"` : NeuralFoil model size, see `NetParameters`
- `cache::DerivativeCache=nothing` : network parameters and work arrays for at least `length(alpha) * length(Re)` cases, if not provided, is generated based on the `model_size`.

# Returns
- `outputs::NamedTuple` : with fields `analysis_confidence`, `cl`, `cd`, and `cm`, and `d_dalpha` and `d_dRe`, each a NamedTuple of the derivatives of those four (per degree and per unit Reynolds number). Every field is a length(alpha) x length(Re) matrix.
"""
function get_aero_alpha_re_derivatives_from_kulfan_parameters(
    kulfan_parameters,
    alpha,
    Re;
    n_crit=9.0,
    xtr_upper=1.0,
    xtr_lower=1.0,
    model_size="xlarge",
    cache=nothing,
)
    n_alpha = length(alpha)
    n_cases = n_alpha * length(Re)
    if isnothing(cache)
        cache = DerivativeCache(; model_size=model_size, n_cases=n_cases)
    end
    if n_cases > cache.n_cases
        throw(
            ArgumentError(
                "cache holds $(cache.n_cases) cases, but $(n_cases) were requested; " *
                "build it with DerivativeCache(; n_cases=$(n_cases))",
            ),
        )
    end

    # - Values: each case, then each flipped case - #
    n_values = 2 * n_cases
    x = cache.x
    x_values = view(x, :, 1:n_values)
    for (j, reynolds) in enumerate(Re), (i, aoa) in enumerate(alpha)
        network_inputs!(
            x_values,
            kulfan_parameters,
            aoa,
            reynolds,
            n_crit,
            xtr_upper,
            xtr_lower,
            i + (j - 1) * n_alpha,
            n_cases,
        )
    end

    # - Tangents: alpha and Re of each case, then of each flipped case - #
    # Flipping negates the sin(2 alpha) input, so its tangent too
    n_columns = 6 * n_cases
    x[:, (n_values + 1):n_columns] .= 0.0
    for (j, reynolds) in enumerate(Re), (i, aoa) in enumerate(alpha)
        c = i + (j - 1) * n_alpha
        ca = n_values + c
        cr = n_values + n_cases + c
        for (flip_sign, offset) in ((1.0, 0), (-1.0, 2 * n_cases))
            x[19, ca + offset] = flip_sign * 2.0 * deg2rad(1.0) * cosd(2.0 * aoa)
            x[20, ca + offset] = -deg2rad(1.0) * sind(aoa)
            x[21, ca + offset] = 2.0 * deg2rad(1.0) * cosd(aoa) * sind(aoa)
            x[22, cr + offset] = 1.0 / (3.5 * reynolds)
        end
    end

    y = forward!(cache, n_columns, n_values)

    # - Blend each case with its flipped case - #
    out_size = (n_alpha, length(Re))
    outputs = [zeros(out_size) for _ in 1:12]
    for c in 1:n_cases
        coefficients = fuse_coefficients(
            y,
            c,
            n_cases,
            mahalanobis(cache, view(x, :, c)),
            mahalanobis(cache, view(x, :, c + n_cases)),
        )
        outputs[1][c] = coefficients.analysis_confidence
        outputs[2][c] = coefficients.cl
        outputs[3][c] = coefficients.cd
        outputs[4][c] = coefficients.cm

        # tangents of the squared Mahalanobis distance; only inputs 19:22 vary
        ca = n_values + c
        cr = n_values + n_cases + c
        r = mahalanobis_gradient!(cache, view(x, :, c))
        m_alpha = r[19] * x[19, ca] + r[20] * x[20, ca] + r[21] * x[21, ca]
        m_re = r[22] * x[22, cr]
        r = mahalanobis_gradient!(cache, view(x, :, c + n_cases))
        cf = ca + 2 * n_cases
        m_alpha += r[19] * x[19, cf] + r[20] * x[20, cf] + r[21] * x[21, cf]
        m_re += r[22] * x[22, cr + 2 * n_cases]

        scales = coefficient_scales(coefficients)
        for k in 1:4
            flip_sign = FLIPPED_SIGNS[k]
            d_alpha = y[k, ca] + flip_sign * y[k, ca + 2 * n_cases]
            d_re = y[k, cr] + flip_sign * y[k, cr + 2 * n_cases]
            if k == 1
                d_alpha -= m_alpha / 50.0
                d_re -= m_re / 50.0
            end
            outputs[4 + k][c] = scales[k] * d_alpha
            outputs[8 + k][c] = scales[k] * d_re
        end
    end

    return (;
        analysis_confidence=outputs[1],
        cl=outputs[2],
        cd=outputs[3],
        cm=outputs[4],
        d_dalpha=(;
            analysis_confidence=outputs[5], cl=outputs[6], cd=outputs[7], cm=outputs[8]
        ),
        d_dRe=(;
            analysis_confidence=outputs[9], cl=outputs[10], cd=outputs[11], cm=outputs[12]
        ),
    )
end

#---------------------------------#
#   Coefficients for ForwardDiff  #
#---------------------------------#

"""
    get_aero_coefficients_from_kulfan_parameters(
        kulfan_parameters,
        alpha,
        Re;
        n_crit=9.0,
        xtr_upper=1.0,
        xtr_lower=1.0,
        model_size="xlarge",
        cache=nothing,
    )

Determine the confidence, lift, drag, and moment coefficients of an airfoil given Kulfan parameters, for one angle of attack and Reynolds number.

The inputs may be of any number type. When they are ForwardDiff Duals, the derivatives of the outputs come from the analytic Jacobian (`get_aero_jacobian_from_kulfan_parameters`) instead of from differentiating through the network. `get_aero_from_kulfan_parameters` is always differentiated through the network.

# Arguments
- `kulfan_parameters::KulfanParameters` : KulfanParameters object containing upper and lower weights, leading edge weight, and trailing edge thickness inputs to the neural net.
- `alpha::Float` : angle of attack in degrees
- `Re::Float` : Reynolds number

# Keyword Arguments
- `n_crit::Float=9.0` : n for e^n model
- `xtr_upper::Float=1.0` : upper side laminar to turbulent forced transition location
- `xtr_lower::Float=1.0` : lower side laminar to turbulent forced transition location
- `model_size::String="xlarge"` : NeuralFoil model size, see `NetParameters`
- `cache::DerivativeCache=nothing` : network parameters and work arrays, if not provided, is generated based on the `model_size`.

# Returns
- `outputs::NamedTuple` : with fields `analysis_confidence`, `cl`, `cd`, and `cm`
"""
function get_aero_coefficients_from_kulfan_parameters(
    kulfan_parameters,
    alpha,
    Re;
    n_crit=9.0,
    xtr_upper=1.0,
    xtr_lower=1.0,
    model_size="xlarge",
    cache=nothing,
)
    if isnothing(cache)
        cache = DerivativeCache(; model_size=model_size)
    end

    T = promote_type(
        eltype(kulfan_parameters.upper_weights),
        eltype(kulfan_parameters.lower_weights),
        eltype(kulfan_parameters.leading_edge_weight),
        eltype(kulfan_parameters.TE_thickness),
        typeof(alpha),
        typeof(Re),
        typeof(n_crit),
        typeof(xtr_upper),
        typeof(xtr_lower),
    )

    return aero_coefficients(
        float(T),
        cache,
        kulfan_parameters,
        alpha,
        Re,
        float(n_crit),
        float(xtr_upper),
        float(xtr_lower),
    )
end

"""
    aero_coefficients(T, cache, kulfan_parameters, alpha, Re, n_crit, xtr_upper, xtr_lower)

Confidence, cl, cd, and cm of one case, computed in number type `T`. The ForwardDiff extension adds a method for Duals that uses the analytic Jacobian.

# Returns
- `outputs::NamedTuple` : with fields `analysis_confidence`, `cl`, `cd`, and `cm`
"""
function aero_coefficients(
    ::Type{T}, cache, kulfan_parameters, alpha, Re, n_crit, xtr_upper, xtr_lower
) where {T}
    x = Matrix{T}(undef, 25, 2)
    network_inputs!(x, kulfan_parameters, alpha, Re, n_crit, xtr_upper, xtr_lower, 1, 1)

    a = x
    for (W, b) in zip(cache.weights, cache.biases)
        a = swish(W * a .+ b)
    end
    y = cache.output_weights * a .+ cache.output_biases

    distance = squared_mahalanobis_distance(
        x, cache.mean_inputs_scaled, cache.inv_cov_inputs_scaled
    )
    (; analysis_confidence, cl, cd, cm) = fuse_coefficients(
        y, 1, 1, distance[1], distance[2]
    )

    return (; analysis_confidence=analysis_confidence, cl=cl, cd=cd, cm=cm)
end
