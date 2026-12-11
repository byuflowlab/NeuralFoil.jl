"""
    network_inputs!(
        x, kulfan_parameters, alpha, Re, n_crit, xtr_upper, xtr_lower, i, n_cases
    )

Write the neural net inputs for one case into column `i` of `x`, and the inputs for the same case with the airfoil flipped upside down into column `i + n_cases`.

# Arguments
- `x::Matrix` : network inputs, 25 x (2 n_cases)
- `kulfan_parameters::KulfanParameters` : airfoil shape
- `alpha::Float` : angle of attack in degrees
- `Re::Float` : Reynolds number
- `n_crit::Float` : n for e^n model
- `xtr_upper::Float` : upper side laminar to turbulent forced transition location
- `xtr_lower::Float` : lower side laminar to turbulent forced transition location
- `i::Int` : case index
- `n_cases::Int` : number of cases

# Returns
- `x::Matrix` : network inputs
"""
function network_inputs!(
    x, kulfan_parameters, alpha, Re, n_crit, xtr_upper, xtr_lower, i, n_cases
)
    (; upper_weights, lower_weights, leading_edge_weight, TE_thickness) = kulfan_parameters
    j = i + n_cases

    # Flipping the airfoil swaps and negates the upper and lower weights
    for k in 1:8
        x[k, i] = upper_weights[k]
        x[k + 8, i] = lower_weights[k]
        x[k, j] = -lower_weights[k]
        x[k + 8, j] = -upper_weights[k]
    end
    x[17, i] = leading_edge_weight[]
    x[17, j] = -leading_edge_weight[]
    x[18, i] = TE_thickness[] * 50.0
    x[18, j] = TE_thickness[] * 50.0

    # and negates the angle of attack term and swaps the transition locations
    x[19, i] = sind(2.0 * alpha)
    x[19, j] = -sind(2.0 * alpha)
    for c in (i, j)
        x[20, c] = cosd(alpha)
        x[21, c] = 1.0 - cosd(alpha)^2
        x[22, c] = (log(Re) - 12.5) / 3.5
        x[23, c] = (n_crit - 9.0) / 4.5
    end
    x[24, i] = xtr_upper
    x[25, i] = xtr_lower
    x[24, j] = xtr_lower
    x[25, j] = xtr_upper

    return x
end

"""
    get_aero_from_coordinates(
        kulfan_parameters,
        alpha,
        Re;
        n_crit=9.0,
        xtr_upper=1.0,
        xtr_lower=1.0,
        model_size="xlarge",
        net_cache=nothing,
    )

Determine aerodynamic properties of an airfoil given Kulfan parameters.

# Arguments
- `kulfan_parameters::KulfanParameters` : KulfanParameters object containig upper and lower weights, leading edge weight, and trailing edge thickness inputs to the neural net.
- `alpha::Vector` : angles of attack in degrees
- `Re::Vector` : Reynolds numbers

# Keyword Arguments
- `n_crit::Float=9.0` : n for e^n model
- `xtr_upper::Float=1.0` : upper side laminar to turbulent forced transition location
- `xtr_lower::Float=1.0` : lower side laminar to turbulent forced transition location
- `model_size::String="xlarge"` : NeuralFoil model size. Choose from
  - "xxsmall"
  - "xsmall"
  - "small"
  - "medium"
  - "large"
  - "xlarge"
  - "xxlarge"
  - "xxxlarge"
- `net_cache::NetParameters=nothing` : Neural net parameters, if not provided, is generated based on the `model_size`.

# Returns
- `outputs::NeuralOutputs` : NeuralOutputs object containing the outputs of the neural net.
"""
function get_aero_from_kulfan_parameters(
    kulfan_parameters,
    alpha,
    Re;
    n_crit=9.0,
    xtr_upper=1.0,
    xtr_lower=1.0,
    model_size="xlarge",
    net_cache=nothing,
)
    if isnothing(net_cache)
        net_cache = NetParameters(; model_size=model_size)
    end

    # Assemble inputs to run everything all at once: each case, then each flipped case
    n_alpha = length(alpha)
    n_cases = n_alpha * length(Re)
    T = promote_type(
        eltype(kulfan_parameters.upper_weights),
        eltype(kulfan_parameters.lower_weights),
        eltype(kulfan_parameters.leading_edge_weight),
        eltype(kulfan_parameters.TE_thickness),
        eltype(alpha),
        eltype(Re),
        typeof(n_crit),
        typeof(xtr_upper),
        typeof(xtr_lower),
    )
    if isconcretetype(T)
        x = Matrix{float(T)}(undef, 25, 2 * n_cases)
    else
        # an abstract element type, such as Any, has no float type: store the values as given
        x = Matrix{Any}(undef, 25, 2 * n_cases)
    end
    for (j, reynolds) in enumerate(Re), (i, aoa) in enumerate(alpha)
        network_inputs!(
            x,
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
    re_vec = reshape([reynolds for _ in alpha, reynolds in Re], 1, :)

    # rename for convenience
    Wb = (; weights=net_cache.weights, biases=net_cache.biases)

    # - Call network on both sets of inputs at once (outputs num outputs x 2 num cases) - #
    y_all = net(x, Wb)

    # - Compute confidence values - #
    y_all[1, :] .-=
        vec(
            squared_mahalanobis_distance(
                x, net_cache.mean_inputs_scaled, net_cache.inv_cov_inputs_scaled
            ),
        ) ./ (2.0 * size(x, 1))

    y = y_all[:, 1:n_cases]
    y_flipped = y_all[:, (n_cases + 1):(2 * n_cases)]

    # - Unflip flipped output - #
    y_unflipped = copy(y_flipped)
    y_unflipped[2, :] .*= -1.0  # CL
    y_unflipped[4, :] .*= -1.0  # CM
    y_unflipped[5, :] .= y_flipped[6, :]   # Top_Xtr
    y_unflipped[6, :] .= y_flipped[5, :]   # Bot_Xtr

    # Switch upper and lower Ret, H
    y_unflipped[7:(7 + 32 * 2 - 1), :] .= y_flipped[(7 + 32 * 3):(7 + 32 * 5 - 1), :]
    y_unflipped[(7 + 32 * 3):(7 + 32 * 5 - 1), :] .= y_flipped[7:(7 + 32 * 2 - 1), :]

    # Switch upper_bl_ue/vinf with lower_bl_ue/vinf
    y_unflipped[(7 + 32 * 2):(7 + 32 * 3 - 1), :] .=
        -y_flipped[(7 + 32 * 5):(7 + 32 * 6 - 1), :]
    y_unflipped[(7 + 32 * 5):(7 + 32 * 6 - 1), :] .=
        -y_flipped[(7 + 32 * 2):(7 + 32 * 3 - 1), :]

    # - Average outputs - #
    y_fused = (y .+ y_unflipped) ./ 2.0
    y_fused[1, :] .= sigmoid.(y_fused[1, :])
    y_fused[5, :] .= clamp.(y_fused[5, :], 0, 1)
    y_fused[6, :] .= clamp.(y_fused[6, :], 0, 1)

    # Set up outputs for return
    N = 32 #hard coded in neuralfoil
    confidence = y_fused[1, :]
    cl = y_fused[2, :] ./ 2.0
    cd = exp.((y_fused[3, :] .- 2.0) .* 2)
    cm = y_fused[4, :] ./ 20.0
    top_xtr = y_fused[5, :]
    bot_xtr = y_fused[6, :]
    upper_bl_ue_over_vinf = y_fused[(7 + N * 2):(7 + N * 3 - 1), :]
    lower_bl_ue_over_vinf = y_fused[(7 + N * 5):(7 + N * 6 - 1), :]
    upper_theta =
        ((10.0 .^ y_fused[7:(7 + N - 1), :]) .- 0.1) ./
        (abs.(upper_bl_ue_over_vinf) .* re_vec)
    upper_H = 2.6 .* exp.(y_fused[(7 + N):(7 + N * 2 - 1), :])
    lower_theta =
        ((10.0 .^ y_fused[(7 + N * 3):(7 + N * 4 - 1), :]) .- 0.1) ./
        (abs.(lower_bl_ue_over_vinf) .* re_vec)
    lower_H = 2.6 .* exp.(y_fused[(7 + N * 4):(7 + N * 5 - 1), :])

    # - Return Outputs - #
    vec_out_size = (length(alpha), length(Re))
    matu_out_size = (length(alpha), size(upper_H, 1), length(Re))
    matl_out_size = (length(alpha), size(lower_H, 1), length(Re))
    return NeuralOutputs(
        reshape(confidence, vec_out_size),
        reshape(cl, vec_out_size),
        reshape(cd, vec_out_size),
        reshape(cm, vec_out_size),
        reshape(top_xtr, vec_out_size),
        reshape(bot_xtr, vec_out_size),
        reshape(upper_bl_ue_over_vinf, matu_out_size),
        reshape(upper_theta, matu_out_size),
        reshape(upper_H, matu_out_size),
        reshape(lower_bl_ue_over_vinf, matl_out_size),
        reshape(lower_theta, matl_out_size),
        reshape(lower_H, matl_out_size),
    )
end

"""
    get_aero_from_coordinates(
        coordinates,
        alpha,
        Re;
        n_crit=9.0,
        xtr_upper=1.0,
        xtr_lower=1.0,
        model_size="xlarge",
        net_cache=nothing,
    )

Determine aerodynamic properties of an airfoil given airfoil coordinates.

Determines Kulfan parameters from coordinates and calls `get_aero_from_kulfan_parameters`.

# Arguments
- `coordinates::Matrix{Float}` : [x y] coordintes (counter-clockwise starting at upper side trailing edge)
- `alpha::Vector` : angles of attack in degrees
- `Re::Vector` : Reynolds numbers

# Keyword Arguments
- `n_crit::Float=9.0` : n for e^n model
- `xtr_upper::Float=1.0` : upper side laminar to turbulent forced transition location
- `xtr_lower::Float=1.0` : lower side laminar to turbulent forced transition location
- `model_size::String="xlarge"` : NeuralFoil model size. Choose from
  - "xxsmall"
  - "xsmall"
  - "small"
  - "medium"
  - "large"
  - "xlarge"
  - "xxlarge"
  - "xxxlarge"
- `net_cache::NetParameters=nothing` : Neural net parameters, if not provided, is generated based on the `model_size`.

# Returns
- `outputs::NeuralOutputs` : NeuralOutputs object containing the outputs of the neural net.
"""
function get_aero_from_coordinates(
    coordinates,
    alpha,
    Re;
    n_crit=9.0,
    xtr_upper=1.0,
    xtr_lower=1.0,
    model_size="xlarge",
    net_cache=nothing,
)
    return get_aero_from_kulfan_parameters(
        get_kulfan_parameters(coordinates),
        alpha,
        Re;
        n_crit=n_crit,
        xtr_upper=xtr_upper,
        xtr_lower=xtr_lower,
        model_size=model_size,
        net_cache=net_cache,
    )
end

"""
    get_aero_from_dat_file(
        filename,
        alpha,
        Re;
        n_crit=9.0,
        xtr_upper=1.0,
        xtr_lower=1.0,
        model_size="xlarge",
        net_cache=nothing,
    )

Determine aerodynamic properties of an airfoil given in a .dat file.

Reads in coordinates and calls `get_aero_from_coordinates`.

# Arguments
- `filename::String` : name (including path) of Selig style coordinate file
- `alpha::Vector` : angles of attack in degrees
- `Re::Vector` : Reynolds numbers

# Keyword Arguments
- `n_crit::Float=9.0` : n for e^n model
- `xtr_upper::Float=1.0` : upper side laminar to turbulent forced transition location
- `xtr_lower::Float=1.0` : lower side laminar to turbulent forced transition location
- `model_size::String="xlarge"` : NeuralFoil model size. Choose from
  - "xxsmall"
  - "xsmall"
  - "small"
  - "medium"
  - "large"
  - "xlarge"
  - "xxlarge"
  - "xxxlarge"
- `net_cache::NetParameters=nothing` : Neural net parameters, if not provided, is generated based on the `model_size`.

# Returns
- `outputs::NeuralOutputs` : NeuralOutputs object containing the outputs of the neural net.
"""
function get_aero_from_dat_file(
    filename,
    alpha,
    Re;
    n_crit=9.0,
    xtr_upper=1.0,
    xtr_lower=1.0,
    model_size="xlarge",
    net_cache=nothing,
)
    return get_aero_from_coordinates(
        get_coordinates_from_file(filename),
        alpha,
        Re;
        n_crit=n_crit,
        xtr_upper=xtr_upper,
        xtr_lower=xtr_lower,
        model_size=model_size,
        net_cache=net_cache,
    )
end
