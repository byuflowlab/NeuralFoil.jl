using ForwardDiff

# Kulfan parameters of the test airfoils
function test_airfoils()
    coordinates = NeuralFoil.get_coordinates_from_file("data/naca_2412_blunt.dat")
    airfoils = [NeuralFoil.get_kulfan_parameters(coordinates)]
    for (c, p, t) in ((0.0, 0.0, 12.0), (4.0, 4.0, 15.0), (6.0, 4.0, 9.0))
        x, y = NeuralFoil.naca4(c, p, t)
        push!(airfoils, NeuralFoil.get_kulfan_parameters([x y]))
    end
    return airfoils
end

# inputs: 8 upper weights, 8 lower weights, leading edge weight, TE thickness, alpha, Re
function kulfan_vector(kp)
    return [kp.upper_weights; kp.lower_weights; kp.leading_edge_weight; kp.TE_thickness]
end

function kulfan_from_vector(z)
    return KulfanParameters(z[1:8], z[9:16], z[17], z[18])
end

# outputs in the order of the Jacobian rows, at the given index of each
function coefficient_vector(outputs, index...)
    return [
        outputs.analysis_confidence[index...]
        outputs.cl[index...]
        outputs.cd[index...]
        outputs.cm[index...]
    ]
end

# reference: ForwardDiff through get_aero_from_kulfan_parameters
function reference_outputs(z, net_cache)
    outputs = get_aero_from_kulfan_parameters(
        kulfan_from_vector(z), z[19], z[20]; net_cache=net_cache
    )
    return coefficient_vector(outputs, 1)
end

# Largest error of the given columns of the Jacobian, relative to the largest derivative of
# each output, with the derivatives w.r.t. Re multiplied by Re
function relative_error(jacobian, reference, reynolds, columns=1:20)
    column_scale = [ones(19); reynolds]'
    scale = maximum(abs.(reference .* column_scale); dims=2)
    error = (jacobian - reference[:, columns]) .* column_scale[:, columns]
    return maximum(abs.(error) ./ scale)
end

alphas = [-10.0, 0.0, 6.0, 18.0]
reynolds_numbers = [2e5, 3e6]

@testset "Check Analytic Jacobian" begin
    for model_size in ("small", "xlarge")
        net_cache = NetParameters(; model_size=model_size)
        cache = DerivativeCache(; net_cache=net_cache)

        for kp in test_airfoils(), alpha in alphas, reynolds in reynolds_numbers
            z = [kulfan_vector(kp); alpha; reynolds]
            refvalues = reference_outputs(z, net_cache)
            adjac = ForwardDiff.jacobian(zz -> reference_outputs(zz, net_cache), z)

            outputs = get_aero_jacobian_from_kulfan_parameters(
                kp, alpha, reynolds; cache=cache
            )

            @test maximum(abs.(coefficient_vector(outputs) - refvalues)) < 1e-12
            @test relative_error(outputs.jacobian, adjac, reynolds) < 1e-10
        end
    end

    # each call returns its own Jacobian, not the cache's
    cache = DerivativeCache(; model_size="small")
    kp = test_airfoils()[1]
    outputs = get_aero_jacobian_from_kulfan_parameters(kp, 0.0, 1e6; cache=cache)
    jacobian = copy(outputs.jacobian)
    get_aero_jacobian_from_kulfan_parameters(kp, 6.0, 1e6; cache=cache)
    @test outputs.jacobian == jacobian
end

@testset "Check Analytic Alpha and Reynolds Number Derivatives" begin
    for model_size in ("small", "xlarge")
        net_cache = NetParameters(; model_size=model_size)
        cache = DerivativeCache(;
            net_cache=net_cache, n_cases=length(alphas) * length(reynolds_numbers)
        )

        for kp in test_airfoils()
            outputs = get_aero_alpha_re_derivatives_from_kulfan_parameters(
                kp, alphas, reynolds_numbers; cache=cache
            )

            for j in eachindex(reynolds_numbers), i in eachindex(alphas)
                alpha = alphas[i]
                reynolds = reynolds_numbers[j]
                z = [kulfan_vector(kp); alpha; reynolds]
                refvalues = reference_outputs(z, net_cache)
                adjac = ForwardDiff.jacobian(zz -> reference_outputs(zz, net_cache), z)

                values = coefficient_vector(outputs, i, j)
                d_dalpha = coefficient_vector(outputs.d_dalpha, i, j)
                d_dRe = coefficient_vector(outputs.d_dRe, i, j)

                @test maximum(abs.(values - refvalues)) < 1e-12
                @test relative_error([d_dalpha d_dRe], adjac, reynolds, 19:20) < 1e-10
            end
        end
    end

    # a cache too small for the cases requested
    cache = DerivativeCache(; model_size="small", n_cases=1)
    @test_throws ArgumentError get_aero_alpha_re_derivatives_from_kulfan_parameters(
        test_airfoils()[1], alphas, reynolds_numbers; cache=cache
    )
end

@testset "Check Analytic Derivatives Through ForwardDiff" begin
    model_size = "xlarge"
    net_cache = NetParameters(; model_size=model_size)
    cache = DerivativeCache(; net_cache=net_cache)
    kp = test_airfoils()[1]

    # the extension is loaded, and its method takes Float64 and Float32 Duals
    extension = Base.get_extension(NeuralFoil, :NeuralFoilForwardDiffExt)
    @test !isnothing(extension)
    for V in (Float64, Float32)
        D = ForwardDiff.Dual{Nothing,V,1}
        types = Tuple{Type{D},DerivativeCache,typeof(kp),D,D,V,V,V}
        @test parentmodule(which(NeuralFoil.aero_coefficients, types)) === extension
    end

    # all inputs, through the analytic Jacobian
    function coefficients(z)
        outputs = get_aero_coefficients_from_kulfan_parameters(
            kulfan_from_vector(z), z[19], z[20]; cache=cache
        )
        return coefficient_vector(outputs)
    end

    # alpha and Re only, with Float64 Kulfan parameters
    function coefficients_alpha_re(ar)
        outputs = get_aero_coefficients_from_kulfan_parameters(
            kp, ar[1], ar[2]; cache=cache
        )
        return coefficient_vector(outputs)
    end

    # n_crit as a Dual too, through the network
    function coefficients_n_crit(w)
        outputs = get_aero_coefficients_from_kulfan_parameters(
            kulfan_from_vector(w), w[19], w[20]; n_crit=w[21], cache=cache
        )
        return coefficient_vector(outputs)
    end

    for alpha in alphas, reynolds in reynolds_numbers
        z = [kulfan_vector(kp); alpha; reynolds]
        refvalues = reference_outputs(z, net_cache)
        adjac = ForwardDiff.jacobian(zz -> reference_outputs(zz, net_cache), z)

        @test maximum(abs.(coefficients(z) - refvalues)) < 1e-12
        @test relative_error(ForwardDiff.jacobian(coefficients, z), adjac, reynolds) < 1e-10

        arjac = ForwardDiff.jacobian(coefficients_alpha_re, [alpha, reynolds])
        @test relative_error(arjac, adjac, reynolds, 19:20) < 1e-10

        ncjac = ForwardDiff.jacobian(coefficients_n_crit, [z; 9.0])
        @test relative_error(ncjac[:, 1:20], adjac, reynolds) < 1e-10
    end

    # Float32 Duals in the Kulfan parameters, then in alpha
    alpha = 6.0
    reynolds = 1e6
    z32 = Float32.(kulfan_vector(kp))
    z = [z32; alpha; reynolds]
    adjac = ForwardDiff.jacobian(zz -> reference_outputs(zz, net_cache), z)

    function coefficients_kulfan(w)
        outputs = get_aero_coefficients_from_kulfan_parameters(
            kulfan_from_vector(w), alpha, reynolds; cache=cache
        )
        return coefficient_vector(outputs)
    end

    function coefficients_alpha(a)
        outputs = get_aero_coefficients_from_kulfan_parameters(
            kulfan_from_vector(z32), a[1], reynolds; cache=cache
        )
        return coefficient_vector(outputs)
    end

    kjac = ForwardDiff.jacobian(coefficients_kulfan, z32)
    @test relative_error(kjac, adjac, reynolds, 1:18) < 1e-10

    # the cosine of a Float32 alpha is rounded to Float32
    ajac = ForwardDiff.jacobian(coefficients_alpha, Float32[alpha])
    @test relative_error(ajac, adjac, reynolds, 19:19) < 1e-6
end
