using ForwardDiff
using FiniteDiff
using PythonCall

@testset "Check NeuralFoil Derivatives" begin
    function wrapfun(var)
        x, y = NeuralFoil.naca4(var[1], var[2], var[3])
        coordinates = [x y]

        outputs = get_aero_from_coordinates(
            coordinates, range(-5, 5, 3), 1e6; model_size="xlarge"
        )

        return [outputs.cl; outputs.cd; outputs.cm; outputs.analysis_confidence]
    end

    nacaparam = [2.0, 4.0, 12.0]
    adjac = ForwardDiff.jacobian(wrapfun, nacaparam)
    fdjac = FiniteDiff.finite_difference_jacobian(wrapfun, nacaparam)

    @test isapprox(adjac, fdjac, atol=1e-7)
end

@testset "Check Derivatives w.r.t. Kulfan Parameters, Alpha, and Reynolds Number" begin
    cas = pyimport("casadi")
    nf = pyimport("neuralfoil")

    # keep CasADi's handling of numpy functions on its symbols, without its warning about it
    try
        cas.GlobalOptions.setNumpyMode(-1)
    catch
    end

    coordinates = NeuralFoil.get_coordinates_from_file("data/naca_2412_blunt.dat")
    kp = NeuralFoil.get_kulfan_parameters(coordinates)
    z0 = [kp.upper_weights; kp.lower_weights; kp.leading_edge_weight; kp.TE_thickness]

    model_size = "xlarge"
    net_cache = NetParameters(; model_size=model_size)

    # inputs: 8 upper weights, 8 lower weights, leading edge weight, TE thickness, alpha, Re
    function wrapfun(z)
        k = KulfanParameters(z[1:8], z[9:16], z[17], z[18])
        outputs = get_aero_from_kulfan_parameters(k, z[19], z[20]; net_cache=net_cache)
        return [outputs.cl[1]; outputs.cd[1]; outputs.cm[1]; outputs.analysis_confidence[1]]
    end

    # independent derivatives: CasADi's AD through the Python version
    zs = cas.SX.sym("z", 20)
    aero = nf.get_aero_from_kulfan_parameters(;
        kulfan_parameters=pydict(
            "upper_weights" => pylist([zs[i - 1] for i in 1:8]),
            "lower_weights" => pylist([zs[i + 7] for i in 1:8]),
            "leading_edge_weight" => zs[16],
            "TE_thickness" => zs[17],
        ),
        alpha=zs[18],
        Re=zs[19],
        model_size=model_size,
    )
    outs = cas.vertcat(aero["CL"], aero["CD"], aero["CM"], aero["analysis_confidence"])
    casjac = cas.Function("casjac", pylist([zs]), pylist([cas.jacobian(outs, zs)]))

    for (alpha, reynolds) in ((-8.0, 2e5), (0.0, 1e6), (6.0, 1e6), (14.0, 3e6))
        z = [z0; alpha; reynolds]

        adjac = ForwardDiff.jacobian(wrapfun, z)
        pyjac = pyconvert(Matrix{Float64}, casjac(z).full())
        fdjac = FiniteDiff.finite_difference_jacobian(wrapfun, z, Val{:central})

        # relative to the largest derivative of each output, with d/dRe times Re
        column_scale = [ones(19); reynolds]'
        scale = maximum(abs.(pyjac .* column_scale); dims=2)
        @test maximum(abs.((adjac - pyjac) .* column_scale) ./ scale) < 1e-10
        @test maximum(abs.((adjac - fdjac) .* column_scale) ./ scale) < 1e-4
    end
end
