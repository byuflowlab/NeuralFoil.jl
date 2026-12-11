# Advanced Usage

## Caching Neural Net Parameters

Caching the neural net parameters beforehand skips the process of reading in the parameter files when calling one of the analysis functions. This is particularly helpful in optmization settings where the analysis will be called many times.

```@setup cache
using NeuralFoil
```

```@example cache
using BenchmarkTools

x, y = NeuralFoil.naca4()
coordinates = [x y]
alpha = range(-5,10,step=1.0)
Re = 1e6
model_size = "xlarge"

# Without Caching
t = @benchmark get_aero_from_coordinates(coordinates, alpha, Re; model_size=model_size)
```

```@example cache
# With Caching
net_cache = NetParameters(;model_size=model_size)

t = @benchmark get_aero_from_coordinates(coordinates, alpha, Re; net_cache=net_cache)
```

As we can see, caching the network parameters is helpful if the analysis is to be called many times.

## Analytic Derivatives

ForwardDiff differentiates any of the analysis functions directly. For the confidence, lift, drag, and moment coefficients there are also derivatives computed analytically, which are faster: for the xlarge model, the full Jacobian of one case takes about 74 microseconds on one BLAS thread, against about 360 for ForwardDiff through `get_aero_from_kulfan_parameters`.

`get_aero_jacobian_from_kulfan_parameters` returns the four coefficients of one case and their derivatives with respect to the Kulfan parameters, the angle of attack, and the Reynolds number. The rows of the Jacobian are analysis_confidence, cl, cd, and cm. The columns are the 8 upper weights, the 8 lower weights, the leading edge weight, the trailing edge thickness, alpha (per degree), and Re. A `DerivativeCache` holds the network parameters and the work arrays, like `NetParameters` does for the analysis functions. Every call overwrites the work arrays, so one cache must not be used by two tasks or threads at once; calls without `cache` allocate their own.

```@setup derivatives
using NeuralFoil
```

```@example derivatives
x, y = NeuralFoil.naca4()
kulfan_parameters = NeuralFoil.get_kulfan_parameters([x y])

cache = DerivativeCache(; model_size="xlarge")

outputs = get_aero_jacobian_from_kulfan_parameters(kulfan_parameters, 5.0, 1e6; cache=cache)
outputs.jacobian
```

When only the derivatives with respect to the angle of attack and the Reynolds number are needed, `get_aero_alpha_re_derivatives_from_kulfan_parameters` computes them for many cases at once. Its cache must hold at least `length(alpha) * length(Re)` cases.

```@example derivatives
alpha = range(-5, 10; step=1.0)
Re = 1e6
cache = DerivativeCache(; model_size="xlarge", n_cases=length(alpha))

outputs = get_aero_alpha_re_derivatives_from_kulfan_parameters(
    kulfan_parameters, alpha, Re; cache=cache
)
outputs.d_dalpha.cl
```

To use the analytic derivatives inside a model differentiated by ForwardDiff, call `get_aero_coefficients_from_kulfan_parameters`. With ForwardDiff loaded, when its inputs are Duals, the derivatives of its outputs come from the analytic Jacobian. Derivatives through `get_aero_from_kulfan_parameters` always come from ForwardDiff.

```@example derivatives
using ForwardDiff

cache = DerivativeCache(; model_size="xlarge")

function lift_to_drag(alpha)
    outputs = get_aero_coefficients_from_kulfan_parameters(
        kulfan_parameters, alpha, 1e6; cache=cache
    )
    return outputs.cl / outputs.cd
end

ForwardDiff.derivative(lift_to_drag, 5.0)
```
