# Reference for langmuir_turbulence.py: the Oceananigans example "Langmuir turbulence"
# (https://clima.github.io/OceananigansDocumentation/stable/literated/langmuir_turbulence/),
# with the profiles averaged over the last 30 minutes and written as CSV.
#
#   julia langmuir_turbulence_oceananigans.jl [waves|nowaves] [output.csv]
using Oceananigans, Oceananigans.Units, CUDA, Random, Printf
Random.seed!(1337)
waves = get(ARGS, 1, "waves") == "waves"
out = get(ARGS, 2, "langmuir_oceananigans.csv")

grid = RectilinearGrid(GPU(), size=(128, 128, 64), extent=(128, 128, 64), halo=(5, 5, 5))
g = 9.80665
const wavenumber = 2π / 60
const vertical_scale = 1 / 2wavenumber
const Uˢ = 0.8^2 * wavenumber * sqrt(g * wavenumber)
∂z_uˢ(z, t) = Uˢ * exp(z / vertical_scale) / vertical_scale
τx, Jᵇ, N² = -3.72e-5, 2.307e-8, 1.936e-5
u_bcs = FieldBoundaryConditions(top = FluxBoundaryCondition(τx))
b_bcs = FieldBoundaryConditions(top = FluxBoundaryCondition(Jᵇ), bottom = GradientBoundaryCondition(N²))
options = waves ? (; stokes_drift = UniformStokesDrift(; ∂z_uˢ)) : (;)
model = NonhydrostaticModel(grid; coriolis = FPlane(f=1e-4), advection = WENO(order=9), tracers = :b,
                            buoyancy = BuoyancyTracer(), boundary_conditions = (u=u_bcs, b=b_bcs), options...)
Ξ(z) = randn() * exp(z / 4)
u★ = sqrt(abs(τx))
set!(model, u = (x, y, z) -> u★ * 1e-1 * Ξ(z), w = (x, y, z) -> u★ * 1e-1 * Ξ(z),
     b = (x, y, z) -> N² * min(z, -33) + 1e-1 * Ξ(z) * N² * grid.Lz)
simulation = Simulation(model, Δt=45.0, stop_time=4hours)
conjure_time_step_wizard!(simulation, cfl=1.0, max_Δt=1minute)

u, v, w = model.velocities
b = model.tracers.b
center(a) = @at (Center, Center, Center) a
U, V, B = (Average(a, dims=(1, 2)) for a in (u, v, b))
names = (:u, :v, :b, :wu, :wv, :ww, :uu, :vv, :wb)
products = (u, v, b, center(w * u), center(w * v), center(w * w), center(u * u), center(v * v), center(w * b))
fields = [Field(Average(a, dims=(1, 2))) for a in products]
total, count = zeros(64, length(fields)), Ref(0)
function sample(sim)
    time(sim) > 3.5hours || return nothing
    for (i, a) in enumerate(fields)
        compute!(a)
        total[:, i] .+= Array(interior(a, 1, 1, :))[1:64]
    end
    # variances and fluxes of the deviations: <w> = 0, so only uu and vv change
    for (i, m) in ((7, 1), (8, 2))
        total[:, i] .-= Array(interior(fields[m], 1, 1, :))[1:64] .^ 2
    end
    count[] += 1
    return nothing
end
progress(sim) = @printf("t = %.2f h, step %d, max |w| = %.4f m/s, wall %s\n", time(sim) / 3600, iteration(sim),
                        maximum(abs, w), prettytime(sim.run_wall_time))
add_callback!(simulation, sample, TimeInterval(1minute))
add_callback!(simulation, progress, TimeInterval(20minutes))
run!(simulation)
total ./= count[]
open(out, "w") do io
    println(io, "z,", join(names, ","))
    for k in 1:64
        println(io, join((@sprintf("%.8e", a) for a in (k - 64.5, total[k, :]...)), ","))
    end
end
@printf("largest <w'w'> = %.3f u*^2, %d samples, wall %s\n", maximum(total[:, 6]) / abs(τx), count[], prettytime(simulation.run_wall_time))
