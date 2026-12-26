# Lid-driven cavity at Re = 100 with Oceananigans, for the run-time table of
# docs/examples/cavity.md. The same problem and the same end as examples/cavity.py:
# a unit square, three walls at rest, the lid moves at speed 1, viscosity 1 / Re;
# the run stops when the velocity on the vertical centre line changes by less than
# 1e-6 in one time unit, or after 40 time units.
#
#     julia --project=<env> [-t 8] cavity_timing_oceananigans.jl <cpu|gpu> <N> <csv file>
#
# Numerics: the defaults of NonhydrostaticModel (second-order centred advection,
# third-order Runge-Kutta, FFT pressure solver), double precision. Time step: the
# smaller of an advective CFL number of 0.5 and 0.125 dx^2 Re, the diffusive limit
# of the validation script that Oceananigans ships (validation/lid_driven_cavity).
# The time measured is the time loop of a second model; a first one runs 30 steps
# before it, so that compilation is not part of the time.
# Appends one line to the csv file:
#   code,version,device,threads,N,t_end,steps,seconds,deviation,last_change

using Oceananigans
using Printf

const device = ARGS[1]
const N = parse(Int, ARGS[2])
const csv = ARGS[3]
if device == "gpu"
    using CUDA
end
const arch = device == "gpu" ? GPU() : CPU()
const Re = 100.0

# Ghia, Ghia & Shin (1982), Table I, Re = 100: (y, u / U) on the vertical centre line,
# the values of examples/cavity.cpp.
const ghia = [(1.0000, 1.00000), (0.9766, 0.84123), (0.9688, 0.78871), (0.9609, 0.73722),
              (0.9531, 0.68717), (0.8516, 0.23151), (0.7344, 0.00332), (0.6172, -0.13641),
              (0.5000, -0.20581), (0.4531, -0.21090), (0.2813, -0.15662), (0.1719, -0.10150),
              (0.1016, -0.06434), (0.0703, -0.04775), (0.0625, -0.04192), (0.0547, -0.03717),
              (0.0000, 0.00000)]

# The cavity lies in the (y, z) plane; the lid is the top and moves in y.
function build()
    grid = RectilinearGrid(arch, size=(N, N), y=(0, 1), z=(0, 1), topology=(Flat, Bounded, Bounded))
    v_bcs = FieldBoundaryConditions(top=ValueBoundaryCondition(1.0), bottom=ValueBoundaryCondition(0.0))
    w_bcs = FieldBoundaryConditions(north=ValueBoundaryCondition(0.0), south=ValueBoundaryCondition(0.0))
    model = NonhydrostaticModel(grid; boundary_conditions=(v=v_bcs, w=w_bcs),
                                closure=ScalarDiffusivity(ν=1 / Re))
    max_Δt = 0.125 * (1 / N)^2 * Re
    simulation = Simulation(model, Δt=max_Δt, stop_time=1.0, verbose=false)
    conjure_time_step_wizard!(simulation, IterationInterval(10), cfl=0.5, max_Δt=max_Δt)
    return simulation
end

# v on the line y = 1/2 (the y face N/2 + 1) at the N cell centres in z.
centre_line(model) = Array(interior(model.velocities.v, 1, N ÷ 2 + 1, :))

function interpolate(xs, ys, x)
    i = clamp(searchsortedlast(xs, x), 1, length(xs) - 1)
    return ys[i] + (x - xs[i]) / (xs[i + 1] - xs[i]) * (ys[i + 1] - ys[i])
end

warm = build()
warm.stop_iteration = 30
run!(warm)
centre_line(warm.model)

simulation = build()
model = simulation.model
profile = centre_line(model)
change = Inf
t0 = time_ns()
for k in 1:40
    global profile, change
    simulation.stop_time = k
    run!(simulation)
    now = centre_line(model)
    change = maximum(abs, now .- profile)
    profile = now
    change < 1e-6 && break
end
seconds = (time_ns() - t0) / 1e9

zc = [(k - 0.5) / N for k in 1:N]
xs, ys = vcat(0.0, zc, 1.0), vcat(0.0, profile, 1.0)
deviation = maximum(abs(interpolate(xs, ys, y) - u) for (y, u) in ghia)
line = @sprintf("oceananigans,%s,%s,%d,%d,%.1f,%d,%.2f,%.4f,%.1e", string(pkgversion(Oceananigans)), device,
                Threads.nthreads(), N, model.clock.time, model.clock.iteration, seconds, deviation, change)
println(line)
open(csv, "a") do io
    println(io, line)
end
