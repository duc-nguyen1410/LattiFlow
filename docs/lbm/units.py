"""Worked unit conversion of docs/lbm-guide.md §6 (no LattiFlow needed).

    python docs/lbm/units.py

Problem: water (nu = 1.0e-6 m^2/s, rho = 1000 kg/m^3) in a 2D channel of
height h = 1 cm, driven by a pressure gradient so that the centre-line
velocity is 1 cm/s. Reynolds number Re = u_max h / nu = 100.

Three numbers fix the conversion: the cell size dx, the time step dt and the
density scale rho_phys. Choose
  1. the resolution: H cells across the channel, dx = h / H;
  2. the lattice velocity u_lat (sets the Mach number): dt = u_lat dx / u_phys;
then everything else follows, in particular nu_lat = nu dt / dx^2 and
tau = 1/2 + nu_lat / cs^2.
"""
import math

nu, rho, h, u_phys, t_phys = 1.0e-6, 1000.0, 0.01, 0.01, 10.0
cs = 1 / math.sqrt(3)
Re = u_phys * h / nu
G_phys = 8 * nu * rho * u_phys / h ** 2  # pressure gradient (Pa/m) for u_max = u_phys
print(f"Re = {Re:g},  -dp/dx = {G_phys:.4g} Pa/m,  run {t_phys:g} s of physical time\n")


def convert(H, u_lat):
    dx = h / H
    dt = u_lat * dx / u_phys
    nu_lat = nu * dt / dx ** 2
    tau = 0.5 + nu_lat / cs ** 2
    G_lat = G_phys / rho * dt ** 2 / dx  # force per volume: (kg/m^2/s^2) -> lattice
    return dx, dt, nu_lat, tau, G_lat, int(round(t_phys / dt))


print("Step by step, H = 64 cells, u_lat = 0.05:")
dx, dt, nu_lat, tau, G_lat, steps = convert(64, 0.05)
print(f"  dx     = h / H                 = {dx:.4e} m")
print(f"  dt     = u_lat dx / u_phys     = {dt:.4e} s")
print(f"  nu_lat = nu dt / dx^2          = {nu_lat:.5f}")
print(f"  tau    = 1/2 + 3 nu_lat        = {tau:.5f}")
print(f"  Ma     = u_lat / cs            = {0.05 / cs:.4f}")
print(f"  G_lat  = (dp/dx / rho) dt^2/dx = {G_lat:.4e}   (check: 8 nu_lat u_lat / H^2 = "
      f"{8 * nu_lat * 0.05 / 64 ** 2:.4e})")
print(f"  steps  = t / dt                = {steps}")
print(f"  pressure: p_phys - p0 = rho cs^2 (rho_lat - 1) dx^2 / dt^2,  1 unit of rho_lat = "
      f"{rho * cs ** 2 * dx ** 2 / dt ** 2:.4g} Pa\n")

print("Refining the grid, two ways (same physical problem):")
print(f"{'scaling':10s} {'H':>4s} {'u_lat':>7s} {'Ma':>6s} {'tau':>8s} {'dt (s)':>10s} {'steps':>8s} {'cells*steps':>12s}")
for H in (32, 64, 128, 256):
    for scaling, u_lat in (("acoustic", 0.05), ("diffusive", 0.05 * 64 / H)):
        dx, dt, nu_lat, tau, G_lat, steps = convert(H, u_lat)
        print(f"{scaling:10s} {H:4d} {u_lat:7.4f} {u_lat / cs:6.3f} {tau:8.5f} {dt:10.3e} {steps:8d} "
              f"{H * H * steps:12.2e}")
print("\nacoustic : Ma fixed, tau - 1/2 = 3 u_lat H / Re grows with H; the compressibility error stays;"
      "\n           coarse grids or high Re push tau towards 1/2 (stability limit)")
print("diffusive: tau fixed, Ma ~ 1/H (compressibility error falls like 1/H^2), steps ~ H^2")
