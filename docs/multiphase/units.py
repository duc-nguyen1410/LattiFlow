"""The worked parameter example of docs/multiphase-guide.md §5 (no Lattiflow needed).

    python units.py

An air bubble of diameter 2 mm rising in water. Physical data (20 C):
water rho 998 kg/m3, mu 1.0e-3 Pa s; air rho 1.2 kg/m3, mu 1.8e-5 Pa s;
sigma 0.072 N/m; g 9.81 m/s2.
Step 1: the dimensionless groups.  Step 2: choose the bubble diameter D in
cells and the gravity velocity sqrt(g D) in lattice units.  Step 3: every
lattice parameter follows from keeping the groups.
"""
import numpy as np

rho_w, mu_w, rho_a, mu_a, sigma, g, D = 998.0, 1.0e-3, 1.2, 1.8e-5, 0.072, 9.81, 2e-3
drho = rho_w - rho_a
Ug = np.sqrt(g * D)
Eo = drho * g * D ** 2 / sigma               # Eotvos (= Bond): gravity / surface tension
Oh = mu_w / np.sqrt(rho_w * sigma * D)        # Ohnesorge: viscosity / sqrt(inertia * tension)
Ar = rho_w * Ug * D / mu_w                    # Archimedes-type Reynolds number sqrt(g D) D / nu
print("physical groups")
print(f"   density ratio {rho_w / rho_a:.0f}, viscosity ratio {mu_w / mu_a:.1f}")
print(f"   Eo = {Eo:.3f}, Oh = {Oh:.2e}, Re_g = sqrt(g D) D / nu_w = {Ar:.0f}, "
      f"sqrt(g D) = {Ug:.3f} m/s")
print(f"   Morton number g mu^4 drho / (rho^2 sigma^3) = {g * mu_w**4 * drho / (rho_w**2 * sigma**3):.2e}")

print("\nlattice parameters (rho_heavy = 1, rho_light = 1 / ratio)")
print("   D    sqrt(gD)    g_lat     nu_water  tau_water  nu_air   sigma_lat  Ma_est  t_ref(steps)")
for D_lat in (40, 80, 160):
    for Ug_lat in (0.01, 0.02, 0.04):
        rl, rh = rho_a / rho_w, 1.0
        g_lat = Ug_lat ** 2 / D_lat
        nu_w = Ug_lat * D_lat / Ar                          # keep Re_g
        nu_a = nu_w * (mu_a / mu_w) * (rho_w / rho_a)       # keep the viscosity ratio
        sig = (rh - rl) * g_lat * D_lat ** 2 / Eo           # keep Eo
        print(f"  {D_lat:4d}   {Ug_lat:5.2f}   {g_lat:9.2e}   {nu_w:8.5f}   {3 * nu_w + 0.5:7.4f}"
              f"   {nu_a:7.4f}   {sig:8.4f}   {Ug_lat * np.sqrt(3):5.3f}   {D_lat / Ug_lat:7.0f}")
print("\nScaling every density and sigma by the same factor changes nothing (all forces/rho).")
print("Rule: tau_water = 3 nu + 1/2 must stay above about 0.51 (BGK); a larger D")
print("or a larger sqrt(gD) in lattice units raises it. Mobility: Pe = U D / M;")
print("with U = sqrt(gD) = 0.02, D = 80 and M = 0.02, Pe = 80.")
