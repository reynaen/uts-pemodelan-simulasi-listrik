"""Model sistem dinamik konsumsi energi listrik dan kapasitas pasokan.

Stok  : E (konsumsi energi tahunan, GWh) dan K (kapasitas terpasang, MW)
Aliran: pertumbuhan konsumsi dan penambahan/pensiun kapasitas
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit

HOURS = 8760.0


def peak_mw(E_gwh, LF):
    """Beban puncak (MW) dari energi tahunan (GWh) dan faktor beban."""
    return E_gwh * 1000.0 / (HOURS * LF)


def init_capacity(E0, p):
    return (1.0 + p["m0"]) * peak_mw(E0, p["LF"])


def rhs(t, y, p):
    E, K = y
    k_target = (1.0 + p["m"]) * peak_mw(E, p["LF"])
    dE = p["g"] * E
    dK = max(k_target - K, 0.0) / p["tau"] - p["delta"] * K
    return [dE, dK]


def _pack(t, E, K, p):
    D = peak_mw(E, p["LF"])
    return {"t": np.asarray(t), "E": np.asarray(E), "K": np.asarray(K),
            "D": np.asarray(D), "RM": (np.asarray(K) - D) / D}


def run_ode(p, E0, t_eval, K0=None):
    """Integrasi RK45 (SciPy)."""
    if K0 is None:
        K0 = init_capacity(E0, p)
    t = np.asarray(t_eval, float)
    sol = solve_ivp(rhs, (t[0], t[-1]), [E0, K0], t_eval=t, args=(p,),
                    method="RK45", rtol=1e-8, atol=1e-6, max_step=0.1)
    return _pack(sol.t, sol.y[0], sol.y[1], p)


def run_euler(p, E0, t_end, dt, K0=None):
    """Integrasi Euler eksplisit; hasil diambil pada titik tahun bulat."""
    if K0 is None:
        K0 = init_capacity(E0, p)
    n = int(round(t_end / dt))
    E, K = E0, K0
    Es, Ks = [E], [K]
    for _ in range(n):
        dE, dK = rhs(0.0, [E, K], p)
        E, K = E + dt * dE, K + dt * dK
        Es.append(E)
        Ks.append(K)
    step = int(round(1.0 / dt))
    t = np.arange(0, n + 1) * dt
    return _pack(t[::step], np.array(Es)[::step], np.array(Ks)[::step], p)


def fit_growth(t, E):
    """Estimasi E0 dan g dari E(t) = E0 * exp(g t)."""
    f = lambda tt, E0, g: E0 * np.exp(g * tt)
    popt, _ = curve_fit(f, t, E, p0=[E[0], 0.0])
    return float(popt[0]), float(popt[1])


def mape(a, f):
    a, f = np.asarray(a, float), np.asarray(f, float)
    return float(np.mean(np.abs(a - f) / a) * 100)


def rmse(a, f):
    a, f = np.asarray(a, float), np.asarray(f, float)
    return float(np.sqrt(np.mean((a - f) ** 2)))
