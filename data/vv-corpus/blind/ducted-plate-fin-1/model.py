"""Blind case 1, a second and independent estimate: textbook laws for laminar flow developing between fins, joined to
conduction along the metal. Used to check the solver and to see how much each unknown moves the answer. The measured
values were not read.

Laws: apparent friction (Shah's form: hydrodynamic entry joined to the developed f Re of a rectangular channel),
Nusselt number of simultaneously developing laminar flow (Muzychka and Yovanovich 2004, uniform-flux constants, local),
fin efficiency tanh(mH)/(mH), a sharp-edged contraction and a Borda-Carnot expansion."""
import math
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from case import (AREA, ASSUMED, CHANNELS, D_H, DUCT_AREA, FINS, H, L, Q_INPUT, RE, SENSORS, T_BASE, T_FIN, W_CH,  # noqa: E402
                  k_air, mu)

CP = 1007.0
PR = 0.71


def developed():
    a = W_CH / H
    f_re = 24 * (1 - 1.3553 * a + 1.9467 * a**2 - 1.7012 * a**3 + 0.9564 * a**4 - 0.2537 * a**5)
    nu = 8.235 * (1 - 2.0421 * a + 3.0853 * a**2 - 2.4765 * a**3 + 1.0578 * a**4 - 0.1861 * a**5)
    return f_re, nu


F_RE, NU_H1 = developed()


def nusselt(x_star):
    """Local Nusselt number on D_h at x* = x/(D_h Re Pr)."""
    x = max(x_star, 1e-7)
    f_pr = 0.886 / (1 + (1.909 * PR ** (1 / 6)) ** 4.5) ** (2 / 9)  # uniform flux
    flow = 0.5 * f_pr / math.sqrt(x)                      # developing velocity profile
    # Thermal entry with a developed profile: C2 C3 (f Re/x*)^(1/3), local, uniform flux.
    leveque = 0.501 * 1.0 * (F_RE / x) ** (1 / 3)
    m = 2.27 + 1.65 * PR ** (1 / 3)
    return ((leveque**5 + NU_H1**5) ** (m / 5) + flow**m) ** (1 / m)


def rise(point, enhance=1.0, **changes):
    a = {**ASSUMED, **changes}
    guess = 20.0
    for _ in range(30):
        t_film = a["t_in"] + guess / 2
        rho = a["pressure"] / (287.05 * t_film)
        re = RE[point] * a["re_factor"]
        u = re * mu(t_film) / (rho * D_H)
        m_dot = rho * u * W_CH * H / 2          # one half channel
        q = Q_INPUT * (1 - a["loss"]) / (2 * CHANNELS)
        k = k_air(t_film)
        n = 400
        dx = L / n
        half = (W_CH + T_FIN) / 2
        metal = a["k_al"] * (half * T_BASE + T_FIN / 2 * H)
        g = []
        for i in range(n):
            x = (i + 0.5) * dx
            h = enhance * nusselt(x / (D_H * re * PR)) * k / D_H
            m = math.sqrt(h / (a["k_al"] * T_FIN / 2))
            g.append(h * (H * math.tanh(m * H) / (m * H) + W_CH / 2))
        # Tridiagonal solve for the base, with the air marched along; repeat until they agree.
        base = [guess] * n
        for _ in range(4000):
            air, at = [], 0.0
            for i in range(n):
                ntu = g[i] * dx / (m_dot * CP)
                out = base[i] - (base[i] - at) * math.exp(-ntu)
                air.append((out - at) * m_dot * CP / (g[i] * dx))   # mean metal-to-air difference of the cell
                at = out
            lo, di, up, rhs = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n
            for i in range(n):
                c = metal / dx
                left, right = (c if i else 0.0), (c if i < n - 1 else 0.0)
                s = g[i] * dx
                lo[i], up[i], di[i] = -left, -right, left + right + s
                rhs[i] = q * dx / L + s * (base[i] - air[i])
            for i in range(1, n):
                w = lo[i] / di[i - 1]
                di[i] -= w * up[i - 1]
                rhs[i] -= w * rhs[i - 1]
            new = [0.0] * n
            new[-1] = rhs[-1] / di[-1]
            for i in range(n - 2, -1, -1):
                new[i] = (rhs[i] - up[i] * new[i + 1]) / di[i]
            step = max(abs(p - b) for p, b in zip(new, base))
            base = new
            if step < 1e-5:
                break
        mean = sum(base[min(n - 1, int(s * n))] for s in SENSORS) / len(SENSORS)
        if abs(mean - guess) < 1e-3:
            break
        guess = mean
    x_plus = L / (D_H * re)
    f_app = math.sqrt((3.44 / math.sqrt(x_plus)) ** 2 + F_RE**2) / re
    t_mean = a["t_in"] + at / 2
    head_in = 0.5 * a["pressure"] / (287.05 * a["t_in"]) * (u * a["t_in"] / t_film) ** 2
    head = head_in * t_mean / a["t_in"]
    sigma = CHANNELS * W_CH * H / DUCT_AREA
    core = 4 * f_app * (L / D_H) * head
    ends = head_in * (0.42 * (1 - sigma) + (1 - sigma) ** 2)  # the profile change is already in f_app
    acceleration = 2 * head_in * at / a["t_in"]
    return {"rise": mean, "h": Q_INPUT / (AREA * mean), "dp": core + ends + acceleration, "air": at, "u": u,
            "nu_end": nusselt(L / (D_H * re * PR))}


if __name__ == "__main__":
    print("developed f Re %.2f, Nu %.2f" % (F_RE, NU_H1))
    for p in RE:
        r = rise(p)
        print(p, " ".join(f"{k}={v:.2f}" for k, v in r.items()))
    for p in ("P1", "P4", "P7"):
        r0 = rise(p)
        print(p, "changes of h and of the pressure drop, %")
        for name, change in (
            ("inlet 292 K", {"t_in": 292.0}), ("inlet 300 K", {"t_in": 300.0}), ("k 193", {"k_al": 193.0}), ("k 218", {"k_al": 218.0}),
            ("loss 4.2 %", {"loss": 0.042}), ("loss 9.3 %", {"loss": 0.093}), ("Re -2.55 %", {"re_factor": 0.9745}),
            ("Re +2.55 %", {"re_factor": 1.0255}), ("pressure 98 kPa", {"pressure": 98000.0}),
            ("film coefficient +10 %", {"enhance": 1.1}), ("film coefficient +30 %", {"enhance": 1.3}),
        ):
            r = rise(p, **change)
            print(f"   {name:24s} {100 * (r['h'] / r0['h'] - 1):6.2f} {100 * (r['dp'] / r0['dp'] - 1):6.2f}")
