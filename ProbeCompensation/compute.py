"""Numbers and figures for the RF-compensated Langmuir probe note.

Run:  python3 compute.py
Writes figures/*.pdf and numbers.tex (LaTeX macros used by the document).

All plasma parameters follow the candidacy report (argon, n_e = 1e17 m^-3,
T_e = 3 eV, tip r = 0.1 mm, L = 5 mm, V_p RF amplitude ~ 30 V).  The choke
values (L, Q, self-resonance) are illustrative, not the purchased parts.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import i0

# ---------------------------------------------------------------- constants
e = 1.602176634e-19
eps0 = 8.8541878128e-12
me = 9.1093837e-31
amu = 1.66053907e-27
M_Ar = 39.948 * amu

# ---------------------------------------------------------------- plasma / probe
ne = 1e17          # m^-3
Te = 3.0           # eV
Vrf = 30.0         # V, amplitude of plasma-potential oscillation at 13.56 MHz
Vrf2 = 10.0        # V, assumed amplitude of the 27.12 MHz harmonic
rp, Lp = 0.1e-3, 5e-3
A_tip = 2 * np.pi * rp * Lp + np.pi * rp**2
A_ref = 1e-4       # 1 cm^2 reference band (Lunch & Learn design)
C_stray = 0.3e-12  # F, budget between tip node and ground
C_c = 1e-9         # F, coupling capacitor reference band -> tip

lamD = np.sqrt(eps0 * Te / (ne * e))
uB = np.sqrt(Te * e / M_Ar)
I_isat_tip = 0.61 * ne * e * uB * A_tip
R_tip = Te / I_isat_tip                       # dI/dV at floating = I_i/Te
s_sh = 5 * lamD                               # floating sheath ~ 5 lambda_D
C_tip = 2 * np.pi * eps0 * Lp / np.log((rp + s_sh) / rp)
I_isat_ref = 0.61 * ne * e * uB * A_ref
R_ref = Te / I_isat_ref
C_ref = eps0 * A_ref / s_sh

f1, f2 = 13.56e6, 27.12e6


def par(*Z):
    return 1.0 / sum(1.0 / z for z in Z)


def Zsheath(R, C, f):
    return par(R, 1 / (1j * 2 * np.pi * f * C))


# ---- chokes: self-resonant inductor = L || C_par || R_loss (Q at resonance)
def Zchoke(f, f0, XL0=1.0e3, Q=40.0):
    L = XL0 / (2 * np.pi * f0)
    Cp = 1 / ((2 * np.pi * f0) ** 2 * L)
    Rp = Q * XL0
    w = 2 * np.pi * f
    return par(1j * w * L, 1 / (1j * w * Cp), Rp)


def Zchain(f):
    # two chokes at 13.56 MHz and two at 27.12 MHz, in series
    return 2 * Zchoke(f, f1) + 2 * Zchoke(f, f2)


def ratio(f, with_ref=True, with_chokes=True, Cs=C_stray, Aref=A_ref):
    """|V_sheath / V_p| at the tip: voltage-divider model."""
    Zt = Zsheath(R_tip, C_tip, f)
    if with_ref:
        Rr = Te / (0.61 * ne * e * uB * Aref)
        Cr = eps0 * Aref / s_sh
        Zup = par(Zt, Zsheath(Rr, Cr, f) + 1 / (1j * 2 * np.pi * f * C_c))
    else:
        Zup = Zt
    Zs = 1 / (1j * 2 * np.pi * f * Cs)
    if with_chokes:
        Zg = par(Zchain(f), Zs)
    else:
        Zg = par(50.0, 1 / (1j * 2 * np.pi * f * 100e-12))  # cable + 50 ohm
    return np.abs(Zup / (Zup + Zg))


# ---------------------------------------------------------------- I-V model
def iv_curve(V, a_list, Vp=0.0):
    """Time-averaged cylindrical probe current for V_p(t)=Vp+a*Te*cos(wt)."""
    I_es = 0.25 * ne * e * np.sqrt(8 * Te * e / (np.pi * me)) * A_tip
    th = np.linspace(0, 2 * np.pi, 2001)[:-1]
    out = {}
    for a in a_list:
        Vpt = Vp + a * Te * np.cos(th)
        x = (V[:, None] - Vpt[None, :]) / Te
        Ie = np.where(x < 0, I_es * np.exp(np.minimum(x, 0)),
                      I_es * 2 / np.sqrt(np.pi) * np.sqrt(np.maximum(x, 0) + np.pi / 4))
        out[a] = Ie.mean(axis=1) - I_isat_tip
    return out, I_es


def naive_analysis(V, I):
    """What a standard analysis would report from a distorted curve."""
    Ie = I + I_isat_tip
    Vf = V[np.argmin(np.abs(I))]
    d1 = np.gradient(Ie, V)
    Vp = V[np.argmax(d1)]
    m = (V > Vf + 0.5) & (V < Vp - 0.5 * (Vp - Vf)) & (Ie > 0)
    if m.sum() < 3:
        m = (V > Vf) & (V < Vp) & (Ie > 0)
    slope = np.polyfit(V[m], np.log(Ie[m]), 1)[0]
    Te_app = 1 / slope
    ne_app = np.interp(Vp, V, Ie)  # electron current at apparent V_p
    return Te_app, Vf, Vp, ne_app


V = np.linspace(-80, 40, 6001)
a_list = [0, 1, 3, 10]
curves, I_es = iv_curve(V, a_list)
rows = []
for a in a_list:
    rows.append((a,) + naive_analysis(V, curves[a]))
ne_true = rows[0][4]

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150})
cols = ["#002E5D", "#1f9e89", "#F5AA1C", "#B22222"]

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
for a, c in zip(a_list, cols):
    lab = r"$e\tilde V_p/T_e=%g$" % a
    ax[0].plot(V, curves[a] * 1e3, c=c, label=lab)
    Ie = curves[a] + I_isat_tip
    ax[1].semilogy(V, np.maximum(Ie, 1e-12) * 1e3, c=c, label=lab)
ax[0].set_xlabel("probe bias $V_B$ (V)"); ax[0].set_ylabel("$I$ (mA)")
ax[0].set_xlim(-60, 30); ax[0].set_ylim(-0.5, 5)
ax[1].set_xlabel("probe bias $V_B$ (V)"); ax[1].set_ylabel(r"$I_e$ (mA)")
ax[1].set_xlim(-60, 30); ax[1].set_ylim(1e-4, 10)
ax[1].legend(fontsize=7, loc="lower right")
ax[0].axvline(0, c="gray", ls=":", lw=0.8)
ax[1].axvline(0, c="gray", ls=":", lw=0.8)
fig.tight_layout(); fig.savefig("figures/iv_distortion.pdf"); plt.close(fig)

# EEPF smearing: second derivative of the averaged curve (retarding side)
fig, ax = plt.subplots(figsize=(6.0, 2.6))
d2_ref = None
for a, c in zip([0, 0.5, 1, 3], cols):
    Ia = iv_curve(V, [a])[0][a]
    d2 = np.gradient(np.gradient(Ia, V), V)
    eps = -V                      # energy measured from the true V_p = 0
    if d2_ref is None:
        d2_ref = np.interp(1.0, eps[::-1], d2[::-1])
    m = (eps > 0) & (eps < 25)
    ax.semilogy(eps[m], np.maximum(d2[m] / d2_ref, 1e-12), c=c,
                label=r"$e\tilde V_{sh}/T_e=%g$" % a)
ax.set_xlabel(r"electron energy $\varepsilon = e(V_p - V_B)$ (eV)")
ax.set_ylabel(r"$d^2I/dV^2$ (normalised)")
ax.set_ylim(1e-4, 3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("figures/eepf.pdf"); plt.close(fig)

# time-domain picture
t = np.linspace(0, 2 / f1, 400)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
Vp0 = 20.0
vp = Vp0 + Vrf * np.cos(2 * np.pi * f1 * t)
VB = 5.0
r = ratio(f1)
vtip = VB + Vrf * (1 - r) * np.cos(2 * np.pi * f1 * t)
for k, (vt, ttl) in enumerate([(np.full_like(t, VB), "uncompensated: tip fixed"),
                               (vtip, "compensated: tip follows $V_p$")]):
    ax[k].plot(t * 1e9, vp, c=cols[0], label="plasma $V_p(t)$")
    ax[k].plot(t * 1e9, vt, c=cols[3], label="tip $V_{tip}(t)$")
    ax[k].fill_between(t * 1e9, vt, vp, color=cols[2], alpha=0.25,
                       label="sheath voltage")
    ax[k].set_title(ttl, fontsize=9); ax[k].set_xlabel("time (ns)")
ax[0].set_ylabel("potential (V)"); ax[0].legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig("figures/time_domain.pdf"); plt.close(fig)

# transfer function
f = np.logspace(6, 8.3, 800)
fig, ax = plt.subplots(figsize=(6.0, 3.0))
ax.loglog(f / 1e6, ratio(f, with_ref=False, with_chokes=False), c="gray",
          label="no compensation")
ax.loglog(f / 1e6, ratio(f, with_ref=False), c=cols[3], label="chokes only")
ax.loglog(f / 1e6, ratio(f), c=cols[0], lw=1.8, label="chokes + reference band")
ax.axhline(0.5 * Te / Vrf, c=cols[2], ls="--", lw=1)
ax.text(1.1, 0.5 * Te / Vrf * 1.15, r"$0.5\,T_e/e\tilde V_p$ for $\tilde V_p=30$ V",
        fontsize=7, color="#9a6a00")
for ff in (13.56, 27.12):
    ax.axvline(ff, c="k", ls=":", lw=0.8)
ax.set_xlabel("frequency (MHz)"); ax.set_ylabel(r"$|\tilde V_{sh}/\tilde V_p|$")
ax.set_ylim(5e-3, 1.5); ax.legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig("figures/transfer.pdf"); plt.close(fig)

# choke impedance
fig, ax = plt.subplots(figsize=(6.0, 2.6))
ax.semilogy(f / 1e6, np.abs(Zchain(f)) / 1e3, c=cols[0], label="4-choke chain")
ax.semilogy(f / 1e6, np.abs(1 / (1j * 2 * np.pi * f * C_stray)) / 1e3, c=cols[3],
            ls="--", label="0.3 pF stray")
ax.semilogy(f / 1e6, np.abs(par(Zchain(f), 1 / (1j * 2 * np.pi * f * C_stray))) / 1e3,
            c=cols[1], label="chain $\\parallel$ stray (what the tip sees)")
for ff in (13.56, 27.12):
    ax.axvline(ff, c="k", ls=":", lw=0.8)
ax.set_xscale("log"); ax.set_xlim(1, 200)
ax.set_xlabel("frequency (MHz)"); ax.set_ylabel(r"$|Z|$ (k$\Omega$)")
ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("figures/choke.pdf"); plt.close(fig)

# design map: residual ratio vs stray capacitance for several band areas
Cs = np.linspace(0.05e-12, 1.5e-12, 200)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for k, ff in enumerate((f1, f2)):
    for Aref, c in zip((0.3e-4, 1e-4, 3e-4), cols[1:]):
        ax[k].plot(Cs * 1e12, [ratio(ff, Cs=x, Aref=Aref) for x in Cs], c=c,
                   label="band %.1f cm$^2$" % (Aref * 1e4))
    lim = 0.5 * Te / (Vrf if k == 0 else Vrf2)
    ax[k].axhline(lim, c=cols[2], ls="--", lw=1)
    ax[k].set_title("%.2f MHz (limit for $\\tilde V$=%d V)" % (ff / 1e6, Vrf if k == 0 else Vrf2),
                    fontsize=8)
    ax[k].set_xlabel("stray capacitance (pF)")
ax[0].set_ylabel(r"$|\tilde V_{sh}/\tilde V_p|$"); ax[0].legend(fontsize=7)
ax[0].set_ylim(0, 0.25)
fig.tight_layout(); fig.savefig("figures/design_map.pdf"); plt.close(fig)

# ---------------------------------------------------------------- numbers
def z(x):
    return abs(x)

N = {
    "lamD": lamD * 1e6, "uB": uB, "Atip": A_tip * 1e6, "Iitip": I_isat_tip * 1e6,
    "Rtip": R_tip / 1e3, "Ctip": C_tip * 1e12,
    "ZCtipA": 1 / (2 * np.pi * f1 * C_tip) / 1e3,
    "Iiref": I_isat_ref * 1e3, "Rref": R_ref / 1e3, "Cref": C_ref * 1e12,
    "ZCrefA": 1 / (2 * np.pi * f1 * C_ref) / 1e3,
    "ZrefA": z(Zsheath(R_ref, C_ref, f1)) / 1e3,
    "ZrefB": z(Zsheath(R_ref, C_ref, f2)) / 1e3,
    "ZtipA": z(Zsheath(R_tip, C_tip, f1)) / 1e3,
    "AreaRatio": A_ref / A_tip,
    "ZstrayA": 1 / (2 * np.pi * f1 * C_stray) / 1e3,
    "ZstrayB": 1 / (2 * np.pi * f2 * C_stray) / 1e3,
    "ZchainA": z(Zchain(f1)) / 1e3, "ZchainB": z(Zchain(f2)) / 1e3,
    "ZgA": z(par(Zchain(f1), 1 / (1j * 2 * np.pi * f1 * C_stray))) / 1e3,
    "ZgB": z(par(Zchain(f2), 1 / (1j * 2 * np.pi * f2 * C_stray))) / 1e3,
    "rNoneA": ratio(f1, False, False), "rChkA": ratio(f1, False),
    "rFullA": ratio(f1), "rFullB": ratio(f2),
    "VshA": ratio(f1) * Vrf, "VshB": ratio(f2) * Vrf2,
    "VshChkA": ratio(f1, False) * Vrf,
    "IzeroHalf": i0(0.5), "IzeroTen": i0(10.0),
    "VfShiftTen": Te * np.log(i0(10.0)),
    "VfShiftHalf": Te * np.log(i0(0.5)),
}
# width of the frequency window where the 13.56 MHz criterion holds
ff = np.linspace(12e6, 15e6, 30001)
ok = ff[ratio(ff) < 0.5 * Te / Vrf]
N["bwA"] = (ok.max() - ok.min()) / 1e3 if ok.size else 0.0      # kHz
N["bwArel"] = 100 * (ok.max() - ok.min()) / f1 if ok.size else 0.0  # percent
for a, Te_app, Vf, Vp, ne_app in rows:
    key = {0: "Zero", 1: "One", 3: "Three", 10: "Ten"}[a]
    N["TeApp" + key] = Te_app
    N["VfApp" + key] = Vf
    N["VpApp" + key] = Vp
    N["neApp" + key] = 100 * (ne_app / ne_true - 1)

# sensitivity to density (lower density -> larger sheath impedances)
def ratio_at_density(n, f):
    global ne, lamD, R_tip, C_tip, s_sh
    saved = (ne, lamD, R_tip, C_tip, s_sh)
    ne = n
    lamD = np.sqrt(eps0 * Te / (ne * e))
    s_sh = 5 * lamD
    R_tip = Te / (0.61 * ne * e * uB * A_tip)
    C_tip = 2 * np.pi * eps0 * Lp / np.log((rp + s_sh) / rp)
    r = ratio(f)
    ne, lamD, R_tip, C_tip, s_sh = saved
    return r

for n, key in ((3e16, "Three"), (1e16, "One")):
    N["rDens" + key] = ratio_at_density(n, f1)
    N["VshDens" + key] = ratio_at_density(n, f1) * Vrf

with open("numbers.tex", "w") as fh:
    fh.write("%% generated by compute.py - do not edit\n")
    for k, v in N.items():
        fmt = "%.2f" if abs(v) < 10 else "%.0f"
        if abs(v) < 0.1:
            fmt = "%.3f"
        if k.startswith(("VpApp", "VfApp")):
            fmt = "%.1f"
            v = 0.0 if abs(v) < 0.05 else v
        fh.write("\\newcommand{\\n%s}{%s}\n" % (k, fmt % v))
for k, v in N.items():
    print(f"{k:12s} {v:10.4g}")
