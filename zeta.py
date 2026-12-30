"""Zeta converter: 9-18 V in, 12 V / 24 W out, 100 kHz.
Switched simulation (CCM + DCM) with a digital PI voltage loop
plus input-voltage feedforward, D0 = Vref / (Vref + Vin).

State x = [iL1, iL2, vC1, vCo]
  ON   (switch closed): L1 sees Vin, L2 sees Vin + vC1 - vo
  OFF  (diode conducts): L1 sees -vC1, L2 sees -vo
  IDLE (DCM only): diode current iL1+iL2 has reached 0, both are off
Run:  python zeta.py      -> prints results, writes results.json and PNGs
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FS = 100e3; T = 1 / FS
VREF, POUT = 12.0, 24.0
RFULL = VREF**2 / POUT                    # 6 ohm
L1 = L2 = 47e-6
C1, CO = 22e-6, 220e-6
REAL = dict(rL=0.03, ron=0.02, vd=0.4)    # inductor DCR, MOSFET Rds(on), Schottky drop
IDEAL = dict(rL=0.0, ron=0.0, vd=0.0)
KP, KI = 0.002, 6.0                       # duty per volt, duty per volt-second
DMIN, DMAX = 0.02, 0.75


def matrices(mode, vin, R, p):
    """dx/dt = A x + b for each switching interval."""
    rL, ron, vd = p["rL"], p["ron"], p["vd"]
    A = np.zeros((4, 4)); b = np.zeros(4)
    A[3] = [0, 1 / CO, 0, -1 / (R * CO)]
    if mode == "on":                      # switch carries iL1 + iL2
        A[0] = [-(rL + ron) / L1, -ron / L1, 0, 0];           b[0] = vin / L1
        A[1] = [-ron / L2, -(rL + ron) / L2, 1 / L2, -1 / L2]; b[1] = vin / L2
        A[2] = [0, -1 / C1, 0, 0]
    elif mode == "off":
        A[0] = [-rL / L1, 0, -1 / L1, 0];  b[0] = -vd / L1
        A[1] = [0, -rL / L2, 0, -1 / L2];  b[1] = -vd / L2
        A[2] = [1 / C1, 0, 0, 0]
    else:                                 # idle: iL1 = -iL2, inductors in series
        s = L1 + L2
        A[0] = [-rL / s, rL / s, -1 / s, 1 / s]
        A[1] = -A[0]
        A[2] = [0, -1 / C1, 0, 0]
    return A, b


def step(A, b, x, h):
    """4th-order Taylor step (same as RK4 for a linear circuit)."""
    k = A @ x + b; out = x + h * k; c = h
    for n in (2, 3, 4):
        k = A @ k; c *= h / n; out = out + c * k
    return out


def one_period(x, d, vin, R, p, n=20, log=None, t0=0.0):
    """Advance one switching period. Returns state, input energy, DCM flag."""
    ein = 0.0; t = t0; dcm = False
    A, b = matrices("on", vin, R, p); h = d * T / n
    for _ in range(n):
        y = step(A, b, x, h)
        ein += vin * h * (x[0] + x[1] + y[0] + y[1]) / 2
        x = y; t += h
        if log is not None: log.append((t, *x))
    A, b = matrices("off", vin, R, p); h = (1 - d) * T / n
    for _ in range(n):
        if not dcm:
            y = step(A, b, x, h); s0, s1 = x[0] + x[1], y[0] + y[1]
            if s1 < 0:                    # diode current hits zero inside this step
                f = s0 / (s0 - s1); y = step(A, b, x, f * h)
                m = (y[0] - y[1]) / 2; y[0], y[1] = m, -m
                A, b = matrices("idle", vin, R, p); dcm = True
                y = step(A, b, y, (1 - f) * h)
        else:
            y = step(A, b, x, h)
        x = y; t += h
        if log is not None: log.append((t, *x))
    return x, ein, dcm


def open_loop(d, vin, R, p, periods=6000):
    x = np.array([0, 0, VREF, VREF], float)
    for _ in range(periods):
        x, _, _ = one_period(x, d, vin, R, p)
    log = []; e = 0.0; vo2 = 0.0; N = 50
    for k in range(N):
        x, ein, dcm = one_period(x, d, vin, R, p, log=log, t0=k * T); e += ein
    w = np.array(log); per = w[-40:]
    dt = np.diff(np.r_[(N - 1) * T, per[:, 0]])
    vo = (per[:, 4] * dt).sum() / T
    return dict(vo=vo, ripple=np.ptp(per[:, 4]), eff=(vo**2 / R) / (e / (N * T)), dcm=dcm, w=per)


def closed_loop(vin_f, R_f, t_end, p=REAL, feedforward=True):
    """PI samples vo once per period; soft start ramps the reference in 5 ms."""
    x = np.zeros(4); integ = 0.0; out = []
    for k in range(int(round(t_end / T))):
        t = k * T
        ref = VREF * min(1.0, t / 5e-3)
        e = ref - x[3]
        vin = vin_f(t)
        ff = ref / (ref + vin) if feedforward else 0.0   # ideal CCM duty for this input
        u = ff + KP * e + integ + KI * T * e
        d = min(max(u, DMIN), DMAX)
        if d == u: integ += KI * T * e    # anti-windup
        x, _, _ = one_period(x, d, vin, R_f(t), p, n=8)
        out.append((t + T, x[3], d))
    return np.array(out)


def margins(vin, R, p=REAL):
    """Loop gain from the averaged small-signal model, with 1.5 T digital delay."""
    A1, b1 = matrices("on", vin, R, p); A2, b2 = matrices("off", vin, R, p)
    lo, hi = 0.05, 0.9                    # duty that gives 12 V
    for _ in range(60):
        d = (lo + hi) / 2
        X = -np.linalg.solve(d * A1 + (1 - d) * A2, d * b1 + (1 - d) * b2)
        lo, hi = (d, hi) if X[3] < VREF else (lo, d)
    A = d * A1 + (1 - d) * A2; B = (A1 - A2) @ X + b1 - b2
    f = np.logspace(0, np.log10(FS / 2), 40000); s = 2j * np.pi * f
    G = np.linalg.solve(s[:, None, None] * np.eye(4) - A, np.tile(B[:, None], (len(f), 1, 1)).astype(complex))[:, 3, 0]
    L = G * (KP + KI / s) * np.exp(-1.5 * s * T)
    mag, ph = np.abs(L), np.degrees(np.unwrap(np.angle(L)))
    c = np.where((mag[:-1] >= 1) & (mag[1:] < 1))[0]
    g = np.where((ph[:-1] > -180) & (ph[1:] <= -180))[0]
    pole = np.linalg.eigvals(A).real.max()
    return dict(duty=d, fc=f[c[-1]], pm=min(180 + ph[c]), gm_db=-20 * np.log10(mag[g].max()), ncross=len(c), ol_pole=pole)


def settle(t, v, t0, band=0.01):
    bad = np.where((t > t0) & (np.abs(v - VREF) > band * VREF))[0]
    return 0.0 if len(bad) == 0 else t[bad[-1]] - t0


if __name__ == "__main__":
    res = {}
    # 1. gain against theory, ideal parts
    print("CCM gain check, ideal parts (theory D/(1-D))")
    err = []
    for d in (0.3, 0.4, 0.5, 0.57):
        r = open_loop(d, 12.0, RFULL, IDEAL); th = d / (1 - d); err.append(abs(r["vo"] / 12 / th - 1))
        print(f"  D={d:.2f} sim {r['vo']/12:.4f} theory {th:.4f} dcm={r['dcm']}"); assert not r["dcm"]
    res["ccm_gain_err_pct"] = 100 * max(err)
    Rl = 120.0; Le = L1 * L2 / (L1 + L2); K = 2 * Le / (Rl * T)
    print(f"DCM gain check, R={Rl:.0f} ohm (theory D/sqrt(K), K={K:.4f}, Kcrit=(1-D)^2)")
    err = []
    for d in (0.2, 0.3, 0.4):
        r = open_loop(d, 12.0, Rl, IDEAL, 12000); th = d / np.sqrt(K); err.append(abs(r["vo"] / 12 / th - 1))
        print(f"  D={d:.2f} sim {r['vo']/12:.4f} theory {th:.4f} dcm={r['dcm']}"); assert r["dcm"]
    res["dcm_gain_err_pct"] = 100 * max(err)
    # 2. loop margins at every corner
    print("PI loop margins")
    ms = []
    for v in (9, 12, 18):
        for R in (RFULL, 2 * RFULL):
            m = margins(v, R); ms.append(m)
            print(f"  Vin={v:2d} R={R:4.0f}  D={m['duty']:.3f} fc={m['fc']:.0f} Hz PM={m['pm']:.1f} deg GM={m['gm_db']:.1f} dB crossings={m['ncross']} pole={m['ol_pole']:.0f}")
    res["pm_min"] = min(m["pm"] for m in ms); res["gm_min_db"] = min(m["gm_db"] for m in ms)
    # 3. full-load operating points with losses
    print("Full load, with conduction losses")
    effs = {}
    for v in (9, 12, 18):
        r = open_loop(margins(v, RFULL)["duty"], v, RFULL, REAL); effs[v] = 100 * r["eff"]
        print(f"  Vin={v:2d} vo={r['vo']:.3f} ripple={1e3*r['ripple']:.1f} mVpp eff={effs[v]:.1f}%")
    res["eff_conduction_only_pct"] = effs
    # 4. closed loop: start-up, line steps 12->9->18 V, load step 50->100 %
    vin_f = lambda t: 12.0 if t < .03 else (9.0 if t < .06 else 18.0)
    R_f = lambda t: RFULL if t < .09 else (2 * RFULL if t < .12 else RFULL)
    t0, v0, _ = closed_loop(vin_f, R_f, 0.09, feedforward=False).T
    res["peak_dev_PI_only_9to18_V"] = np.abs(v0[t0 > .06] - VREF).max()
    print("  PI only, line 9->18 V: peak dev %.2f V (why feedforward is needed)" % res["peak_dev_PI_only_9to18_V"])
    o = closed_loop(vin_f, R_f, 0.15); t, v, d = o.T
    ev = {}
    for name, a, b in (("line 12->9 V", .03, .06), ("line 9->18 V", .06, .09), ("load 100->50 %", .09, .12), ("load 50->100 %", .12, .15)):
        m = (t > a) & (t <= b); dev = np.abs(v[m] - VREF).max()
        ev[name] = dict(peak_dev_V=dev, settle_ms=1e3 * settle(t[m], v[m], a), final_V=v[m][-100:].mean())
        print(f"  {name:15s} peak dev {dev:.2f} V, 1% settling {ev[name]['settle_ms']:.1f} ms, final {ev[name]['final_V']:.3f} V")
    res["events"] = ev; res["startup_overshoot_V"] = v[t < .03].max() - VREF
    print("start-up overshoot %.2f V" % res["startup_overshoot_V"])
    json.dump(res, open("results.json", "w"), indent=1, default=float)

    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(8, 5))
    ax[0].plot(1e3 * t, v); ax[0].set_ylabel("Output voltage (V)"); ax[0].grid(alpha=.3)
    ax[1].plot(1e3 * t, d); ax[1].set_ylabel("Duty ratio"); ax[1].set_xlabel("Time (ms)"); ax[1].grid(alpha=.3)
    ax[0].set_title("Input 12 V, 9 V at 30 ms, 18 V at 60 ms; half load from 90 to 120 ms")
    fig.tight_layout(); fig.savefig("closed_loop.png", dpi=150)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for a, (dd, R, n) in zip(ax, ((.5, RFULL, "CCM, 6 ohm load"), (.3, 120., "DCM, 120 ohm load"))):
        w = open_loop(dd, 12., R, IDEAL)["w"]; tt = 1e6 * (w[:, 0] - w[0, 0])
        a.plot(tt, w[:, 1], label="iL1"); a.plot(tt, w[:, 2], label="iL2"); a.plot(tt, w[:, 1] + w[:, 2], "--", label="iL1 + iL2")
        a.set_title(n); a.set_xlabel("Time (µs)"); a.set_ylabel("Current (A)"); a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig("ccm_dcm.png", dpi=150)
