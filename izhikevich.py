"""Izhikevich single-neuron model: regular spiking, fast spiking, chattering.

Izhikevich EM (2003), "Simple Model of Spiking Neurons", IEEE Trans. Neural
Networks 14(6):1569-1572.

    dv/dt = 0.04 v^2 + 5 v + 140 - u + I        v: membrane potential (mV)
    du/dt = a (b v - u)                         u: recovery variable
    if v >= 30 mV:  v <- c,  u <- u + d         time in ms

I is the paper's dimensionless input, NOT uA/cm^2 as in hh.py, so the currents
of the two models must not be compared directly.

Run:  python izhikevich.py    (prints sanity checks, writes figures/izhikevich.png)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

V_PEAK = 30.0  # mV, spike cutoff in the paper

# PROVISIONAL until compared with the values Manya is going to paste.
# The paper's text states c and d for RS and CH, and a for FS. The rest are its
# typical values (a = 0.02, b = 0.2, c = -65, d = 2), as commonly tabulated.
PARAMS = {
    "Regular spiking (RS)": dict(a=0.02, b=0.2, c=-65.0, d=8.0),
    "Fast spiking (FS)":    dict(a=0.1,  b=0.2, c=-65.0, d=2.0),
    "Chattering (CH)":      dict(a=0.02, b=0.2, c=-50.0, d=2.0),
}


def step_current(t, amplitude=10.0, onset=50.0):
    """Return a current that is 0 before `onset` (ms) and `amplitude` after it.

    Why: the quiet lead-in shows the resting state, and a step of I = 10 is the
    input the paper uses for these firing patterns (its Fig. 2).
    """
    return np.where(t >= onset, amplitude, 0.0)


def simulate_izhikevich(a, b, c, d, amplitude=10.0, onset=50.0,
                        t_max=500.0, dt=0.01):
    """Integrate one neuron with forward Euler; return (t, v, u, spike_times).

    Why Euler with dt = 0.01 ms: it matches the scheme and step in hh.py. The
    paper's own network code uses coarser steps (0.5 ms for v) for speed, which
    shifts spike times. Starts at v = -70, u = b*v, the resting point for
    b = 0.2, so nothing moves until the step arrives. At a spike the stored
    v is set to V_PEAK, because the raw overshoot depends only on dt.
    """
    t = np.arange(int(round(t_max / dt)) + 1) * dt
    current = step_current(t, amplitude, onset)
    v = np.empty_like(t)
    u = np.empty_like(t)
    v[0], u[0] = -70.0, b * -70.0
    spikes = []
    vk, uk = v[0], u[0]
    for k in range(len(t) - 1):
        dv = 0.04 * vk * vk + 5.0 * vk + 140.0 - uk + current[k]
        du = a * (b * vk - uk)
        vk, uk = vk + dt * dv, uk + dt * du
        if vk >= V_PEAK:
            spikes.append(t[k + 1])
            v[k + 1], u[k + 1] = V_PEAK, uk
            vk, uk = c, uk + d          # the next step starts from the reset
        else:
            v[k + 1], u[k + 1] = vk, uk
    return t, v, u, np.array(spikes)


def count_bursts(spikes, gap=15.0):
    """Split spikes into groups separated by more than `gap` ms; return sizes.

    Why: chattering is defined by its bursts, so a mean rate cannot confirm it.
    A 15 ms gap lies between the within-burst and between-burst intervals here.
    """
    if len(spikes) == 0:
        return []
    return [len(g) for g in np.split(spikes, np.where(np.diff(spikes) > gap)[0] + 1)]


def run_sanity_checks(results):
    """Print a PASS/FAIL line for each expected behaviour; return True if all pass.

    Why: each check tests what defines that cell type, or a basic property of
    the numerics, so a wrong parameter or a broken reset would show up here.
    """
    checks = []

    for name, p in PARAMS.items():
        _, v, _, s = simulate_izhikevich(**p, amplitude=0.0)
        checks.append((f"{name}: silent at rest with I = 0",
                       len(s) == 0 and np.ptp(v) < 1e-6,
                       f"{len(s)} spikes, v = {v[-1]:.2f} mV"))
    for name, (_, v, _, s) in results.items():
        checks.append((f"{name}: finite, no spike before the step",
                       bool(np.isfinite(v).all() and len(s) and s[0] > 50.0),
                       f"first spike at {s[0]:.2f} ms"))

    rs, fs, ch = (r[3] for r in results.values())
    isi_rs, isi_fs, isi_ch = np.diff(rs), np.diff(fs), np.diff(ch)
    checks.append(("RS adapts: last interval longer than first",
                   isi_rs[-1] > 1.2 * isi_rs[0],
                   f"{isi_rs[0]:.1f} -> {isi_rs[-1]:.1f} ms"))
    checks.append(("FS fires faster than RS", len(fs) > 2 * len(rs),
                   f"{len(fs)} vs {len(rs)} spikes in 450 ms"))
    checks.append(("FS settles to steady intervals (last 5 within 2%)",
                   np.ptp(isi_fs[-5:]) < 0.02 * isi_fs[-5:].mean(),
                   f"{isi_fs[-5:].min():.2f} to {isi_fs[-5:].max():.2f} ms"))
    sizes = count_bursts(ch)
    checks.append(("CH fires bursts of 2+ spikes",
                   len(sizes) >= 3 and min(sizes[:-1]) >= 2,
                   f"burst sizes {sizes}"))
    checks.append(("CH intervals are clearly of two kinds",
                   isi_ch.max() > 3 * isi_ch.min(),
                   f"{isi_ch.min():.1f} ms within, up to {isi_ch.max():.1f} ms between"))

    for name, p in PARAMS.items():
        coarse = results[name][3]
        fine = simulate_izhikevich(**p, dt=0.005)[3]
        same = len(fine) == len(coarse)
        shift = np.abs(fine - coarse).max() if same else np.nan
        checks.append((f"{name}: same spike count at half the step", same,
                       f"{len(coarse)} vs {len(fine)}, largest time shift {shift:.2f} ms"))

    for label, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}: {detail}")
    print(f"{sum(bool(c[1]) for c in checks)} of {len(checks)} checks passed")
    return all(c[1] for c in checks)


def plot_results(results, path):
    """Draw one voltage panel per cell type on shared axes and save it to `path`.

    Why: shared axes let the firing patterns be compared by eye, and the
    parameters in each title show exactly what produced each trace.
    """
    fig, axes = plt.subplots(len(results), 1, figsize=(9, 7), sharex=True, sharey=True)
    for ax, (name, (t, v, _, _)) in zip(axes, results.items()):
        p = PARAMS[name]
        ax.plot(t, v, color="#257de0", lw=1.2)
        ax.axvline(50, color="#999999", lw=0.8, ls="--")
        ax.set_title(f"{name}   a={p['a']}, b={p['b']}, c={p['c']:g}, d={p['d']:g}",
                     loc="left", fontsize=10, color="#191919")
        ax.set_ylabel("v (mV)")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("time (ms); dashed line: input steps from I = 0 to I = 10")
    axes[-1].set_xlim(0, 500)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    """Simulate all three cell types, check them, and save the figure.

    Why: one command reproduces both the figure and the evidence for it.
    """
    results = {name: simulate_izhikevich(**p) for name, p in PARAMS.items()}
    ok = run_sanity_checks(results)
    out = Path(__file__).parent / "figures" / "izhikevich.png"
    out.parent.mkdir(exist_ok=True)
    plot_results(results, out)
    print(f"Saved figures/{out.name}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
