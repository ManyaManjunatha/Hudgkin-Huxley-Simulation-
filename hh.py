"""Hodgkin-Huxley model of a single patch of squid-axon membrane.

Units: mV, ms, mS/cm^2, uF/cm^2, uA/cm^2. Rest is near -65 mV.

    C dV/dt = I_ext - g_Na m^3 h (V - E_Na) - g_K n^4 (V - E_K) - g_L (V - E_L)
    dx/dt   = alpha_x(V) (1 - x) - beta_x(V) x          for x in m, h, n

Run:  python hh.py    (prints sanity checks, writes figures/hh_demo.png)
"""
from pathlib import Path

import numpy as np

C = 1.0        # membrane capacitance, uF/cm^2
G_NA = 120.0   # maximal sodium conductance, mS/cm^2
G_K = 36.0     # maximal potassium conductance, mS/cm^2
G_L = 0.3      # leak conductance, mS/cm^2
E_NA = 50.0    # sodium reversal potential, mV
E_K = -77.0    # potassium reversal potential, mV
E_L = -54.4    # leak reversal potential, mV
V_REST = -65.0  # initial membrane potential, mV


def x_over_1_minus_exp(x):
    """Return x / (1 - exp(-x)), using its limit where x is 0.

    The opening rates of the n and m gates share this shape. The expression is
    0/0 at V = -55 (n) and V = -40 (m), voltages every spike passes through,
    but the real opening rate is smooth there. Close to 0 the series 1 + x/2
    is used instead, which is accurate to better than 1e-13 for |x| < 1e-6.
    """
    x = np.asarray(x, dtype=float)
    near_zero = np.abs(x) < 1e-6
    safe = np.where(near_zero, 1.0, x)
    return np.where(near_zero, 1.0 + x / 2.0, safe / -np.expm1(-safe))


def alpha_n(V):
    """Opening rate (1/ms) of the potassium activation gate n.

    It rises slowly with depolarisation, which delays the potassium current
    that repolarises the membrane after a spike.
    """
    return 0.1 * x_over_1_minus_exp((V + 55.0) / 10.0)


def beta_n(V):
    """Closing rate (1/ms) of the potassium activation gate n.

    It depends only weakly on voltage, so potassium channels close slowly after
    a spike and cause the undershoot.
    """
    return 0.125 * np.exp(-(V + 65.0) / 80.0)


def alpha_m(V):
    """Opening rate (1/ms) of the sodium activation gate m.

    It is the fastest rate in the model. Depolarisation opens sodium channels,
    which depolarises the membrane further: this feedback is the upstroke.
    """
    return x_over_1_minus_exp((V + 40.0) / 10.0)


def beta_m(V):
    """Closing rate (1/ms) of the sodium activation gate m.

    It is high at rest, which keeps sodium channels shut until a stimulus
    arrives.
    """
    return 4.0 * np.exp(-(V + 65.0) / 18.0)


def alpha_h(V):
    """Recovery rate (1/ms) of the sodium inactivation gate h.

    It is appreciable only near or below rest, so sodium channels need time at
    a negative voltage before they can fire again (the refractory period).
    """
    return 0.07 * np.exp(-(V + 65.0) / 20.0)


def beta_h(V):
    """Inactivation rate (1/ms) of the sodium inactivation gate h.

    It switches on with depolarisation, blocking sodium channels shortly after
    they open and so helping to end the spike.
    """
    return 1.0 / (1.0 + np.exp(-(V + 35.0) / 10.0))


def steady_state_gates(V):
    """Return (m, h, n) after the membrane has been held at V for a long time.

    Each gate settles at alpha / (alpha + beta), where opening balances
    closing. Starting here means the neuron begins at rest, not mid-transient.
    """
    return tuple(a(V) / (a(V) + b(V))
                 for a, b in ((alpha_m, beta_m), (alpha_h, beta_h), (alpha_n, beta_n)))


def ionic_currents(V, m, h, n):
    """Return (I_Na, I_K, I_L), the currents through the channels (uA/cm^2).

    Sodium needs three m gates open and h not inactivated, potassium needs four
    n gates open, and the leak is always open. Positive means outward, so the
    sodium current that drives the upstroke is negative.
    """
    return (G_NA * m**3 * h * (V - E_NA),
            G_K * n**4 * (V - E_K),
            G_L * (V - E_L))


def derivatives(V, m, h, n, I_ext):
    """Return (dV/dt, dm/dt, dh/dt, dn/dt) at one instant.

    The current left over after the ionic currents charges the membrane
    capacitance, and each gate relaxes towards its value for the present
    voltage. It is separate from the integrator so other methods can reuse it.
    """
    i_na, i_k, i_l = ionic_currents(V, m, h, n)
    return ((I_ext - i_na - i_k - i_l) / C,
            alpha_m(V) * (1.0 - m) - beta_m(V) * m,
            alpha_h(V) * (1.0 - h) - beta_h(V) * h,
            alpha_n(V) * (1.0 - n) - beta_n(V) * n)


def simulate(I_func, T=50.0, dt=0.01):
    """Simulate the neuron's response to an injected current (forward Euler).

    I_func(t) gives the injected current (uA/cm^2) at time t (ms), as from an
    electrode. The neuron starts at -65 mV with its gates at steady state.
    Returns arrays t, V, m, h, n.

    I_func may also return an array of N currents. That simulates N independent
    neurons at once, and V, m, h, n then have shape (time, N).
    """
    steps = int(round(T / dt))
    t = np.arange(steps + 1) * dt
    state = np.empty((4, steps + 1) + np.shape(I_func(0.0)))
    state[0, 0] = V_REST
    for i, gate in enumerate(steady_state_gates(V_REST), start=1):
        state[i, 0] = gate
    for k in range(steps):
        rates = derivatives(*state[:, k], I_func(t[k]))
        for i in range(4):
            state[i, k + 1] = state[i, k] + dt * rates[i]
    return (t, *state)


def pulse(amplitude, start=5.0, duration=1.0):
    """Return I_func for a brief current pulse, like a short electrode stimulus.

    A pulse shorter than the spike shows that the neuron, once past threshold,
    completes the spike by itself. The tiny offset stops rounding in t from
    moving the pulse edges by a step.
    """
    def current(t):
        """Injected current (uA/cm^2) at time t: `amplitude` during the pulse."""
        return amplitude * (start - 1e-9 <= t < start + duration - 1e-9)
    return current


def count_spikes(V, threshold=0.0):
    """Count spikes as upward crossings of `threshold` (mV) along the time axis.

    Only a full action potential overshoots 0 mV, so small subthreshold
    responses are not counted. Works for one neuron or for a (time, N) array.
    """
    return np.sum((V[:-1] < threshold) & (V[1:] >= threshold), axis=0)


def run_sanity_checks():
    """Print PASS/FAIL checks of rest, excitability and spike shape.

    Returns (all_passed, demo_amplitude). The demo pulse is twice the smallest
    whole-number amplitude that fires the neuron, because a spike right at
    threshold is late and slightly smaller.
    """
    checks = []
    limits = float(alpha_n(-55.0)), float(alpha_m(-40.0))
    near = float(alpha_n(-55.0 + 1e-4)), float(alpha_m(-40.0 + 1e-4))
    checks.append(("alpha_n(-55) and alpha_m(-40) are finite and continuous",
                   np.allclose(limits, (0.1, 1.0)) and np.allclose(limits, near, rtol=1e-4),
                   f"{limits[0]:.4f} and {limits[1]:.4f} per ms"))

    _, V, *_ = simulate(lambda t: 0.0)
    drift = np.abs(V - V_REST).max()
    checks.append(("zero input: V within 1 mV of -65 for 50 ms", drift < 1.0,
                   f"largest deviation {drift:.4f} mV, final V {V[-1]:.3f} mV"))

    amplitudes = np.arange(1.0, 31.0)
    counts = count_spikes(simulate(pulse(amplitudes))[1])
    firing = amplitudes[counts == 1]
    checks.append(("a 1 ms pulse can trigger exactly one spike", len(firing) > 0,
                   f"smallest whole amplitude {firing[0]:g} uA/cm^2"))
    amplitude = 2 * firing[0]

    t, V, m, h, n = simulate(pulse(amplitude))
    spikes = int(count_spikes(V))
    checks.append((f"demo pulse of {amplitude:g} uA/cm^2 gives one spike",
                   spikes == 1, f"{spikes} spike"))
    k = V.argmax()
    weakest = simulate(pulse(firing[0]))[1].max()
    checks.append(("spike peak is about +30 to +40 mV (2 mV tolerance)",
                   28 <= min(V[k], weakest) and max(V[k], weakest) <= 42,
                   f"{V[k]:+.2f} mV at t = {t[k]:.2f} ms; {weakest:+.2f} mV for the "
                   f"weakest firing pulse, {firing[0]:g} uA/cm^2"))
    low = k + V[k:].argmin()
    checks.append(("undershoot is below rest but above E_K", E_K < V[low] < V_REST,
                   f"{V[low]:.2f} mV, {V_REST - V[low]:.2f} mV below rest, at t = {t[low]:.2f} ms"))
    gates = np.array([m, h, n])
    checks.append(("gates stay between 0 and 1", bool(((gates >= 0) & (gates <= 1)).all()),
                   f"{gates.min():.4f} to {gates.max():.4f}"))

    for label, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}: {detail}")
    print(f"{sum(bool(c[1]) for c in checks)} of {len(checks)} checks passed")
    return all(c[1] for c in checks), amplitude


def plot_demo(amplitude, path):
    """Plot the spike above the gates that produce it, and save it to `path`.

    With a shared time axis you can read the sequence: m opens (upstroke), then
    h closes and n opens (downstroke), then n lingers (undershoot).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, V, m, h, n = simulate(pulse(amplitude))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    top.plot(t, V, color="#191919", lw=1.8)
    top.axvspan(5, 6, color="#d9d9d9", lw=0)
    top.axhline(V_REST, color="#999999", lw=0.8, ls="--")
    top.set_ylabel("V (mV)")
    top.set_title(f"Response to a 1 ms pulse of {amplitude:g} uA/cm^2 "
                  "(shaded; dashed line: -65 mV)", loc="left", fontsize=10)
    for x, label, color in ((m, "m: Na activation", "#257de0"),
                            (h, "h: Na inactivation", "#f47230"),
                            (n, "n: K activation", "#00b894")):
        bottom.plot(t, x, color=color, lw=1.8, label=label)
    bottom.set_ylabel("gate value (0 to 1)")
    bottom.set_xlabel("time (ms)")
    bottom.set_ylim(0, 1.02)
    bottom.set_xlim(0, 50)
    bottom.legend(frameon=False, loc="upper right")
    for ax in (top, bottom):
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    """Run the sanity checks, then save the single-spike demo figure."""
    ok, amplitude = run_sanity_checks()
    out = Path(__file__).parent / "figures" / "hh_demo.png"
    out.parent.mkdir(exist_ok=True)
    plot_demo(amplitude, out)
    print(f"Saved figures/{out.name}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
