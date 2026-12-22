"""Fourth-order Runge-Kutta (RK4) integrator, compared with the Euler in hh.py.

Both methods simulate the same neuron under a constant 10 uA/cm^2 current, and
the first spike is compared with the RK4 result at dt = 0.001 ms.

At dt = 0.1 ms both methods blow up near the spike peak. The open channels make
the membrane time constant there about 0.03 ms, too short for that step. No
spike peak exists for those runs, so it is reported as nan and not plotted.

Run:  python rk4_vs_euler.py    (prints sanity checks, writes figures/rk4_vs_euler.png)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import hh

DTS = [0.001, 0.005, 0.01, 0.05, 0.1]  # ms
I_CONST = 10.0   # uA/cm^2, strong enough to fire from rest
T_COMPARE = 10.0  # ms, long enough to contain the whole first spike
# Largest stable (dt / time constant) for a decaying exponential, from theory.
STABILITY_LIMIT = {"Euler": 2.0, "RK4": 2.785}


def constant_current(amplitude):
    """Return I_func for a current that is on, unchanging, from t = 0.

    Why constant: a pulse edge is a jump, and RK4 loses its fourth-order
    accuracy on any step containing one. That would measure the stimulus, not
    the integrator.
    """
    return lambda t: amplitude


def simulate_rk4(I_func, T=50.0, dt=0.01):
    """Simulate the neuron with RK4; same arguments and returns as hh.simulate.

    Each step samples the slope at the start, twice in the middle and at the
    end, then averages them. Euler assumes the starting slope holds for the
    whole step, which is worst during the upstroke, when V changes fastest.
    RK4 costs four slope evaluations per step instead of one. The equations
    and constants come from hh.py, so only the integration method differs.
    """
    steps = int(round(T / dt))
    t = np.arange(steps + 1) * dt
    state = np.empty((4, steps + 1) + np.shape(I_func(0.0)))
    state[0, 0] = hh.V_REST
    for i, gate in enumerate(hh.steady_state_gates(hh.V_REST), start=1):
        state[i, 0] = gate

    def slope(y, time):
        """Return d(V, m, h, n)/dt as one array, so the stages can be summed."""
        return np.array(hh.derivatives(*y, I_func(time)))

    for k in range(steps):
        y, now = state[:, k], t[k]
        k1 = slope(y, now)
        k2 = slope(y + 0.5 * dt * k1, now + 0.5 * dt)
        k3 = slope(y + 0.5 * dt * k2, now + 0.5 * dt)
        k4 = slope(y + dt * k3, now + dt)
        state[:, k + 1] = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return (t, *state)


def diverged(V):
    """Return True if V left the range the ion channels can physically produce.

    With this current V cannot go far outside E_K to E_Na (-77 to +50 mV), so
    a value beyond +/-100 mV, or nan, means that the integration failed.
    """
    return not bool(np.all(np.abs(V) < 100.0))


def peak_conductance():
    """Return the largest total membrane conductance during the spike (mS/cm^2).

    Why: C divided by this is the shortest membrane time constant, and it sets
    how large dt can be before an explicit method becomes unstable.
    """
    _, _, m, h, n = simulate_rk4(constant_current(I_CONST), T_COMPARE, 0.01)
    return float((hh.G_NA * m**3 * h + hh.G_K * n**4 + hh.G_L).max())


def first_spike(result, amplitude=I_CONST):
    """Return (time of the upward 0 mV crossing, peak voltage) of spike one.

    The peak is nan if the run diverged. The crossing comes before the blow-up,
    so it is still usable.

    Why interpolate: with dt = 0.1 ms the true crossing and peak fall between
    samples, and that rounding would hide RK4's real error. A cubic is fitted
    through V and dV/dt at both ends of the step (cubic Hermite), and then
    solved for the crossing and for the maximum.
    """
    t, V, m, h, n = result
    dt = t[1] - t[0]
    slopes = hh.derivatives(V, m, h, n, amplitude)[0]

    def cubic(k):
        """Return the Hermite cubic for step k, in s from 0 (start) to 1 (end)."""
        v0, v1, d0, d1 = V[k], V[k + 1], dt * slopes[k], dt * slopes[k + 1]
        return np.poly1d([2*v0 - 2*v1 + d0 + d1, -3*v0 + 3*v1 - 2*d0 - d1, d0, v0])

    def root_in_step(poly):
        """Return the root of `poly` that lies inside the step."""
        real = [r.real for r in poly.roots
                if abs(r.imag) < 1e-9 and -1e-9 <= r.real <= 1 + 1e-9]
        return real[0]

    k = np.flatnonzero((V[:-1] < 0) & (V[1:] >= 0))[0]
    crossing = t[k] + dt * root_in_step(cubic(k))
    if diverged(V):
        return crossing, np.nan
    p = k + np.flatnonzero((slopes[k:-1] > 0) & (slopes[k + 1:] <= 0))[0]
    peak = cubic(p)(root_in_step(cubic(p).deriv()))
    return crossing, float(peak)


def compare_methods():
    """Return {method: array of (dt, peak, time)} for every dt, both methods.

    Why: this table holds everything the checks and the figure need, so each
    simulation runs only once.
    """
    current = constant_current(I_CONST)
    table = {}
    for name, integrate in (("Euler", hh.simulate), ("RK4", simulate_rk4)):
        rows = []
        for dt in DTS:
            # Overflow warnings are expected from the runs that diverge.
            with np.errstate(over="ignore", invalid="ignore"):
                crossing, peak = first_spike(integrate(current, T_COMPARE, dt))
            rows.append((dt, peak, crossing))
        table[name] = np.array(rows)
    return table


def errors(table):
    """Return {method: (peak error, time error)}, absolute, against the reference.

    The reference is RK4 at dt = 0.001 ms, so RK4's own error there is zero by
    definition.
    """
    _, ref_peak, ref_time = table["RK4"][0]
    return {name: (np.abs(rows[:, 1] - ref_peak), np.abs(rows[:, 2] - ref_time))
            for name, rows in table.items()}


def run_sanity_checks(table):
    """Print the comparison table and PASS/FAIL checks; return True if all pass.

    Why the order checks: theory says that a 10 times larger dt gives about 10
    times the error with Euler and 10^4 times with RK4. Matching that is strong
    evidence that both are coded correctly.
    """
    err = errors(table)
    print("method  dt(ms)   peak(mV)    time(ms)   |peak err|  |time err|")
    for name, rows in table.items():
        for (dt, peak, time), pe, te in zip(rows, *err[name]):
            print(f"{name:<6}  {dt:<6g} {peak:10.5f} {time:10.6f}   {pe:9.2e}   {te:9.2e}")

    checks = []
    dts = np.array(DTS)
    # Fit RK4 at the coarse steps only: at small dt its error nears rounding level.
    for name, expected, use in (("Euler", 1, dts <= 0.01), ("RK4", 4, dts >= 0.01)):
        order = np.polyfit(np.log(dts[use]), np.log(err[name][1][use]), 1)[0]
        checks.append((f"{name} spike time error scales as dt^{expected}",
                       abs(order - expected) < 0.35, f"fitted order {order:.2f}"))
    stable = np.isfinite(err["RK4"][0]) & np.isfinite(err["Euler"][0]) & (dts > 0.001)
    checks.append(("RK4 beats Euler: spike time at every dt, peak where both are stable",
                   bool((err["RK4"][1][1:] < err["Euler"][1][1:]).all()
                        and (err["RK4"][0][stable] < err["Euler"][0][stable]).all()),
                   f"peak compared at dt = {', '.join(f'{d:g}' for d in dts[stable])}"))
    g = peak_conductance()
    for name, limit in STABILITY_LIMIT.items():
        dt_max = limit * hh.C / g
        failed = np.isnan(table[name][:, 1])
        checks.append((f"{name} diverges only where dt exceeds the stability limit",
                       bool((failed == (dts > dt_max)).all()),
                       f"limit about {dt_max:.3f} ms (membrane time constant "
                       f"{hh.C / g:.3f} ms); diverged at dt = "
                       f"{', '.join(f'{d:g}' for d in dts[failed]) or 'none'}"))
    fine = err["Euler"]
    checks.append(("Euler converges to the RK4 reference",
                   fine[0][0] < 0.05 and fine[1][0] < 0.01,
                   f"at dt = 0.001: {fine[0][0]:.4f} mV, {fine[1][0]:.5f} ms"))
    _, V, m, h, n = simulate_rk4(constant_current(0.0), 50.0, 0.1)
    drift = np.abs(V - hh.V_REST).max()
    checks.append(("RK4 stays at rest with zero input (dt = 0.1)", drift < 1.0,
                   f"largest deviation {drift:.4f} mV"))
    gates = np.array(simulate_rk4(constant_current(I_CONST), 50.0, 0.05)[2:])
    checks.append(("RK4 gates stay between 0 and 1 (dt = 0.05)",
                   bool(((gates >= 0) & (gates <= 1)).all()),
                   f"{gates.min():.4f} to {gates.max():.4f}"))

    for label, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}: {detail}")
    print(f"{sum(bool(c[1]) for c in checks)} of {len(checks)} checks passed")
    return all(c[1] for c in checks)


def plot_comparison(table, path):
    """Plot spike peak, peak error and spike time error against dt.

    Why log axes for the errors: a power law becomes a straight line there, so
    the slope shows the order of each method. RK4 at dt = 0.001 ms is left out
    of the error panels because its error is zero by definition.
    """
    err = errors(table)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for name, color, marker in (("Euler", "#f47230", "o"), ("RK4", "#257de0", "s")):
        style = dict(color=color, marker=marker, ms=7, lw=1.8, label=name)
        first = 1 if name == "RK4" else 0
        axes[0].plot(DTS, table[name][:, 1], **style)
        axes[1].plot(DTS[first:], err[name][0][first:], **style)
        axes[2].plot(DTS[first:], err[name][1][first:], **style)
    for ax in axes[:2]:
        ax.text(0.97, 0.5, "dt = 0.1:\nboth methods\ndiverge, no peak", color="#666666",
                fontsize=8, ha="right", va="center", transform=ax.transAxes)
        ax.set_xlim(0.0008, 0.13)
    axes[2].text(0.97, 0.13, "dt = 0.1: crossing\nmeasured before\nthe run diverges",
                 color="#666666", fontsize=8, ha="right", va="center",
                 transform=axes[2].transAxes)
    for ax, title in zip(axes, ("Spike peak (mV)", "Absolute error in spike peak (mV)",
                                "Absolute error in spike time (ms)")):
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xscale("log")
        ax.set_xticks(DTS, [f"{d:g}" for d in DTS])
        ax.minorticks_off()
        ax.set_xlabel("dt (ms)")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_yscale("log")
    axes[2].set_yscale("log")
    axes[0].legend(frameon=False)
    axes[2].set_xlim(0.0008, 0.13)
    fig.suptitle(f"First spike under a constant {I_CONST:g} uA/cm^2, "
                 "errors against RK4 at dt = 0.001 ms", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    """Run the comparison, print its checks and save the figure."""
    table = compare_methods()
    ok = run_sanity_checks(table)
    out = Path(__file__).parent / "figures" / "rk4_vs_euler.png"
    out.parent.mkdir(exist_ok=True)
    plot_comparison(table, out)
    print(f"Saved figures/{out.name}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
