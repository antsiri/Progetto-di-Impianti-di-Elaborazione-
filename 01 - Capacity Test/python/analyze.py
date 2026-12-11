"""
Analysis of the capacity test.

Reads results/requests.csv and results/monitor_rep<k>.csv, computes the
metrics of every load step (mean and std over the repetitions), the three
capacity indices and saves all figures in results/figures/ (and a copy in
Docs/figures/ for the report).

    knee capacity    = throughput where the power (X / R) is maximum
    usable capacity  = max throughput with mean response time <= RT_THRESHOLD_S
                       and no errors
    nominal capacity = max throughput reached
"""

import shutil

import matplotlib.pyplot as plt
import pandas as pd

import config as C

RT_THRESHOLD_S = 1.0          # response time accepted by the users (usable capacity)
FIG_DIR = C.RESULTS_DIR / "figures"
DOCS_FIG_DIR = C.BASE_DIR.parent.parent / "Docs" / "figures"
COLOR = (0.0, 0.2, 0.4)
ACCENT = "tab:red"

plt.style.use("seaborn-v0_8-whitegrid")


# --- Data loading -----------------------------------------------------------------

def load_steps():
    """Start time of every (repetition, load step), from the STEP marker rows."""
    df = pd.read_csv(C.RESULTS_DIR / "requests.csv")
    steps = df[df["status"] == "STEP"][["rep", "rate", "t_start"]]
    return steps.rename(columns={"t_start": "step_start"})


def load_requests(steps):
    """Real requests at steady state (warm-up removed), with an 'ok' flag."""
    df = pd.read_csv(C.RESULTS_DIR / "requests.csv")
    df = df[df["status"] != "STEP"].merge(steps, on=["rep", "rate"])
    df = df[df["t_start"] - df["step_start"] >= C.WARMUP_S].copy()
    df["status"] = pd.to_numeric(df["status"])
    df["ok"] = df["error"].isna() & (df["status"] == 200)
    return df


def load_monitor(steps):
    """Monitor samples taken during the measured part of each step."""
    frames = []
    for rep in sorted(steps["rep"].unique()):
        mon = pd.read_csv(C.RESULTS_DIR / f"monitor_rep{rep}.csv").sort_values("t")
        st = steps[steps["rep"] == rep].sort_values("step_start")
        # each sample belongs to the last step started before it
        m = pd.merge_asof(mon, st, left_on="t", right_on="step_start")
        since = m["t"] - m["step_start"]
        frames.append(m[(since >= C.WARMUP_S) & (since <= C.STEP_DURATION_S)])
    return pd.concat(frames)


# --- Metrics ------------------------------------------------------------------------

def step_metrics(df):
    """Metrics for every (repetition, load step) pair."""
    rows = []
    for (rep, rate), g in df.groupby(["rep", "rate"]):
        ok = g[g["ok"]]
        t_first = g["t_start"].min()
        # last completion = sent + response time
        t_last = (ok["t_start"] + ok["elapsed_ms"] / 1000).max()
        x = len(ok) / (t_last - t_first)
        rt = ok["elapsed_ms"].mean() / 1000
        rows.append({
            "rep": rep,
            "rate": rate,
            "offered": len(g) / (C.STEP_DURATION_S - C.WARMUP_S),
            "throughput": x,
            "rt_mean_s": rt,
            "rt_p90_s": ok["elapsed_ms"].quantile(0.9) / 1000,
            "error_pct": 100 * (1 - len(ok) / len(g)),
            "power": x / rt,
        })
    return pd.DataFrame(rows)


def summarize(per_rep):
    """Mean and standard deviation over the repetitions, per load step."""
    return per_rep.drop(columns="rep").groupby("rate").agg(["mean", "std"])


def jain(values):
    """Jain's fairness index: 1 = all values equal."""
    return values.sum() ** 2 / (len(values) * (values ** 2).sum())


def capacities(s):
    """The three capacity indices from the summary table."""
    m = s.xs("mean", axis=1, level=1)
    knee = m["power"].idxmax()
    usable_ok = m[(m["rt_mean_s"] <= RT_THRESHOLD_S) & (m["error_pct"] == 0)]
    usable = usable_ok["throughput"].idxmax()
    nominal = m["throughput"].idxmax()
    sizes = list(C.FILES.values())
    es = C.OVERHEAD_S + sum(sizes) / len(sizes) / C.BANDWIDTH_PER_WORKER
    return {
        "knee": (knee, m.loc[knee, "throughput"]),
        "usable": (usable, m.loc[usable, "throughput"]),
        "nominal": (nominal, m.loc[nominal, "throughput"]),
        "theoretical": C.WORKERS / es,
    }


# --- Figures ------------------------------------------------------------------------

def _errorbar(ax, s, col, label, **kw):
    ax.errorbar(s[("offered", "mean")], s[(col, "mean")], yerr=s[(col, "std")],
                marker="o", ms=4, capsize=3, label=label, **kw)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=200)
    plt.close(fig)


def plot_throughput(s, cap):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    lim = s[("offered", "mean")].max() * 1.05
    ax.plot([0, lim], [0, lim], "--", color="grey", lw=1, label="Ideale (X = λ)")
    ax.axhline(cap["theoretical"], color="grey", lw=1, ls=":",
               label=f"Capacità teorica ({cap['theoretical']:.0f} req/s)")
    _errorbar(ax, s, "throughput", "Throughput misurato", color=COLOR)
    for key, mk, txt in [("knee", "D", "Knee"), ("usable", "s", "Usable"),
                         ("nominal", "*", "Nominal")]:
        rate, x = cap[key]
        ax.plot(s.loc[rate, ("offered", "mean")], x, mk, ms=10, color=ACCENT,
                mfc="none", mew=1.8)
        ax.annotate(f"{txt}\n{x:.1f}", (s.loc[rate, ("offered", "mean")], x),
                    textcoords="offset points", xytext=(-10, 12), ha="center",
                    fontsize=8, color=ACCENT)
    ax.set_xlabel("Carico offerto λ (req/s)")
    ax.set_ylabel("Throughput X (req/s)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.legend(fontsize=8, loc="upper left")
    _save(fig, "cap_throughput.png")


def plot_response_time(s, cap):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    _errorbar(ax, s, "rt_mean_s", "Response time medio", color=COLOR)
    _errorbar(ax, s, "rt_p90_s", "90° percentile", color="tab:orange")
    ax.axhline(RT_THRESHOLD_S, color=ACCENT, ls="--", lw=1,
               label=f"Soglia usable ({RT_THRESHOLD_S:.0f} s)")
    ax.axvline(s.loc[cap["usable"][0], ("offered", "mean")], color=ACCENT, ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("Carico offerto λ (req/s)")
    ax.set_ylabel("Response time R (s, scala log)")
    ax.legend(fontsize=8)
    _save(fig, "cap_response_time.png")


def plot_power(s, cap):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    _errorbar(ax, s, "power", "Power = X / R", color=COLOR)
    rate, _ = cap["knee"]
    ax.axvline(s.loc[rate, ("offered", "mean")], color=ACCENT, ls="--", lw=1,
               label=f"Knee (λ = {rate} req/s)")
    ax.set_xlabel("Carico offerto λ (req/s)")
    ax.set_ylabel("Power (req/s²)")
    ax.legend(fontsize=8)
    _save(fig, "cap_power.png")


def plot_errors(s):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    _errorbar(ax, s, "error_pct", "Richieste in timeout", color=ACCENT)
    ax.set_xlabel("Carico offerto λ (req/s)")
    ax.set_ylabel("Errori (%)")
    ax.legend(fontsize=8)
    _save(fig, "cap_errors.png")


def plot_low_level(mon, s):
    g = mon.groupby("rate").agg(["mean", "std"])
    x = s[("offered", "mean")].reindex(g.index)
    fig, axes = plt.subplots(2, 2, figsize=(7, 5), sharex=True)
    panels = [("proc_cpu_pct", "CPU processo server (%)"),
              ("sys_cpu_pct", "CPU sistema (%)"),
              ("net_sent_mb_s", "Traffico rete (MB/s)"),
              ("proc_threads", "Thread del server")]
    for ax, (col, title) in zip(axes.flat, panels):
        ax.errorbar(x, g[(col, "mean")], yerr=g[(col, "std")], marker="o", ms=3,
                    capsize=2, color=COLOR)
        ax.set_title(title, fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Carico offerto λ (req/s)")
    _save(fig, "cap_low_level.png")


def plot_repeatability(per_rep, s):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for rep, g in per_rep.groupby("rep"):
        ax.plot(g["offered"], g["throughput"], marker="o", ms=3, label=f"Ripetizione {rep}")
    ax.set_xlabel("Carico offerto λ (req/s)")
    ax.set_ylabel("Throughput X (req/s)")
    ax.legend(fontsize=8)
    _save(fig, "cap_repeatability.png")


# --- Main ---------------------------------------------------------------------------

def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    steps = load_steps()
    df = load_requests(steps)
    per_rep = step_metrics(df)
    s = summarize(per_rep)
    cap = capacities(s)
    mon = load_monitor(steps)

    # Jain's index of the throughput across repetitions, for every step
    fairness = per_rep.groupby("rate")["throughput"].apply(jain)

    pd.set_option("display.width", 200)
    print(s.round(2).to_string())
    print("\nJain (ripetibilità tra ripetizioni): "
          f"min {fairness.min():.4f}, media {fairness.mean():.4f}")
    print(f"\nCapacità teorica: {cap['theoretical']:.1f} req/s")
    for key in ("knee", "usable", "nominal"):
        rate, x = cap[key]
        print(f"{key:8s}: λ = {rate:>2} req/s  ->  X = {x:.2f} req/s")

    s.round(4).to_csv(C.RESULTS_DIR / "summary.csv")
    plot_throughput(s, cap)
    plot_response_time(s, cap)
    plot_power(s, cap)
    plot_errors(s)
    plot_low_level(mon, s)
    plot_repeatability(per_rep, s)

    if DOCS_FIG_DIR.exists():
        for f in FIG_DIR.glob("cap_*.png"):
            shutil.copy(f, DOCS_FIG_DIR / f.name)
    print(f"\nFigure in {FIG_DIR}")


if __name__ == "__main__":
    main()
