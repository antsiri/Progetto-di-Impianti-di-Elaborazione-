"""
Field Failure Data Analysis (FFDA) pipeline on the Mercury syslog.

Steps:
    1. generate a synthetic Mercury-like log if none exists;
    2. parse the log into LogEntry objects;
    3. CWIN sensitivity analysis of the tupling (coalescence) algorithm;
    4. tupling with the chosen CWIN and computation of the times to failure;
    5. empirical reliability and hyperexponential fit;
    6. MTTF estimation and plots.
"""

import time
from pathlib import Path
import numpy as np
import pandas as pd

# Imports from the project modules
from ffda.Logger.mercurylogger import MercuryLogParser
from ffda.ColescenceEngine.colescence import CoalescenceEngine
from ffda.Reliability.reliability import ReliabilityAnalyzer
from ffda.Reliability.visualizer import ReliabilityVisualizer
from ffda.Monitor.monitor import FileTailMonitor, LogFilterEngine


def generate_sample_syslog(output_file: Path, num_episodes: int = 500):
    """
    Generate a synthetic Mercury-like failure log.

    Each episode is a burst of error lines very close in time (as happens
    in real failures, which produce many correlated messages); episodes are
    separated by exponential inter-arrival times drawn from a mixture of a
    short-scale and a long-scale exponential (hyperexponential behaviour).

    Args:
        output_file (Path): destination log file.
        num_episodes (int): number of failure episodes.
    """
    print(f"[*] File {output_file} not found.")
    print(f"[*] Generation of {num_episodes} episods...")

    categories = ["DEV", "MEM", "I-O", "NET", "PRO", "OTH"]
    nodes = ["tg-c401", "tg-master", "tg-c572", "tg-s044", "tg-c238"]

    current_time = 1000.0

    with open(output_file, "w", encoding="utf-8") as f:
        for _ in range(num_episodes):
            # Mixture of two exponentials -> hyperexponential time to failure
            if np.random.rand() < 0.4:
                ttf = np.random.exponential(scale=1000)   # short TTF (> CWIN)
            else:
                ttf = np.random.exponential(scale=10000)  # long TTF

            current_time += ttf

            # Burst size, node and category of the episode (skewed probabilities)
            burst_size = np.random.randint(50, 250)
            burst_node = np.random.choice(nodes, p=[0.75, 0.08, 0.07, 0.05, 0.05])
            burst_cat = np.random.choice(categories, p=[0.70, 0.16, 0.07, 0.04, 0.02, 0.01])

            for _ in range(burst_size):
                # Messages of the same burst are at most 1.5 s apart
                delta_burst = np.random.uniform(0.01, 1.5)
                current_time += delta_burst

                raw_line = f"FATAL ERROR on {burst_node}: {burst_cat} hardware failure"
                formatted = LogFilterEngine.filter_and_format(raw_line, default_node=burst_node)

                if formatted:
                    # Replace the real timestamp with the simulated one
                    parts = formatted.split()
                    parts[0] = f"{current_time:.0f}"
                    f.write(" ".join(parts) + "\n")

    print(f"[✓] File '{output_file}' generated successfully.\n")


def main():
    """Run the whole FFDA pipeline."""
    # ==========================================
    # 1. LOG GENERATION (only if missing)
    # ==========================================
    log_file = Path("mercury_syslog.log")
    if not log_file.exists():
        generate_sample_syslog(log_file, num_episodes=200000)
    else:
        print(f"[i] Log file '{log_file}' already exists. Monitor skipped.\n")

    # ==========================================
    # 2. LOG PARSING (timestamps only)
    # ==========================================
    # The analysis needs only the timestamps: reading just the first column
    # avoids building ~30 million LogEntry objects (MercuryLogParser.parse()
    # gives the full entries when node/category are needed).
    print(f"[*] Parsing log file: {log_file}...")
    timestamps = pd.read_csv(log_file, sep=" ", header=None, usecols=[0],
                             dtype=np.float64, engine="c").iloc[:, 0].to_numpy()
    print(f"[✓] Loaded {len(timestamps)} events.")

    if len(timestamps) == 0:
        print("[!] No data found. Interruption.")
        return

    # ==========================================
    # 3. CWIN SENSITIVITY ANALYSIS
    # ==========================================
    print("[*] Execution CWIN Sensitivity Analysis ...")
    coalescer = CoalescenceEngine()
    cwin_range = [1, 2, 3, 5, 10, 30, 50, 100, 200, 300, 500, 800]
    # Number of tuples obtained for each candidate window
    sensitivity_dict = coalescer.sensitivity_from_timestamps(timestamps, cwin_range)
    for cwin, n in sensitivity_dict.items():
        print(f"\tCWIN = {cwin:>4} s -> {n} tuples")

    # Save the CWIN plot (the "knee" of the curve guides the choice)
    ReliabilityVisualizer.plot_sensitivity(
        sensitivity_dict,
        chosen_cwin=5,
        filename="plot_sensitivity.png"
    )
    print("[✓] Plot CWIN saved in 'plot_sensitivity.png'.")

    # ==========================================
    # 4. TUPLING WITH THE SELECTED CWIN (5 s, just after the knee)
    # ==========================================
    chosen_cwin = 5
    starts = coalescer.tuple_start_times(timestamps, cwin=chosen_cwin)
    print(f"[✓] Generated {len(starts)} tuples with CWIN={chosen_cwin}s.")

    # Time to failure = gap between the starts of consecutive tuples
    ttf_samples = np.diff(starts)
    ttf_samples = ttf_samples[ttf_samples > 0]
    if len(ttf_samples) < 2:
        print("[!] Sample TTF not enough for the fitting.")
        return
    print(f"\tEmpirical mean TTF: {ttf_samples.mean():.2f} s")

    # ==========================================
    # 5. EMPIRICAL RELIABILITY AND FITTING
    # ==========================================
    analyzer = ReliabilityAnalyzer()
    t_vals, r_emp = analyzer.compute_empirical_reliability(ttf_samples)

    fits = {}
    print("\n--- RELIABILITY MODELS ---")
    print(f"{'Model':<18}{'R2':>9}{'SSE':>11}{'KS D':>9}{'KS p':>10}{'MTTF (s)':>11}  params")
    for model in ("exponential", "hyperexponential", "weibull"):
        fit = analyzer.fit_model(model, t_vals, r_emp)
        # MTTF = integral of R(t) dt
        fit["mttf"] = analyzer.calculate_mttf(fit["predict_func"])
        fits[model] = fit
        params = ", ".join(f"{v:.6g}" for v in fit["params"])
        print(f"{model:<18}{fit['r_squared']:>9.5f}{fit['sse']:>11.3f}{fit['ks_stat']:>9.4f}"
              f"{fit['p_value']:>10.2g}{fit['mttf']:>11.1f}  [{params}]")

    # ==========================================
    # 6. MTTF COMPUTATION AND PLOT EXPORT
    # ==========================================
    best = min(fits, key=lambda m: fits[m]["sse"])
    mttf = fits[best]["mttf"]
    print(f"\nBest model (min SSE): {best}")
    print(f"MTTF Stimato: {mttf:.2f} secondi ({mttf / 3600:.2f} ore)\n")

    ReliabilityVisualizer.plot_reliability_fit(
        t_vals,
        r_emp,
        fits["hyperexponential"],
        title="Fit Plot - Hyperexponential",
        filename="plot_reliability_fit.png"
    )
    print("[✓] Plot Reliability saved in 'plot_reliability_fit.png'.")


if __name__ == "__main__":
    main()
