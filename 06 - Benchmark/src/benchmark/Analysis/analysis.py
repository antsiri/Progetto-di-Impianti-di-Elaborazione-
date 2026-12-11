"""
 * author Antonio Sirignano
 * created on 10-10-2026-17h-24m
 * github: https://github.com/antsiri
 * copyright 2026

Statistical comparison of two measurement sessions of the N-body benchmark
run on the same laptop on different days (``session1``, ``session2``):
descriptive statistics, confidence intervals, required sample size (Student t),
independence check over the run order, normality and homoscedasticity tests,
Welch t-test and Wilcoxon rank-sum test, plus comparison plots.
"""

# analysis.py
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple


class SampleDataset:
    """
    Sample of execution times (ms) of one session for one problem size.

    Attributes:
        device (str): session label (``session1`` / ``session2``).
        n_bodies (int): number of simulated bodies.
        filepath (str): data file (one time per line).
        data (np.ndarray): loaded execution times.
    """

    def __init__(self, device: str, n_bodies: int, filepath: str = None):
        """
        Args:
            device (str): session label.
            n_bodies (int): number of bodies.
            filepath (str | None): data file; default ``benchmark_<device>_<n_bodies>.txt``.
        """
        self.device = device
        self.n_bodies = n_bodies
        self.filepath = filepath or f"benchmark_{device}_{n_bodies}.txt"
        self.data = self._load_data()

    def _load_data(self) -> np.ndarray:
        """Load the times from the text file (one value per line)."""
        return np.loadtxt(self.filepath)

    @property
    def n(self) -> int:
        """Sample size."""
        return len(self.data)

    @property
    def mean(self) -> float:
        """Sample mean."""
        return float(np.mean(self.data))

    @property
    def std(self) -> float:
        """Sample standard deviation (ddof=1, unbiased)."""
        return float(np.std(self.data, ddof=1))

    @property
    def se(self) -> float:
        """Standard error of the mean: s / sqrt(n)."""
        return self.std / np.sqrt(self.n)

    @property
    def confidence_interval_95(self) -> Tuple[float, float]:
        """95% confidence interval of the mean (Student t, n-1 dof)."""
        return stats.t.interval(0.95, df=self.n - 1, loc=self.mean, scale=self.se)

    def get_summary_stats(self) -> Dict[str, float]:
        """
        Descriptive statistics of the sample.

        Returns:
            dict[str, float]: N, mean, std, SE, 95% CI bounds and five-number summary.
        """
        ci_low, ci_high = self.confidence_interval_95
        # Minimum, quartiles and maximum
        quantiles = np.percentile(self.data, [0, 25, 50, 75, 100])
        return {
            'N': self.n,
            'Mean': self.mean,
            'Std Dev': self.std,
            'Error Std': self.se,
            'CI 95% Inf': ci_low,
            'CI 95% Sup': ci_high,
            'Minimum': quantiles[0],
            'Q1 (25%)': quantiles[1],
            'Median': quantiles[2],
            'Q3 (75%)': quantiles[3],
            'Maximum': quantiles[4]
        }

    def estimate_required_sample_size(self, error_percentage: float, confidence: float = 0.95) -> int:
        """
        Number of runs needed to estimate the mean within a relative error.

        Formula: ``n = (t_{1-a/2, n-1} * s / E)^2`` with ``E = mean * error_percentage``.
        The Student quantile depends on n itself, so n is found iteratively:
        the smallest n for which the formula gives a value <= n.

        Args:
            error_percentage (float): accepted relative error (e.g. 0.05 = 5%).
            confidence (float): confidence level.

        Returns:
            int: required sample size.
        """
        # Absolute accepted error
        E = self.mean * error_percentage
        n = 2
        while True:
            t_q = stats.t.ppf(1 - (1 - confidence) / 2, df=n - 1)
            if ((t_q * self.std) / E) ** 2 <= n:
                return n
            n += 1

    def test_run_order_trend(self) -> Tuple[float, float, float]:
        """
        Independence check: trend of the times over the run order.

        Kendall's tau between run index and time (Mann-Kendall test) and the
        lag-1 autocorrelation. Independent runs give tau ~ 0 and acf1 ~ 0.

        Returns:
            tuple[float, float, float]: tau, p-value, lag-1 autocorrelation.
        """
        tau, p_val = stats.kendalltau(np.arange(self.n), self.data)
        acf1 = float(np.corrcoef(self.data[:-1], self.data[1:])[0, 1])
        return float(tau), float(p_val), acf1

    def test_normality(self) -> Tuple[float, float, bool]:
        """
        Shapiro-Wilk normality test.

        Returns:
            tuple[float, float, bool]: statistic W, p-value, True if normal (p > 0.05).
        """
        w_stat, p_val = stats.shapiro(self.data)
        is_normal = p_val > 0.05
        return w_stat, p_val, is_normal


class StatisticalAnalyzer:
    """
    Two-sample comparison tests.

    Attributes:
        s1 (SampleDataset): first sample.
        s2 (SampleDataset): second sample.
    """

    def __init__(self, sample1: SampleDataset, sample2: SampleDataset):
        """
        Args:
            sample1 (SampleDataset): first sample.
            sample2 (SampleDataset): second sample.
        """
        self.s1 = sample1
        self.s2 = sample2

    def test_homoscedasticity(self) -> Tuple[float, float, bool]:
        """
        Brown-Forsythe test (Levene centred on the median) for equal variances.

        Returns:
            tuple[float, float, bool]: statistic F, p-value, True if variances are equal.
        """
        f_stat, p_val = stats.levene(self.s1.data, self.s2.data, center='median')
        is_homoscedastic = p_val > 0.05
        return f_stat, p_val, is_homoscedastic

    def run_comparison_tests(self) -> Dict[str, Tuple[float, float]]:
        """
        Compare the two samples with a parametric and a non-parametric test.

        Returns:
            dict[str, tuple[float, float]]: test name -> (statistic, p-value).
        """
        # Welch t-test: does not assume equal variances
        t_stat, p_welch = stats.ttest_ind(self.s1.data, self.s2.data, equal_var=False)
        # Wilcoxon rank-sum: does not assume normality
        w_stat, p_wilcoxon = stats.ranksums(self.s1.data, self.s2.data)

        return {
            'Welch t-test': (t_stat, p_welch),
            'Wilcoxon test': (w_stat, p_wilcoxon)
        }


class BenchmarkVisualizer:
    """Plotting helpers for the benchmark comparison."""

    @staticmethod
    def plot_comparison(sample1: SampleDataset, sample2: SampleDataset, save_path: str = None):
        """
        Draw side-by-side boxplots and the 95% confidence intervals of the means.

        Args:
            sample1 (SampleDataset): first sample.
            sample2 (SampleDataset): second sample.
            save_path (str | None): if given, the figure is saved there.
        """
        sns.set_theme(style="whitegrid")
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Left: distribution of the execution times
        sns.boxplot(data=[sample1.data, sample2.data], ax=axes[0], palette="Set2")
        labels = [ds.device.replace('session', 'Session ') for ds in (sample1, sample2)]
        axes[0].set_xticks([0, 1])
        axes[0].set_xticklabels(labels)
        axes[0].set_ylabel('Execution Time (ms)')
        axes[0].set_title(f'Comparative Boxplot (N={sample1.n_bodies})')

        # Right: mean with error bar = half-width of the 95% CI
        means = [sample1.mean, sample2.mean]
        errors = [
            sample1.mean - sample1.confidence_interval_95[0],
            sample2.mean - sample2.confidence_interval_95[0]
        ]
        axes[1].errorbar(
            labels,
            means, yerr=errors, fmt='o', capsize=8, color='crimson', elinewidth=2
        )
        axes[1].set_ylabel('Mean Time (ms)')
        axes[1].set_title(f'95% Confidence Intervals (N={sample1.n_bodies})')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"[VISUALIZER] Graph saved in: {save_path}")
        plt.close()

    @staticmethod
    def plot_run_order(sample1: SampleDataset, sample2: SampleDataset, save_path: str = None):
        """
        Plot the execution time against the run index for both sessions,
        to show drifts that break the independence of the runs.

        Args:
            sample1 (SampleDataset): first sample.
            sample2 (SampleDataset): second sample.
            save_path (str | None): if given, the figure is saved there.
        """
        sns.set_theme(style="whitegrid")
        fig, ax = plt.subplots(figsize=(8, 4))
        colors = sns.color_palette("Set2")
        for ds, c in zip([sample1, sample2], colors):
            ax.plot(np.arange(1, ds.n + 1), ds.data, marker='o', ms=4, color=c,
                    label=ds.device.replace('session', 'Session '))
        ax.set_xlabel('Run index')
        ax.set_ylabel('Execution Time (ms)')
        ax.set_title(f'Execution time vs run order (N={sample1.n_bodies})')
        ax.legend()
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"[VISUALIZER] Graph saved in: {save_path}")
        plt.close()


class BenchmarkPipelineManager:
    """
    Runs the full statistical analysis for each problem size.

    Attributes:
        body_sizes (list[int]): problem sizes to analyse.
    """

    def __init__(self, body_sizes=None):
        """
        Args:
            body_sizes (list[int] | None): problem sizes (default [10000, 100000]).
        """
        self.body_sizes = body_sizes or [10000, 100000]

    def run_full_analysis(self):
        """Print every statistic/test and save ``comparison_<N>.png`` for each size."""
        for n_bodies in self.body_sizes:
            print(f"\n==================================================")
            print(f"STATISTICAL ANALYSIS WITH N = {n_bodies} BODIES")
            print(f"==================================================")

            s1_ds = SampleDataset(device='session1', n_bodies=n_bodies)
            s2_ds = SampleDataset(device='session2', n_bodies=n_bodies)

            # 1. Descriptive statistics side by side
            df_stats = pd.DataFrame({
                'Session 1': s1_ds.get_summary_stats(),
                'Session 2': s2_ds.get_summary_stats()
            })
            print("\n--- SUMMARY STATISTICS ---")
            print(df_stats.round(2))

            # 2. Required sample size (Student t) for several relative errors
            print("\n--- ESTIMATE OF THE THEORETICAL SAMPLE SIZE (n) ---")
            for err in [0.05, 0.02, 0.01]:
                n1 = s1_ds.estimate_required_sample_size(err)
                n2 = s2_ds.estimate_required_sample_size(err)
                print(f"Error {err*100:g}%: Session 1 n={n1}, Session 2 n={n2}")

            # 3. Independence: trend over the run order
            print("\n--- RUN ORDER TREND (Kendall) / LAG-1 AUTOCORRELATION ---")
            for ds in [s1_ds, s2_ds]:
                tau, p, acf1 = ds.test_run_order_trend()
                print(f"{ds.device}: tau={tau:.3f}, p-value={p:.3g}, acf1={acf1:.3f}")

            # 4. Normality of each sample
            print("\n--- NORMALITY TEST (Shapiro-Wilk) ---")
            for ds in [s1_ds, s2_ds]:
                w, p, norm = ds.test_normality()
                status = "NORMAL" if norm else "NOT NORMAL"
                print(f"{ds.device.capitalize()}: W={w:.4f}, p-value={p:.4f} -> {status}")

            # 5. Equality of variances
            analyzer = StatisticalAnalyzer(s1_ds, s2_ds)
            f_stat, p_homo, is_homo = analyzer.test_homoscedasticity()
            print("\n--- TEST FOR HOMOSCEDASTICITY (Brown-Forsythe) ---")
            print(f"F={f_stat:.4f}, p-value={p_homo:.4e} -> {'HOMOSCEDASTICITY' if is_homo else 'HETEROSCEDASTIC'}")

            # 6. Comparison of the two sessions
            print("\n--- COMPARATIVE STATISTICAL TESTS ---")
            results = analyzer.run_comparison_tests()
            for test_name, (stat, p_val) in results.items():
                print(f"{test_name}: Stat={stat:.4f}, p-value={p_val:.4e}")

            diff = (s2_ds.mean - s1_ds.mean) / s1_ds.mean * 100
            print(f"Relative difference of the means (2 vs 1): {diff:+.2f}%")

            BenchmarkVisualizer.plot_comparison(
                s1_ds, s2_ds, save_path=f"comparison_{n_bodies}.png"
            )
            BenchmarkVisualizer.plot_run_order(
                s1_ds, s2_ds, save_path=f"run_order_{n_bodies}.png"
            )


if __name__ == "__main__":
    pipeline = BenchmarkPipelineManager()
    pipeline.run_full_analysis()
