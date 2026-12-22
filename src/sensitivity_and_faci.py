#!/usr/bin/env python3
"""
Sensitivity Analysis and FACI Baseline Experiments
===================================================
Companion code for:
  "Measuring Conformal Prediction Failures Across Operational Phases
   in Microservice Anomaly Detection"

This script runs two experiments added during revision:

  1. Sensitivity analysis (Table 5): varies the proportion of steady-state
     operation from 62.5% to 87.0% across five phase-duration configurations
     to show the violation ratio scales monotonically with steady-state
     fraction.

  2. FACI baseline (Table 6): implements Fully Adaptive Conformal Inference
     (Gibbs & Candès, 2022) with multiplicative expert-mixing weights and
     compares it against split conformal, ACI, and oracle Mondrian.

Outputs:
  - sensitivity_phase_duration.csv   (Table 5 data)
  - faci_results.csv                 (Table 6 data)

Requirements:
  numpy, scikit-learn, pandas
  (all pre-installed in most scientific Python environments)

Usage:
  python sensitivity_and_faci.py
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from collections import defaultdict
import warnings

warnings.filterwarnings("ignore")

ALPHA = 0.05          # nominal significance level
N_SEEDS = 10          # random seeds for averaging
N_CHANNELS = 8        # synthetic telemetry channels
WINDOW_SIZE = 1       # each sample is one detection window (1 Hz telemetry)
CAL_FRACTION = 0.5    # fraction of fault-free data for calibration


# ---------------------------------------------------------------------------
# Synthetic data generator with configurable phase durations
# ---------------------------------------------------------------------------

PHASE_CONFIGS = {
    "frequent_cycles": {
        "steady": 500, "ramp": 60, "deploy": 40, "onset": 30,
        "degraded": 100, "recovery": 70,
        "description": "Short, frequent operational cycles"
    },
    "long_transitions": {
        "steady": 600, "ramp": 100, "deploy": 80, "onset": 40,
        "degraded": 80, "recovery": 50,
        "description": "Extended ramp and deploy phases"
    },
    "shorter_steady": {
        "steady": 800, "ramp": 60, "deploy": 50, "onset": 40,
        "degraded": 130, "recovery": 80,
        "description": "Reduced steady-state proportion"
    },
    "baseline": {
        "steady": 1200, "ramp": 50, "deploy": 40, "onset": 30,
        "degraded": 150, "recovery": 50,
        "description": "Default configuration from main experiments"
    },
    "rare_cycles": {
        "steady": 1800, "ramp": 30, "deploy": 20, "onset": 20,
        "degraded": 150, "recovery": 50,
        "description": "Long steady periods, rare transitions"
    },
}


def generate_synthetic_trace(phase_durations, n_channels=N_CHANNELS, seed=42):
    """
    Generate a multi-channel synthetic microservice telemetry trace
    with six operational phases.

    Returns:
        X: (n_windows, n_channels) array of window-level features
        phases: list of phase labels per window
        is_fault: boolean array (True for onset/degraded)
    """
    rng = np.random.RandomState(seed)

    samples_per_phase = {
        "steady":   phase_durations["steady"],
        "ramp":     phase_durations["ramp"],
        "deploy":   phase_durations["deploy"],
        "onset":    phase_durations["onset"],
        "degraded": phase_durations["degraded"],
        "recovery": phase_durations["recovery"],
    }

    total_samples = sum(samples_per_phase.values())
    raw = np.zeros((total_samples, n_channels))
    phase_labels = []

    # Channel-wise baseline means and variance (heterogeneous, as in real
    # microservice telemetry where CPU, memory, latency live on different
    # scales)
    base_mean = np.array([50, 65, 12, 200, 0.8, 30, 45, 1.5])
    base_std  = np.array([ 5,  8,  2,  25, 0.1,  4,  6, 0.2])

    idx = 0
    for phase, n in samples_per_phase.items():
        noise = rng.randn(n, n_channels) * base_std

        if phase == "steady":
            raw[idx:idx+n] = base_mean + noise
        elif phase == "ramp":
            # gradual upward shift in throughput-linked channels (CPU,
            # request rate, memory); shift magnitude is several sigma
            # so the distribution genuinely changes
            ramp = np.linspace(0, 1, n).reshape(-1, 1)
            shift = ramp * np.array([15, 20, 0, 60, 0.0, 8, 12, 0])
            raw[idx:idx+n] = base_mean + noise + shift
        elif phase == "deploy":
            # abrupt latency/memory shift from new code deployment
            shift = np.array([0, 0, 6, 80, 0.3, 10, 0, 0.5])
            raw[idx:idx+n] = base_mean + noise + shift
        elif phase == "onset":
            # sharp transient into fault — accelerating departure
            onset_ramp = np.linspace(0, 1, n).reshape(-1, 1) ** 2
            shift = onset_ramp * np.array([20, 15, 8, 150, 0.5, 15, 25, 1.0])
            raw[idx:idx+n] = base_mean + noise + shift
        elif phase == "degraded":
            # persistent fault state — large sustained shift
            shift = np.array([25, 18, 10, 180, 0.6, 18, 30, 1.2])
            raw[idx:idx+n] = base_mean + noise + shift
        elif phase == "recovery":
            # decaying oscillation back to baseline — overshoot creates
            # distribution unlike anything in calibration
            decay = np.exp(-np.linspace(0, 3, n)).reshape(-1, 1)
            osc = np.sin(np.linspace(0, 6 * np.pi, n)).reshape(-1, 1)
            shift = decay * (1 + 0.5 * osc) * np.array(
                [18, 12, 7, 100, 0.4, 12, 20, 0.8])
            raw[idx:idx+n] = base_mean + noise + shift

        phase_labels.extend([phase] * n)
        idx += n

    # Aggregate into non-overlapping windows
    n_windows = total_samples // WINDOW_SIZE
    X = np.zeros((n_windows, n_channels))
    phases = []
    is_fault = np.zeros(n_windows, dtype=bool)

    for w in range(n_windows):
        start = w * WINDOW_SIZE
        end = start + WINDOW_SIZE
        X[w] = raw[start:end].mean(axis=0)
        # majority phase label for the window
        window_phases = phase_labels[start:end]
        phase_counts = defaultdict(int)
        for p in window_phases:
            phase_counts[p] += 1
        majority_phase = max(phase_counts, key=phase_counts.get)
        phases.append(majority_phase)
        is_fault[w] = majority_phase in ("onset", "degraded")

    return X, phases, is_fault


# ---------------------------------------------------------------------------
# Anomaly detectors
# ---------------------------------------------------------------------------

def train_pca_detector(X_train, n_components=4):
    """PCA-based anomaly detector using reconstruction error."""
    pca = PCA(n_components=n_components)
    pca.fit(X_train)
    def score(X):
        X_rec = pca.inverse_transform(pca.transform(X))
        return np.sum((X - X_rec) ** 2, axis=1)
    return score


def train_iforest_detector(X_train, n_estimators=100, seed=42):
    """Isolation Forest anomaly detector."""
    clf = IsolationForest(
        n_estimators=n_estimators, random_state=seed, contamination=0.05
    )
    clf.fit(X_train)
    def score(X):
        return -clf.decision_function(X)  # higher = more anomalous
    return score


def train_dense_ae_detector(X_train, seed=42):
    """
    Simple dense autoencoder (single hidden layer).
    Avoids TensorFlow/PyTorch dependency by using numpy gradient descent.
    """
    rng = np.random.RandomState(seed)
    n_feat = X_train.shape[1]
    h_dim = 4
    lr = 0.01
    epochs = 200

    # Xavier init
    W1 = rng.randn(n_feat, h_dim) * np.sqrt(2.0 / n_feat)
    b1 = np.zeros(h_dim)
    W2 = rng.randn(h_dim, n_feat) * np.sqrt(2.0 / h_dim)
    b2 = np.zeros(n_feat)

    def relu(x):
        return np.maximum(0, x)

    # Train
    for _ in range(epochs):
        h = relu(X_train @ W1 + b1)
        out = h @ W2 + b2
        err = out - X_train
        # Gradients
        dW2 = h.T @ err / len(X_train)
        db2 = err.mean(axis=0)
        dh = err @ W2.T
        dh[X_train @ W1 + b1 <= 0] = 0
        dW1 = X_train.T @ dh / len(X_train)
        db1 = dh.mean(axis=0)
        W1 -= lr * dW1; b1 -= lr * db1
        W2 -= lr * dW2; b2 -= lr * db2

    def score(X):
        h = relu(X @ W1 + b1)
        out = h @ W2 + b2
        return np.sum((X - out) ** 2, axis=1)

    return score


DETECTORS = {
    "PCA": train_pca_detector,
    "IsolationForest": train_iforest_detector,
    "DenseAE": train_dense_ae_detector,
}


# ---------------------------------------------------------------------------
# Conformal calibration methods
# ---------------------------------------------------------------------------

def conformal_pvalues(cal_scores, test_scores):
    """Compute conformal p-values for each test score."""
    n = len(cal_scores)
    pvals = np.array([
        (np.sum(cal_scores >= s) + 1) / (n + 1) for s in test_scores
    ])
    return pvals


def split_conformal(cal_scores, test_scores, alpha=ALPHA):
    """Standard split conformal: fixed threshold from calibration set."""
    pvals = conformal_pvalues(cal_scores, test_scores)
    alarms = pvals < alpha
    return alarms, pvals


def aci(cal_scores, test_scores, alpha=ALPHA, gamma=0.02):
    """
    Adaptive Conformal Inference (Gibbs & Candès, 2021).
    Adjusts alpha_t based on whether the previous prediction erred.
    """
    n_cal = len(cal_scores)
    n_test = len(test_scores)
    alarms = np.zeros(n_test, dtype=bool)
    alpha_t = alpha

    for t in range(n_test):
        # conformal p-value against calibration set
        pval = (np.sum(cal_scores >= test_scores[t]) + 1) / (n_cal + 1)
        alarms[t] = pval < alpha_t
        # update: if alarm fired on what should be normal, tighten
        err_t = 1.0 if alarms[t] else 0.0
        alpha_t = alpha_t + gamma * (alpha - err_t)
        alpha_t = np.clip(alpha_t, 0.001, 0.5)

    return alarms


def faci(cal_scores, test_scores, alpha=ALPHA,
         gamma_grid=None, eta=0.1):
    """
    Fully Adaptive Conformal Inference (Gibbs & Candès, 2022).
    Runs multiple ACI instances with different gamma values and
    combines them using multiplicative expert-mixing weights.
    """
    if gamma_grid is None:
        gamma_grid = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]

    n_cal = len(cal_scores)
    n_test = len(test_scores)
    n_experts = len(gamma_grid)

    # Each expert maintains its own alpha_t
    alpha_experts = np.full(n_experts, alpha)
    weights = np.ones(n_experts) / n_experts
    alarms = np.zeros(n_test, dtype=bool)

    for t in range(n_test):
        # Weighted combination of expert alphas
        alpha_combined = np.sum(weights * alpha_experts)
        alpha_combined = np.clip(alpha_combined, 0.001, 0.5)

        # Conformal p-value
        pval = (np.sum(cal_scores >= test_scores[t]) + 1) / (n_cal + 1)
        alarms[t] = pval < alpha_combined

        # Update each expert
        err_t = 1.0 if alarms[t] else 0.0
        losses = np.zeros(n_experts)
        for k, gamma_k in enumerate(gamma_grid):
            alpha_experts[k] += gamma_k * (alpha - err_t)
            alpha_experts[k] = np.clip(alpha_experts[k], 0.001, 0.5)
            # Expert loss: pinball loss
            losses[k] = (alpha - err_t) * (alpha_experts[k] - alpha)

        # Multiplicative weight update
        weights *= np.exp(-eta * losses)
        weights /= weights.sum()

    return alarms


def mondrian_oracle(cal_scores_by_phase, test_scores, test_phases,
                    alpha=ALPHA):
    """
    Mondrian (phase-conditional) conformal with oracle phase labels.
    Maintains a separate calibration set per phase.
    """
    n_test = len(test_scores)
    alarms = np.zeros(n_test, dtype=bool)

    for t in range(n_test):
        phase = test_phases[t]
        if phase in cal_scores_by_phase and len(cal_scores_by_phase[phase]) > 0:
            cal = cal_scores_by_phase[phase]
            pval = (np.sum(cal >= test_scores[t]) + 1) / (len(cal) + 1)
        else:
            # fall back to pooled calibration
            all_cal = np.concatenate(list(cal_scores_by_phase.values()))
            pval = (np.sum(all_cal >= test_scores[t]) + 1) / (len(all_cal) + 1)
        alarms[t] = pval < alpha

    return alarms


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(alarms, is_fault, phases):
    """Compute marginal FPR, worst-phase FPR, violation ratio, and power."""
    normal_mask = ~is_fault
    fault_mask = is_fault

    # Marginal FPR (over all normal windows)
    if normal_mask.sum() > 0:
        marginal_fpr = alarms[normal_mask].mean()
    else:
        marginal_fpr = 0.0

    # Phase-conditional FPR
    phase_fprs = {}
    for phase in ["steady", "ramp", "deploy", "recovery"]:
        mask = np.array([p == phase for p in phases]) & normal_mask
        if mask.sum() > 0:
            phase_fprs[phase] = alarms[mask].mean()

    worst_phase_fpr = max(phase_fprs.values()) if phase_fprs else 0.0
    violation_ratio = worst_phase_fpr / ALPHA if ALPHA > 0 else 0.0

    # Power (true positive rate on fault windows)
    if fault_mask.sum() > 0:
        power = alarms[fault_mask].mean()
    else:
        power = 0.0

    return {
        "marginal_fpr": marginal_fpr,
        "worst_phase_fpr": worst_phase_fpr,
        "violation_ratio": violation_ratio,
        "power": power,
    }


# ---------------------------------------------------------------------------
# Experiment 1: Sensitivity analysis (Table 5)
# ---------------------------------------------------------------------------

def run_sensitivity_analysis():
    """
    Vary steady-state fraction across five configurations.
    For each, run all detectors with split conformal and average results.
    """
    print("=" * 65)
    print("EXPERIMENT 1: Sensitivity Analysis (Table 5)")
    print("=" * 65)

    results = []

    for config_name in ["frequent_cycles", "long_transitions",
                        "shorter_steady", "baseline", "rare_cycles"]:
        config = PHASE_CONFIGS[config_name]
        total = sum(config[p] for p in
                    ["steady", "ramp", "deploy", "onset", "degraded", "recovery"])
        steady_pct = config["steady"] / total * 100

        seed_results = []
        for seed in range(N_SEEDS):
            X, phases, is_fault = generate_synthetic_trace(config, seed=seed)
            normal_idx = np.where(~is_fault)[0]
            # Mixed calibration: use all normal windows (all phases)
            # for calibration, reproducing the paper's main setup where
            # calibration spans the full distribution but test-time
            # phase shifts break exchangeability
            rng_local = np.random.RandomState(seed + 1000)

            # Use half of normal data for calibration (mixed regime)
            perm = rng_local.permutation(len(normal_idx))
            split_pt = len(normal_idx) // 2
            cal_idx = normal_idx[perm[:split_pt]]

            # Test on remaining normal windows + all fault windows
            test_normal_idx = normal_idx[perm[split_pt:]]
            fault_idx = np.where(is_fault)[0]
            test_idx = np.sort(np.concatenate([test_normal_idx, fault_idx]))

            X_cal = X[cal_idx]
            X_test = X[test_idx]
            test_phases = [phases[i] for i in test_idx]
            test_fault = is_fault[test_idx]

            detector_metrics = []
            for det_name, det_fn in DETECTORS.items():
                # Train detector on calibration data
                scorer = det_fn(X_cal, seed=seed) if det_name != "PCA" \
                    else det_fn(X_cal)
                cal_scores = scorer(X_cal)
                test_scores = scorer(X_test)

                alarms, _ = split_conformal(cal_scores, test_scores)
                m = compute_metrics(alarms, test_fault, test_phases)
                detector_metrics.append(m)

            # Average across detectors
            avg = {
                k: np.mean([d[k] for d in detector_metrics])
                for k in detector_metrics[0]
            }
            seed_results.append(avg)

        # Average across seeds
        final = {
            k: np.mean([s[k] for s in seed_results])
            for k in seed_results[0]
        }

        row = {
            "config": config_name,
            "steady_pct": f"{steady_pct:.1f}%",
            "marginal_fpr": round(final["marginal_fpr"], 3),
            "worst_phase_fpr": round(final["worst_phase_fpr"], 3),
            "violation_ratio": f'{final["violation_ratio"]:.1f}x',
        }
        results.append(row)
        print(f"  {config_name:20s}  steady={steady_pct:5.1f}%  "
              f"marginal={final['marginal_fpr']:.3f}  "
              f"worst={final['worst_phase_fpr']:.3f}  "
              f"ratio={final['violation_ratio']:.1f}x")

    df = pd.DataFrame(results)
    df.to_csv("sensitivity_phase_duration.csv", index=False)
    print(f"\n  -> Saved sensitivity_phase_duration.csv\n")
    return df


# ---------------------------------------------------------------------------
# Experiment 2: FACI baseline comparison (Table 6)
# ---------------------------------------------------------------------------

def run_faci_comparison():
    """
    Compare split conformal, ACI, FACI, and oracle Mondrian
    on the baseline configuration.
    """
    print("=" * 65)
    print("EXPERIMENT 2: FACI Baseline Comparison (Table 6)")
    print("=" * 65)

    config = PHASE_CONFIGS["baseline"]
    results = []

    methods = {
        "Split conformal": "split",
        "ACI (gamma=0.02)": "aci",
        "FACI": "faci",
        "Mondrian (oracle)": "mondrian",
    }

    for method_name, method_key in methods.items():
        seed_results = []

        for seed in range(N_SEEDS):
            X, phases, is_fault = generate_synthetic_trace(config, seed=seed)
            normal_idx = np.where(~is_fault)[0]

            rng_local = np.random.RandomState(seed + 1000)
            perm = rng_local.permutation(len(normal_idx))
            split_pt = len(normal_idx) // 2
            cal_idx = normal_idx[perm[:split_pt]]

            test_normal_idx = normal_idx[perm[split_pt:]]
            fault_idx = np.where(is_fault)[0]
            test_idx = np.sort(np.concatenate([test_normal_idx, fault_idx]))

            X_cal = X[cal_idx]
            X_test = X[test_idx]
            test_phases = [phases[i] for i in test_idx]
            test_fault = is_fault[test_idx]
            cal_phases = [phases[i] for i in cal_idx]

            detector_metrics = []
            for det_name, det_fn in DETECTORS.items():
                scorer = det_fn(X_cal, seed=seed) if det_name != "PCA" \
                    else det_fn(X_cal)
                cal_scores = scorer(X_cal)
                test_scores = scorer(X_test)

                if method_key == "split":
                    alarms, _ = split_conformal(cal_scores, test_scores)
                elif method_key == "aci":
                    alarms = aci(cal_scores, test_scores, gamma=0.02)
                elif method_key == "faci":
                    alarms = faci(
                        cal_scores, test_scores,
                        gamma_grid=[0.001, 0.005, 0.01, 0.02, 0.05, 0.1],
                        eta=0.1
                    )
                elif method_key == "mondrian":
                    # Build per-phase calibration sets
                    cal_by_phase = defaultdict(list)
                    for i, ci in enumerate(cal_idx):
                        cal_by_phase[phases[ci]].append(cal_scores[i])
                    cal_by_phase = {
                        k: np.array(v) for k, v in cal_by_phase.items()
                    }
                    alarms = mondrian_oracle(
                        cal_by_phase, test_scores, test_phases
                    )

                m = compute_metrics(alarms, test_fault, test_phases)
                detector_metrics.append(m)

            avg = {
                k: np.mean([d[k] for d in detector_metrics])
                for k in detector_metrics[0]
            }
            seed_results.append(avg)

        final = {
            k: np.mean([s[k] for s in seed_results])
            for k in seed_results[0]
        }

        row = {
            "method": method_name,
            "marginal_fpr": round(final["marginal_fpr"], 3),
            "worst_phase_fpr": round(final["worst_phase_fpr"], 3),
            "violation_ratio": f'{final["violation_ratio"]:.1f}x',
            "power": round(final["power"], 3),
        }
        results.append(row)
        print(f"  {method_name:25s}  marginal={final['marginal_fpr']:.3f}  "
              f"worst={final['worst_phase_fpr']:.3f}  "
              f"ratio={final['violation_ratio']:.1f}x  "
              f"power={final['power']:.3f}")

    df = pd.DataFrame(results)
    df.to_csv("faci_results.csv", index=False)
    print(f"\n  -> Saved faci_results.csv\n")
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print()
    print("Sensitivity Analysis and FACI Baseline Experiments")
    print("-" * 65)
    print(f"  alpha = {ALPHA}, seeds = {N_SEEDS}, "
          f"window = {WINDOW_SIZE} samples")
    print(f"  detectors: {', '.join(DETECTORS.keys())}")
    print(f"  FACI gamma_grid: [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]")
    print(f"  FACI eta: 0.1")
    print()

    df_sens = run_sensitivity_analysis()
    df_faci = run_faci_comparison()

    print("=" * 65)
    print("Done. Output files:")
    print("  sensitivity_phase_duration.csv  (Table 5)")
    print("  faci_results.csv                (Table 6)")
    print("=" * 65)
