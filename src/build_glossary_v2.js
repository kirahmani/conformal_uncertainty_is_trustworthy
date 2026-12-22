const docx = require('docx');
const fs = require('fs');

const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  WidthType, AlignmentType, BorderStyle, HeadingLevel, ShadingType
} = docx;

// Terms organized in logical sections for progressive understanding
const sections = [
  {
    heading: "1. The Setting: Microservices and Their Data",
    color: "1B4F72",
    terms: [
      {
        term: "Telemetry",
        def: "The continuous stream of operational measurements collected from a cloud-based microservice system — CPU usage, memory consumption, request latency, error rates, and similar metrics across multiple services. Think of it as a live health dashboard producing numbers every second. In this paper, synthetic telemetry follows an 8-channel model; real telemetry comes from the RCAEval benchmark's Online Boutique (42 channels after filtering)."
      },
      {
        term: "Continuous Telemetry",
        def: "Telemetry that arrives as an unbroken, real-time stream of measurements at a fixed sampling rate (1 Hz in the real data here). The stream never pauses — it captures every second of system behaviour, including transitions, faults, and recovery. The challenge is that this stream is non-stationary: its statistical properties shift as the system moves through operational phases."
      },
      {
        term: "Detection Window",
        def: "The fundamental unit of analysis. The continuous telemetry stream is chopped into fixed-length, non-overlapping segments (60 samples in synthetic data, 4 seconds in real data). Each window gets one anomaly score, one p-value, and one alarm decision. All metrics (FPR, power) are computed per window, not per individual sample."
      },
      {
        term: "RCAEval Benchmark",
        def: "A publicly available benchmark for root cause analysis of microservice systems. This paper uses its multi-source release: 1,441 seconds of telemetry from Online Boutique (a demo e-commerce application) deployed on Kubernetes, sampled at 1 Hz across 73 columns (42 retained), with a fault injected at t = 720s. The 720 fault-free seconds provide the calibration and evaluation data."
      }
    ]
  },
  {
    heading: "2. Operational Phases: Why the System Is Never Truly \"Steady\"",
    color: "1B4F72",
    terms: [
      {
        term: "Operational Phase",
        def: "One of six defined states a microservice system cycles through: (1) Steady — stable normal operation; (2) Ramp — gradual load increase; (3) Deploy — abrupt but benign regime change from a new software build; (4) Onset — sharp transient into a fault; (5) Degraded — stable state under a persistent fault; (6) Recovery — decaying return to baseline with overshoot and oscillation. Only onset and degraded are labelled as faults; the other four are fault-free but non-stationary."
      },
      {
        term: "Operational Phases — Load Ramps, Deployments, Recovery Transients",
        def: "The three fault-free but non-stationary phases that cause the most trouble for conformal prediction. A load ramp gradually shifts throughput-linked channels upward. A deployment abruptly changes the latency and memory profile when new code goes live. A recovery transient is the oscillation and overshoot the system exhibits as it returns to normal after a fault is fixed. All three are routine — nothing is broken — yet each breaks the exchangeability assumption because the data no longer resembles the calibration period."
      },
      {
        term: "Steady-State Fraction",
        def: "The proportion of total observation windows that fall in the steady (quiet, stable) phase. In the baseline synthetic configuration, steady state accounts for 79.5% of windows. The sensitivity analysis varies this from 62.5% to 87.0%. This fraction is critical because it determines how much the quiet windows dilute the transition windows in the calibration set — the higher the steady-state fraction, the worse the phase-conditional violations become (violation ratio rises from 8.0× at 62.5% to 17.0× at 87.0%)."
      },
      {
        term: "Benign Non-Stationarity / Distribution Shift",
        def: "Changes in the statistical properties of telemetry that occur during normal, fault-free operation — load ramps, deployments, recovery transients. \"Benign\" means nothing is broken; the system is simply operating differently from calibration. These shifts break the exchangeability assumption and are the root cause of the phase-conditional violations measured in this paper."
      }
    ]
  },
  {
    heading: "3. Anomaly Detectors: The Models That Produce Scores",
    color: "1B4F72",
    terms: [
      {
        term: "Nonconformity Score",
        def: "A numerical measure of how \"unusual\" a new observation looks compared to past normal data. Each detector computes this differently — PCA uses reconstruction error, Isolation Forest uses path length, and autoencoders use how poorly they can reconstruct the input. A higher score means the observation looks less like what the model was trained on. The conformal layer converts this score into a p-value by comparing it against scores from the calibration set."
      },
      {
        term: "Reconstruction Error",
        def: "The difference between a detector's input and its attempt to reproduce that input after compressing it through a bottleneck. Normal data compresses and reconstructs well (low error); anomalous data does not (high error). PCA, the dense autoencoder, and the LSTM autoencoder all use mean squared reconstruction error as their nonconformity score. The intuition: if the model cannot faithfully reproduce what it sees, the input must be unlike anything it was trained on."
      },
      {
        term: "PCA (Principal Component Analysis) Detector",
        def: "A linear anomaly detector that projects per-window summary statistics (channel mean, standard deviation, 95th percentile) onto their first four principal components and measures reconstruction error. The simplest detector in the study; its presence confirms that the phase-conditional violation is not an artefact of model complexity — even a linear model exhibits 9.7× violation ratio."
      },
      {
        term: "Isolation Forest",
        def: "An ensemble anomaly detector that builds 200 random trees and measures how quickly each observation can be isolated (separated from the rest). Anomalies are isolated faster, producing shorter average path lengths. It is partition-based with no reconstruction objective, providing a structurally different baseline from the autoencoder-based methods. Its violation ratio is 12.4×."
      },
      {
        term: "Dense Autoencoder",
        def: "A feed-forward neural network trained to compress per-window summary statistics through a bottleneck (48 → 8 → 48 units) and reconstruct them. The reconstruction error serves as the anomaly score. With an explicit bottleneck and early stopping (patience 25), it is the best-calibrated neural detector in this study. Violation ratio: 10.3×."
      },
      {
        term: "LSTM Autoencoder",
        def: "A recurrent neural network (Long Short-Term Memory) that processes the raw ordered time series within each window, not just summary statistics. It encodes temporal dynamics — the sequence of values, not just their aggregates. This makes it the best-calibrated detector during level shifts (ramp FPR = 0.009, deploy FPR = 0.002) but the worst during recovery (FPR = 0.983), where oscillation and overshoot create dynamics unlike anything in calibration. Its 19,300 parameters against 60 training windows make it severely overparameterised on the real trace."
      },
      {
        term: "Artefact of Model Complexity",
        def: "A potential counter-explanation this paper rules out: that the phase-conditional violations are caused by overfitting or excessive model capacity rather than by the calibration procedure itself. Because PCA (a linear model with 4 components) exhibits the same qualitative violation as the LSTM autoencoder (19,300 parameters), the problem cannot be attributed to model complexity. The violation is a property of how calibration interacts with distribution shift, not of how powerful the detector is."
      }
    ]
  },
  {
    heading: "4. Conformal Prediction: The Uncertainty Layer",
    color: "1B4F72",
    terms: [
      {
        term: "Conformal Prediction",
        def: "A statistical framework that wraps any machine learning model with a calibration layer, turning its raw output into a decision with a mathematically guaranteed error rate. Unlike traditional approaches that assume the data follows a specific distribution (e.g., Gaussian), conformal prediction is distribution-free — it works with any data shape. The only assumption it needs is exchangeability: future data should come from the same process as the calibration data. In this paper, conformal prediction is used to set alarm thresholds for anomaly detectors so that the false-alarm rate on normal data stays at or below a chosen level α."
      },
      {
        term: "Exchangeability",
        def: "The core assumption behind conformal prediction. A set of observations is exchangeable if their joint probability distribution does not change when you reorder them — essentially, no observation is \"special\" by its position in the sequence. This is weaker than assuming the data are independent and identically distributed (i.i.d.), but it still breaks when the system's behaviour shifts (e.g., after a deployment or during recovery), which is exactly the problem this paper measures."
      },
      {
        term: "Conformal p-value",
        def: "The fraction of calibration scores that are at least as extreme as the current observation's score, plus a correction term. Formally: p = (1 + |{calibration scores ≥ current score}|) / (n + 1). If this p-value falls below the threshold α, the system raises an alarm. Under exchangeability, the probability of a false alarm is at most α — this is the conformal guarantee."
      },
      {
        term: "α (Alpha / Significance Level)",
        def: "The target false-positive rate — the maximum acceptable probability of flagging a normal observation as anomalous. Set to 0.05 (5%) throughout this paper. When the conformal guarantee holds, no more than 5% of normal windows should trigger an alarm on average."
      }
    ]
  },
  {
    heading: "5. What the Guarantee Actually Controls — and What It Misses",
    color: "1B4F72",
    terms: [
      {
        term: "False-Positive Rate (FPR)",
        def: "The proportion of normal (fault-free) observation windows that the detector incorrectly flags as anomalous. An FPR of 0.05 means 5 out of every 100 normal windows trigger a false alarm. In this paper, all \"alarms\" counted are false alarms because the analysis is restricted to held-out inlier (normal) windows."
      },
      {
        term: "Detection Power (True Positive Rate / TPR)",
        def: "The proportion of genuinely faulty windows that the detector correctly flags. A power of 0.998 means the detector catches 99.8% of real anomalies. The paper reports power alongside every error-control figure to show that reducing false alarms does not come free — some calibration methods (e.g., ACI, FACI) reduce false alarms but also reduce detection power."
      },
      {
        term: "Nominal Marginal Rate",
        def: "The target FPR of α = 0.05, as promised by the conformal guarantee when exchangeability holds. \"Nominal\" means it is the intended or designed-for level, not necessarily the achieved level. \"Marginal\" means it is an average across all conditions the system encounters. Under mixed calibration, split conformal achieves this rate almost exactly (0.051) — the guarantee works as advertised, marginally."
      },
      {
        term: "Marginal Coverage / Marginal Error Control",
        def: "The guarantee that the average false-positive rate, taken across all test observations, stays at or below α. \"Marginal\" means averaged over the entire distribution of conditions the system encounters. This paper shows that marginal coverage can hold perfectly (FPR ≈ 0.05) while the conditional rate in specific phases exceeds 0.98 — because the many quiet windows pull the average down."
      },
      {
        term: "Phase-Conditional Coverage",
        def: "A stronger requirement: the false-positive rate should stay at or below α within each operational phase separately, not just on average. Exact conditional coverage is mathematically impossible in a distribution-free setting (Barber et al., 2021), but the gap between the conditional and marginal rates is what matters in practice — this paper measures that gap at 10–20× the nominal level."
      },
      {
        term: "Phase-Conditional Violation",
        def: "The core finding of this paper: within specific operational phases (especially recovery), the false-positive rate massively exceeds the nominal α even though the marginal rate is on target. For split conformal under mixed calibration, the LSTM autoencoder's recovery-phase FPR hits 0.983 — nearly every fault-free window triggers a false alarm — while its marginal FPR is 0.051. The violation is not a flaw in conformal theory (which only promises marginal control) but a gap between what the theory guarantees and what operators expect."
      },
      {
        term: "Extreme Phase-Conditional Violations",
        def: "Cases where the phase-conditional FPR is not merely elevated but catastrophically high — 10× to 20× the nominal level. Under steady-state-only calibration, the deploy and recovery phases hit FPR = 1.0 for all four detectors: every single normal window during those phases triggers a false alarm. The word \"extreme\" distinguishes these from mild departures that might be operationally tolerable."
      },
      {
        term: "Violation Ratio",
        def: "The worst-phase false-positive rate divided by the nominal α. A ratio of 13.0× means the false-positive rate in the worst phase is 13 times the target — e.g., 0.65 instead of 0.05. This single number captures how badly the marginal guarantee misrepresents what operators actually experience during transitions."
      }
    ]
  },
  {
    heading: "6. Calibration: How the Threshold Is Set and Updated",
    color: "1B4F72",
    terms: [
      {
        term: "Calibration Set (C)",
        def: "A held-out set of n normal (fault-free) observation windows used to establish the threshold. The detector's scores on these windows become the reference distribution against which new observations are compared. The calibration set must be disjoint from the training set (which fits the detector) — using the same data for both artificially lowers calibration scores and inflates false-alarm rates (from 0.25 to above 0.94 on the real trace)."
      },
      {
        term: "Calibration Regime",
        def: "The strategy for selecting which windows go into the calibration set. This choice is not part of the conformal theory — it is a practical decision made by the operator — yet this paper shows it determines whether the marginal guarantee holds at all. Two regimes are compared: mixed calibration and steady-state-only calibration."
      },
      {
        term: "Mixed Calibration",
        def: "A calibration regime where the calibration set includes windows from all operational phases (steady, ramp, deploy, recovery), reflecting the full range of normal system behaviour. Under mixed calibration, split conformal achieves its nominal marginal rate (FPR ≈ 0.051) but exhibits extreme phase-conditional violations — the quiet windows dominate the average, masking the high rates during transitions."
      },
      {
        term: "Steady-State-Only Calibration",
        def: "A calibration regime where the calibration set includes only windows from the steady phase — the most common real-world practice, since operators typically wait until the system \"looks quiet\" before switching on the detector. This paper shows this practice raises the marginal FPR to 0.30 (6× nominal) and drives deployment/recovery rates to 1.0 for every detector. The guarantee fails not conditionally but outright."
      },
      {
        term: "Split Conformal",
        def: "The simplest and most common conformal method. Data is split once: one portion trains the model, another calibrates the threshold. The threshold is fixed and never updated. It is the baseline method in this paper and achieves nominal marginal rate under mixed calibration but fails conditionally, with violation ratios of 9.7× to 19.7× across detectors."
      },
      {
        term: "Rolling Calibration",
        def: "A calibration method that maintains a sliding window of the k most recent observations (k = 200 in this paper) as the calibration set, updating the threshold as new data arrives. It produces an FPR of 0.0000 — it never alarms at all — because every new observation pushes the threshold upward, making the detector increasingly conservative until it stops detecting anything. Power drops to 0.49–0.58."
      },
      {
        term: "Rolling with Frozen Buffer (Self-Referential Filter)",
        def: "A variant of rolling calibration that refuses to admit any window the detector has flagged as anomalous. The idea is intuitive — don't contaminate the calibration set with fault data. In practice, it creates a feedback deadlock (see below). Its marginal FPR is 0.69–0.74, making it the worst method tested."
      },
      {
        term: "Feedback Deadlock",
        def: "The mechanism by which the self-referential calibration filter destroys itself. Once a regime change pushes nonconformity scores above the current calibration distribution, the filter flags every window. Because it refuses admission to flagged windows, the calibration buffer never updates to reflect the new regime. The alarm state becomes self-perpetuating — the filter's output depends on its own output, and the loop has no exit. This is reported because a practitioner could easily adopt this design thinking it is a sensible safeguard."
      },
      {
        term: "Self-Perpetuating (Alarm State)",
        def: "The end-state of the feedback deadlock: once the self-referential filter begins alarming on every window, it cannot stop, because the only way to update the calibration buffer is to admit unflagged windows, and there are none. The alarm state feeds itself indefinitely. This is why the method's marginal FPR is 0.69–0.74 — it spends most of its time stuck in this loop."
      },
      {
        term: "Adaptive Conformal Inference (ACI)",
        def: "A method that adjusts the threshold level α_t at each time step based on whether the previous prediction was correct. If the detector has been making too many errors, it tightens the threshold; if too few, it loosens it. The update rule is: α_{t+1} = α_t + γ(α − err_t), where γ = 0.02 is the learning rate. ACI reduces worst-phase FPR from 13.0× to 7.0× but at the cost of halving detection power (0.647 vs. 0.998)."
      },
      {
        term: "Fully Adaptive Conformal Inference (FACI)",
        def: "An extension of ACI that runs multiple ACI instances simultaneously, each with a different learning rate γ (from 0.001 to 0.1), and combines them using multiplicative expert-mixing weights (η = 0.1). This hedges against choosing a single γ that may be too slow or too fast. FACI achieves a violation ratio of only 1.2× (vs. 13.0× for split conformal) but becomes overly conservative, with a marginal FPR of 0.004 (far below the nominal 0.05) and reduced power (0.723 vs. 0.998)."
      },
      {
        term: "Mondrian (Phase-Conditional) Calibration",
        def: "A calibration approach that maintains a separate calibration set for each operational phase and computes p-values using only the calibration data from the matching phase. With a known (oracle) phase label, it achieves both low worst-phase FPR (0.074, ratio 1.5×) and full power (0.998). With an online-detected phase label, it recovers nothing — performing identically to split conformal — because accurate regime identification is the bottleneck, not the calibration arithmetic."
      },
      {
        term: "Regime Identification",
        def: "The task of determining which operational phase the system is currently in, using only information available at prediction time (not future data or fault labels). This paper identifies it as the key bottleneck: phase-conditional calibration with a known phase label solves the problem completely, but no online method tested can identify the phase accurately enough to help. Potential signals include deployment events from the CI/CD pipeline, autoscaler actions, and scheduled maintenance windows."
      }
    ]
  },
  {
    heading: "7. Statistical Methods: How the Results Are Validated",
    color: "1B4F72",
    terms: [
      {
        term: "Block Bootstrap",
        def: "A resampling method for time-series data that preserves temporal dependence. Instead of resampling individual observations (which would destroy autocorrelation), it resamples contiguous blocks of consecutive observations. This paper uses a moving block bootstrap with 32-second blocks and 2,000 resamples to construct confidence intervals on the real trace, where consecutive windows are strongly correlated (autocorrelation at 1-second lag = 0.96)."
      },
      {
        term: "Moving Block Bootstrap",
        def: "A specific variant of block bootstrap where every possible contiguous block of a fixed length is a candidate for resampling, not just non-overlapping blocks. With a 32-second block in a 720-second fault-free segment, there are 689 possible blocks. This gives finer-grained resampling than non-overlapping blocks (which would yield only 22 blocks) and produces tighter, more stable confidence intervals."
      },
      {
        term: "Wilcoxon Signed-Rank Test",
        def: "A non-parametric statistical test for comparing paired observations. In this paper, it compares each calibration method against split conformal on seed-matched differences — for each of the 10 seeds, the method's FPR is paired with split conformal's FPR on the same seed. The test checks whether one method consistently performs better without assuming the differences follow a normal distribution. With n = 10 seeds, the minimum possible two-sided p-value is 0.0020."
      },
      {
        term: "Holm Correction",
        def: "A method for controlling the family-wise error rate when performing multiple statistical comparisons simultaneously. With 20 pairwise comparisons (5 methods × 4 detectors), Holm correction adjusts p-values upward to account for the increased chance of false discoveries. It is less conservative than Bonferroni correction while still controlling the overall Type I error rate. After adjustment, the minimum possible p-value rises from 0.0020 to 0.0391."
      },
      {
        term: "Bonferroni Correction",
        def: "The simplest method for adjusting p-values when making multiple comparisons: multiply each p-value by the total number of comparisons. With 20 comparisons, a raw p-value of 0.002 becomes 0.04 after Bonferroni adjustment. It is conservative — it controls the error rate but at the cost of reduced power to detect real differences. This paper uses the less conservative Holm correction instead, which is strictly more powerful."
      },
      {
        term: "Sensitivity Analysis",
        def: "An experiment that varies the proportion of steady-state operation from 62.5% to 87.0% across five configurations (frequent_cycles, long_transitions, shorter_steady, baseline, rare_cycles) to test whether the phase-conditional violation is robust to changes in the phase-duration distribution. The key finding: the violation ratio scales monotonically with steady-state fraction (from 8.0× to 17.0×), confirming that the finding is not an artefact of a single configuration choice."
      }
    ]
  }
];

// Build document
const children = [];

// Title
children.push(new Paragraph({
  children: [new TextRun({ text: "Glossary of Terms — A Primer", bold: true, font: "Arial", size: 36, color: "1B4F72" })],
  spacing: { after: 80 }
}));
children.push(new Paragraph({
  children: [new TextRun({ text: "Measuring Conformal Prediction Failures Across Operational Phases in Microservice Anomaly Detection", italics: true, font: "Arial", size: 22, color: "555555" })],
  spacing: { after: 200 }
}));
children.push(new Paragraph({
  children: [new TextRun({ text: "This glossary explains every key term and concept used in the paper. Rather than alphabetical order, terms are arranged in the logical sequence a reader needs to follow the argument: from the data, through the models, to the statistical framework, the calibration methods, and finally the validation. Each entry gives enough context to understand why the term matters, not just what it means.", font: "Arial", size: 22, color: "333333" })],
  spacing: { after: 400 }
}));

for (const section of sections) {
  // Section heading
  children.push(new Paragraph({
    children: [new TextRun({ text: section.heading, bold: true, font: "Arial", size: 26, color: section.color })],
    spacing: { before: 360, after: 200 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 1, color: "BBBBBB", space: 4 } }
  }));

  // Build table rows
  const headerRow = new TableRow({
    children: [
      new TableCell({
        width: { size: 2800, type: WidthType.DXA },
        shading: { type: ShadingType.CLEAR, color: "auto", fill: "1B4F72" },
        children: [new Paragraph({ children: [new TextRun({ text: "Term", bold: true, font: "Arial", size: 22, color: "FFFFFF" })], spacing: { before: 60, after: 60 } })]
      }),
      new TableCell({
        width: { size: 7400, type: WidthType.DXA },
        shading: { type: ShadingType.CLEAR, color: "auto", fill: "1B4F72" },
        children: [new Paragraph({ children: [new TextRun({ text: "Explanation", bold: true, font: "Arial", size: 22, color: "FFFFFF" })], spacing: { before: 60, after: 60 } })]
      })
    ]
  });

  const dataRows = section.terms.map((t, i) => {
    const fill = i % 2 === 0 ? "FFFFFF" : "F2F7FB";
    return new TableRow({
      children: [
        new TableCell({
          width: { size: 2800, type: WidthType.DXA },
          shading: { type: ShadingType.CLEAR, color: "auto", fill },
          children: [new Paragraph({ children: [new TextRun({ text: t.term, bold: true, font: "Arial", size: 21 })], spacing: { before: 60, after: 60 } })]
        }),
        new TableCell({
          width: { size: 7400, type: WidthType.DXA },
          shading: { type: ShadingType.CLEAR, color: "auto", fill },
          children: [new Paragraph({ children: [new TextRun({ text: t.def, font: "Arial", size: 21 })], spacing: { before: 60, after: 60 } })]
        })
      ]
    });
  });

  const table = new Table({
    columnWidths: [2800, 7400],
    rows: [headerRow, ...dataRows],
    width: { size: 10200, type: WidthType.DXA },
    borders: {
      top: { style: BorderStyle.SINGLE, size: 1, color: "BBBBBB" },
      bottom: { style: BorderStyle.SINGLE, size: 1, color: "BBBBBB" },
      left: { style: BorderStyle.SINGLE, size: 1, color: "BBBBBB" },
      right: { style: BorderStyle.SINGLE, size: 1, color: "BBBBBB" },
      insideHorizontal: { style: BorderStyle.SINGLE, size: 1, color: "DDDDDD" },
      insideVertical: { style: BorderStyle.SINGLE, size: 1, color: "DDDDDD" }
    }
  });

  children.push(table);
}

const doc = new Document({
  sections: [{
    properties: {
      page: {
        size: { width: 12240, height: 15840 },
        margin: { top: 1080, bottom: 1080, left: 1080, right: 1080 }
      }
    },
    children
  }],
  styles: { default: { document: { run: { font: "Arial", size: 22 } } } }
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync('Glossary_of_Terms_v2.docx', buf);
  const totalTerms = sections.reduce((s, sec) => s + sec.terms.length, 0);
  console.log(`Done — ${totalTerms} terms in ${sections.length} sections`);
});
