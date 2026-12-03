# Decoding latency: approach and references

Code: `src/latency.py` (bootstrap section), `scripts/latency_bootstrap.py`,
`scripts/plot_latency.py`. Started with the EEG feature decoding
(`--analysis feature`); the same code runs the ROI, stream and back-to-back analyses.

## Primary analysis: participant-bootstrap onset (Cichy/Isik/Dima)

This is the standard used in the M/EEG decoding literature this work builds on
(Cichy et al., 2014; Isik et al., 2018; Dima et al., 2022).

1. **Group time course.** Each EEG participant's held-out R^2 minus the mean of
   that participant's refit permutation null, averaged over participants. The
   group null is the mean, over participants, of each shuffle (the same shuffles
   are used for every participant), minus the same participants' mean null.
2. **Significance.** One-tailed permutation test at every time point, then
   cluster-mass correction over time (cluster-forming p < .05, cluster p < .05),
   as in Dima et al. (2022). Cichy et al. (2014) used a stricter cluster-forming
   threshold (p < .001).
3. **Onset.** The first time point of the first significant cluster that reaches
   0 ms. A cluster that begins before 0 ms keeps its own start instead of being
   clipped to 0, and clusters that end before 0 ms are ignored.
4. **Peak.** The time of the maximum of the smoothed (11-sample, 27.5 ms) group
   curve in 0–1000 ms. Peak latency is reported only descriptively: Isik et al.
   (2018) found its 95% CIs "on average over 400 ms larger than onset times" and
   restricted inference to onsets. Our multi-bump feature curves (e.g.
   communication: onset 225 ms, peak 565 ms) show the same problem.
5. **Uncertainty.** 1000 bootstrap samples of EEG participants, drawn with
   replacement. In each sample the *entire* analysis (group curve, permutation
   null, cluster correction, onset) is redone, following Cichy et al. (2014):
   "For each bootstrap sample, we repeated the exact data analysis as the
   original data (including the permutation tests)". The 95% CI is the 2.5th to
   97.5th percentile. Dima et al. (2022) did the same with 90% CIs.
   - Sample *b* is seeded by *b*, so every feature, ROI and analysis draws the same
     participants in a given sample, and the latencies are paired.
   - Samples in which a feature has no significant cluster are left out of its CI,
     and the fraction they make up is reported (`frac_none`).
   - Latencies are reported only for effects that are significant in the full
     sample.
6. **Comparing two features.** Within each bootstrap sample, take the onset
   difference A − B. The difference is significant if its 95% CI excludes 0
   (Isik et al., 2018, following Cichy et al., 2016). The two-sided bootstrap p
   is 2·min(P(d ≤ 0), P(d ≥ 0)), floored at 1/n and Benjamini–Hochberg corrected
   within each set of pairs.

## How to report it

Cluster-based permutation tests control the error rate for the *existence* of
an effect, not for its *timing*. A cluster's start is therefore not an inferential
claim about when the effect begins (Sassenhagen & Draschkow, 2019), and it is
biased (Rousselet, 2025). So:

- Describe clusters descriptively, e.g. "a cluster extended from approximately
  225 to 310 ms".
- Make timing claims from the bootstrap onset distribution and the paired
  bootstrap differences, not from a single cluster edge.
- Onsets depend on signal-to-noise: a weaker effect crosses threshold later. A
  later onset for a weakly decodable feature (communication, arousal) can
  reflect lower SNR rather than later processing. Address this explicitly (see
  the robustness checks below).

Draft wording for the manuscript:

> Cluster-based tests establish the presence of an effect but not its precise
> latency (Sassenhagen & Draschkow, 2019). We therefore estimated onset
> latencies and their uncertainty by repeating the full cluster-corrected
> analysis in 1000 bootstrap samples of participants (Cichy et al., 2014; Dima
> et al., 2022), and tested latency differences between features using paired
> bootstrap differences. Cluster-sum onset estimates are biased, but this bias
> is comparable across conditions estimated the same way and is small relative
> to alternative mass-univariate methods (Rousselet, 2025).

## Robustness checks (planned)

- **Per-participant change-point onsets (Rousselet, 2025).**
  1. Estimate an onset in each participant with binary segmentation on the
     time course of the test statistic.
  2. Use a group quantile (median, or the 0.2 quantile) as the group onset.
  3. Get CIs from a hierarchical bootstrap.
  4. Compare conditions with paired participant onsets.

  This only works when single-participant effects are clear, so first check
  that our single-participant R^2 curves support it. R code:
  https://github.com/GRousselet/onsetsim
- **SNR control.** Check that the onset ordering holds once decodability is
  equated, e.g. with matched-amplitude criteria or the 50 ms window analysis
  (`plot_feature_decoding.load_latency`).

## Why not the jackknife (Miller et al., 1998)

The jackknife scores the latency on leave-one-out group averages, with a fixed
percentage of each curve's own peak as the onset criterion. Its SE formula and
t-test were developed for ERP components (LRP, N2pc, P3), where each curve has
one large, clean peak (Miller et al., 1998; Kiesel et al., 2008; Smulders, 2010).
Our decoding curves have low SNR and several peaks, so leaving out one
participant can change which peak is the maximum. The percent-of-peak criterion
then jumps, which gave the unstable results we saw. Other points against it:

- Kiesel et al. (2008) already advise against jackknifing peak-based measures.
- Liesefeld (2018) notes that percent-amplitude onsets need a well-defined peak.
- Rousselet (2025) notes that such methods "require that an effect has already
  been detected" and "depend on potentially subjective peak identification".

The jackknife code (`scripts/latency_jackknife.py`, jackknife section of
`src/latency.py`) is kept for reference only.

## References (BibTeX)

```bibtex
@article{cichy2014resolving,
  author  = {Cichy, Radoslaw Martin and Pantazis, Dimitrios and Oliva, Aude},
  title   = {Resolving human object recognition in space and time},
  journal = {Nature Neuroscience},
  year    = {2014},
  volume  = {17},
  number  = {3},
  pages   = {455--462},
  doi     = {10.1038/nn.3635}
}

@article{cichy2016similarity,
  author  = {Cichy, Radoslaw Martin and Pantazis, Dimitrios and Oliva, Aude},
  title   = {Similarity-Based Fusion of {MEG} and f{MRI} Reveals Spatio-Temporal Dynamics in Human Cortex During Visual Object Recognition},
  journal = {Cerebral Cortex},
  year    = {2016},
  volume  = {26},
  number  = {8},
  pages   = {3563--3579},
  doi     = {10.1093/cercor/bhw135}
}

@article{isik2018fast,
  author  = {Isik, Leyla and Tacchetti, Andrea and Poggio, Tomaso},
  title   = {A fast, invariant representation for human action in the visual system},
  journal = {Journal of Neurophysiology},
  year    = {2018},
  volume  = {119},
  number  = {2},
  pages   = {631--640},
  doi     = {10.1152/jn.00642.2017}
}

@article{dima2022social,
  author  = {Dima, Diana C. and Tomita, Tyler M. and Honey, Christopher J. and Isik, Leyla},
  title   = {Social-affective features drive human representations of observed actions},
  journal = {eLife},
  year    = {2022},
  volume  = {11},
  pages   = {e75027},
  doi     = {10.7554/eLife.75027}
}

@article{dima2018spatiotemporal,
  author  = {Dima, Diana C. and Perry, Gavin and Messaritaki, Eirini and Zhang, Jiaxiang and Singh, Krish D.},
  title   = {Spatiotemporal dynamics in human visual cortex rapidly encode the emotional content of faces},
  journal = {Human Brain Mapping},
  year    = {2018},
  volume  = {39},
  number  = {10},
  pages   = {3993--4006},
  doi     = {10.1002/hbm.24226}
}

@article{sassenhagen2019cluster,
  author  = {Sassenhagen, Jona and Draschkow, Dejan},
  title   = {Cluster-based permutation tests of {MEG/EEG} data do not establish significance of effect latency or location},
  journal = {Psychophysiology},
  year    = {2019},
  volume  = {56},
  number  = {6},
  pages   = {e13335},
  doi     = {10.1111/psyp.13335}
}

@article{rousselet2025cluster,
  author  = {Rousselet, Guillaume A.},
  title   = {Using cluster-based permutation tests to estimate {MEG/EEG} onsets: How bad is it?},
  journal = {European Journal of Neuroscience},
  year    = {2025},
  volume  = {61},
  number  = {1},
  pages   = {e16618},
  doi     = {10.1111/ejn.16618}
}

@article{liesefeld2018estimating,
  author  = {Liesefeld, Heinrich R.},
  title   = {Estimating the Timing of Cognitive Operations With {MEG/EEG} Latency Measures: A Primer, a Brief Tutorial, and an Implementation of Various Methods},
  journal = {Frontiers in Neuroscience},
  year    = {2018},
  volume  = {12},
  pages   = {765},
  doi     = {10.3389/fnins.2018.00765}
}

@article{miller1998jackknife,
  author  = {Miller, Jeff and Patterson, Tui and Ulrich, Rolf},
  title   = {Jackknife-based method for measuring {LRP} onset latency differences},
  journal = {Psychophysiology},
  year    = {1998},
  volume  = {35},
  number  = {1},
  pages   = {99--115},
  doi     = {10.1111/1469-8986.3510099}
}

@article{kiesel2008measurement,
  author  = {Kiesel, Andrea and Miller, Jeff and Jolic{\oe}ur, Pierre and Brisson, Benoit},
  title   = {Measurement of {ERP} latency differences: A comparison of single-participant and jackknife-based scoring methods},
  journal = {Psychophysiology},
  year    = {2008},
  volume  = {45},
  number  = {2},
  pages   = {250--274},
  doi     = {10.1111/j.1469-8986.2007.00618.x}
}

@article{smulders2010simplifying,
  author  = {Smulders, Fren T. Y.},
  title   = {Simplifying jackknifing of {ERPs} and getting more out of it: Retrieving estimates of participants' latencies},
  journal = {Psychophysiology},
  year    = {2010},
  volume  = {47},
  number  = {2},
  pages   = {387--392},
  doi     = {10.1111/j.1469-8986.2009.00934.x}
}
```
