# Training-only EEG artifact review

The audit inspected all 59,402 scored Fpz-Cz windows from the 18 training participants. It used neither validation waveforms nor validation metrics to set the thresholds. These are screening rules for this recording pool, and positive hits need waveform review.

- **Near-flat signal.** Flag a 30-second window if any of its aligned, non-overlapping 2-second blocks has a peak-to-peak amplitude of 1 µV or less. Two seconds of sub-microvolt-scale variation is a conservative screen for loss of signal. The first percentile of the minimum block range was 15.82 µV, and even the lowest-range examples retain visible variation. No windows met the rule. The flatness plot shows the closest candidates.
- **Large, abrupt excursion.** Flag a window if two adjacent samples differ by at least 280 µV and at least one sample is at least 180 µV from the window median. For this training pool, the 99th percentile of maximum sample-to-sample change was 277.45 µV and the 95th percentile of median-centered peak amplitude was 176.98 µV. Requiring both at the same location screens rapid extremes while avoiding flags for a large gradual deflection alone.
- **Review decision.** The excursion rule flagged 339 windows across the training pool, including only two of the 450 balanced training windows. Both were Wake windows with sharp changes amid ongoing high-amplitude activity. The single-channel plots do not establish that either is a recording artifact. There were too few convincing artifacts in the balanced selection to study cleaning, so zero windows were replaced and only the sampling comparison was run.

The artifact counts CSV breaks out both rules by stage for the full training pool and the balanced selection. The plots show whole windows and local detail.
