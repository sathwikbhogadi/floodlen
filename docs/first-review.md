# First real-data review

One epoch on 5,296 training patches, with 704 validation patches from separate events (497 and 518), from the first downloaded training shard. Full validation: IoU 0.6700, precision 0.7596, recall 0.8504, F1 0.8024, at threshold 0.5. This is a development result, not a published benchmark reproduction or Himalayan evaluation.

The local review gallery shows the first eight exported validation patches, all event 497. It is not a representative sample. Patch 000402 captures a large labelled area with IoU 0.8389; boundary overprediction remains. Patches 000404 and 000407 miss all labelled flood pixels (891 and 2,665 respectively). Patch 000403 has 1,368 false positives and 1,136 true positives, demonstrating overprediction. Patch 000401 has neither reference nor predicted flood, making flood IoU undefined rather than 100%.

Before/after radar channels were checked for accidental duplication on four exported patches: they differ. Visual display uses a shared per-patch percentile stretch and cannot establish acquisition geometry or label correctness.

Next: compute per-event validation metrics, inspect a broader selection from both events, verify preprocessing and acquisition metadata, and compare against a simple radar baseline. Use event-balanced sampling and longer training only after these checks. Keep the official test split untouched for final evaluation. No conclusions about terrain-specific failure causes can be drawn from these eight patches alone.

## Full per-event evaluation

All 704 validation patches were evaluated with the saved checkpoint. Event 497 (398 patches): IoU 71.08%, F1 83.10%. Event 518 (306 patches): IoU 55.57%, F1 71.44%. Equal-event mean IoU is 63.33%, lower than pixel-aggregate IoU 67.00%. Event 518 is the priority for the next qualitative review. Single-patch inference differs by a few boundary pixels from batched validation due to numerical computation; aggregate scores agree to rounding.

The fixed dual-band drop heuristic reached only 0.019% aggregate IoU and missed nearly all reference flooding. It is not a competitive baseline. Its threshold scales raw changes by global training standard deviations, making radiometric distributions and temporal alignment important unresolved questions. Do not interpret this comparison as beating a tuned radar method. Next verify units, examine change distributions on training data, and design a suitable training-calibrated baseline before further claims.
