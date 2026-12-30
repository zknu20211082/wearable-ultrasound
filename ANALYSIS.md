# Analysis and figure map

## Estimands

For each participant the skill is one minus the ratio of the model mean squared error to the reference mean squared error. The numerator and denominator use identical test observations. The reported estimate is the arithmetic mean of the participant ratios expressed as a gain. The mean participant RMSE uses the square root before averaging over people.

For the original questions, the reach and walking baselines are training-participant phase templates. The distillation estimate is the paired difference between students. The three sign-flip probabilities receive Holm adjustment. The anatomical walking outcome was replaced with an echo-change index after inspection of the available A-mode fields. The later personal, geometric and transport comparisons are exploratory.

## Validation structure

The outer reaching folds are stratified by expertise and the regularization search uses five inner folds. Each phase template gives each contributing training participant equal weight. Five random initializations are averaged at the prediction level. Held-out labels are used only to evaluate each fold. Video predictions from training people enter the distilled target. The held-out video teacher is scored separately.

Within each eligible participant and condition, calibration uses repetitions one through k and evaluation begins at six. Local models centre predictors and targets on the early trajectories only. Selection rotates through early repetitions and includes a no-correction option. The mean of the later trajectories is used exclusively in the descriptive squared-error identity. The signal processing uses whole-record filtering and supplied movement boundaries, so these scores apply to offline estimation.

| Plate | Key scripts | Principal inputs or output tables |
|---|---|---|
| 1 | reach_prepare, reach_models, simple_baselines | Original frame, reaching_qc, ridge.npz, zero_baseline |
| 2 | reach_models, reach_stats | participant_scores, skill_summary, main_contrasts |
| 3 | personal, refinement | personalization, personal_summary, donors, example_traces |
| 4 | refinement | calibration_blocks, refinement_individual, refinement_summary |
| 5 | gait_prepare, replications, gait_calibration, refinement | Processed gait trials, gait_participants, gait_calibration, paired_walking |
| 6 | fascicle_prepare, trigger, fascicle_transfer | TA_source, trigger_qc, TA_transfer, TA_summary |
| S1 | calibration, reach_stats | reaching_qc, seed_scores, skill_summary |
| S2 | personal, refinement | calibration_blocks, refinement_individual, refinement_summary |
| S3 | replications, fascicle_transfer, refinement | gait_summary, day_influence, ankle_participants, TA_summary |

## Reproducibility

The split and resampling seeds are fixed in the scripts. Fitted neural-network predictions may vary slightly between GPU runs. Check sample counts, held-out sets, paired estimates and uncertainty intervals before comparing rounded numbers. A clean rebuild should retain 1,458 reaches, 737 later reaches, 6,097 reference strides, 2,420 matched walking records and 40 ankle trials. The two exact tests enumerate all participant sign patterns in the small matched subsets.

The statistical tables use independent, seeded bootstrap streams. Dot plots use the corresponding stored limits when available. Descriptive plot-only intervals use 10,000 resamples and seed 992. The population-reference and personal-reference error denominators differ by design.
