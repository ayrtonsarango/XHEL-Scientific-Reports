# Pooled Spanish training with partial annotations

This experiment retains the 11 Spanish SemEval-2018 emotions. The Spanish SemEval-2025 train and development texts contribute supervision for their six shared labels. The remaining five entries are marked unknown, with value −1. Unknown entries contribute no encoder or fusion loss, class-frequency weight, lexical class fit, development F1 count or threshold-fitting count. Lexical vocabulary, IDF and unlabelled NRC scalers are still fit on all texts within their training portion.

## Training

- Reserve official SemEval 2018 and 2025 test texts before joining the two training splits and the two development splits. Remove exact normalized matches, within-split duplicates and empty texts. Retain fully annotated SemEval 2018 rows as the 11-label test.
- Train RigoBERTa-2.0 for four epochs per fit. Use three folds for out-of-fold contextual logits, and then train on the combined training split with seeds 13, 21 and 34. Select each checkpoint by fixed-threshold Macro-F1 on observed development labels. Train the lexical features out of fold inside the training split.
- Fit the affine-only control and the same three residual variants as the six-label run, using the same contextual scores and observed annotations. Freeze the residual variant with the highest mean fixed-threshold development Macro-F1, using the trainer's deterministic order for ties. No test or speech prediction enters model, variant or threshold selection.

## Comparison fixed before scoring

The main text comparison is 11-label Macro-F1 on the reserved SemEval 2018 test at threshold 0.5, paired with (1) the same ensemble and same calibration with its lexical residual set to zero and (2) a separately fitted affine calibration with no lexical input. Also report the raw encoder. Use 3,000 paired row bootstrap replicates for 95% percentile intervals. Report tuned thresholds, six-label SemEval 2025, and six-class EmoEvent as secondary evaluations. For multilabel datasets, also report descriptive Micro-F1, subset accuracy, mean 10-bin per-label ECE and the mean Brier score. SemEval and EmoEvent were examined in earlier experiments, so these are comparisons of new frozen fits on previously used benchmarks.

A text-only overlap audit before scoring identified 16 SemEval 2018 test texts with cosine similarity of at least 0.95 to a pooled train or development text. This uses TF-IDF character 3–5-grams after case-folding and removing links, user mentions and punctuation, for queries of at least 25 characters. Recompute the paired SemEval 2018 metrics excluding those rows as a sensitivity analysis, with the same frozen scores and thresholds. The corresponding EMOVOME audit found zero matches at that cutoff.

The external comparison uses EMOVOME v2, [Zenodo record 10694370](https://zenodo.org/records/10694370). Verify SHA-256 digests before joining the public transcript, label and speaker tables on message ID. Use the manual transcripts and the expert categorical label. Use all 100 speakers as a single external pool because this experiment never trains, tunes or selects on any EMOVOME partition. Filter blank and repeated normalized transcripts and exact matches to earlier benchmark text. Restrict to the six shared emotions, mapping happiness to joy. Macro-F1 uses top-one predictions across those six emotions. Report all six class supports, including any scarce classes. The same two controls apply, with 5,000 paired speaker bootstrap replicates, resampling speakers rather than messages. All results condition on the three trained ensemble members.

On the same EMOVOME examples, a secondary comparison scores the three frozen original XHEL checkpoints and their own matched contextual ensemble. It uses the same resamples and verifies the original branch's exact contribution separately. This provides a historical anchor without selecting a winner from external scores.

Evidence for a general gain requires a positive point estimate and an interval above zero against both matched controls in the two main comparisons. Exact lexical reconstruction must also hold against the actual forward formula for all three checkpoints and all examples scored. Report the full battery regardless of the outcome. A successful speech test would measure transfer to annotated voice-message transcripts. The optional local clinical audit checks score reconstruction and counts fixed-threshold changes relative to the same calibrated encoder. It emits aggregate data only. Any clinical performance claim requires labelled clinical data.

## Reproduction

Use the project Python environment with CUDA and the local RigoBERTa cache. Use the same upstream SemEval 2025 and EmoEvent revisions as the six-label protocol. Use the directory containing the three EMOVOME v2 CSV files as `emovome-v2`. Model weights and source speech data stay outside Git.

```text
python emoclin/runs/xhel_final_clinical/prepare_joint_spanish_benchmark.py track_a joint-data-11 --all-emotions
python emoclin/runs/xhel_final_clinical/train_semeval2025_fusion.py joint-data-11 run-11 --all-emotions --folds 3 --seeds 13 21 34 --save-encoders
python emoclin/runs/xhel_final_clinical/evaluate_pooled_spanish_text.py joint-data-11 run-11 spanish-emoevent-test.tsv --semeval2025-test track_a/test/esp.csv --emovome emovome-v2
```

Add `--clinical emoclin/data/clinical/processed/clinical_turns.csv` to reproduce the audit on the restricted local consultations.

When the original XHEL checkpoints are available under `xhel_final_clinical/checkpoints`, reproduce the historical anchor with:

```text
python emoclin/runs/xhel_final_clinical/evaluate_original_xhel_emovome.py joint-data-11 track_a/test/esp.csv emovome-v2 run-11/original_xhel_emovome_comparison.csv
```

## Results

The filtered training, development and test splits contained 5,549, 861 and 2,850 texts. The three training folds and three complete encoder fits ran on the RTX 5070 Ti. The selected head was the bounded constant residual. The runtime used Python 3.13.14, PyTorch 2.11.0+cu128, transformers 5.2.0, NumPy 2.4.0, pandas 2.3.3, SciPy 1.17.1 and scikit-learn 1.8.0, with RigoBERTa-2.0 cache revision `a429e2b95400b19164138ea31c11a1ca80a646f3`.

| Comparison | Hybrid Macro-F1 | Raw encoder | Same calibration, residual off | Affine-only fit |
|---|---:|---:|---:|---:|
| SemEval 2018, 11 labels, fixed | 0.63752 | 0.62551 | 0.63837 | 0.63954 |
| SemEval 2018, 11 labels, tuned | 0.63450 | 0.63710 | 0.63805 | 0.63494 |
| SemEval 2025, six labels, tuned | 0.82281 | 0.82367 | 0.82312 | 0.82035 |
| EmoEvent, six classes | 0.19181 | 0.19358 | 0.19344 | 0.19401 |
| EMOVOME, six classes | 0.47937 | 0.47336 | 0.44968 | 0.46516 |

The main SemEval 2018 contrast against the affine-only fit was −0.00202 (95% interval −0.00681 to 0.00258). Removing the 16 possible near-duplicates gave −0.00205 (−0.00665 to 0.00257). Fixed exact match accuracy was 0.37860 for the hybrid and 0.37965 for the affine-only fit. Micro-F1 was 0.70325 and 0.70363, respectively.

EMOVOME included 774 messages from 100 speakers. Class counts were 199 anger, 8 disgust, 35 fear, 342 joy, 72 sadness and 118 surprise. The paired gain was 0.02969 (95% speaker-bootstrap interval 0.01262 to 0.04727) over the same calibration with the residual disabled, and 0.01421 (0.000018 to 0.03026) over the separately fitted affine control. Against the raw encoder, the gain was 0.00601 (−0.00954 to 0.02281). The original XHEL scored 0.41863 versus 0.43666 for its own raw encoder, a paired difference of −0.01802 (−0.03799 to −0.00074). The narrow lower bound against the new affine control and the sparse disgust class limit confidence in that contrast.

The maximum ensemble trace error on the 5,319 clinical interventions was 1.2e-6 logits. The lexical residual changed 2,300 fixed label decisions across 1,883 interventions. Those counts measure differences in model outputs. There are no clinical gold labels. The lexical classifiers' intercept had the largest mean absolute contribution across test sets, so the total residual must not be interpreted as text-specific cue evidence alone.

The candidate passed the exactness check and showed a positive external signal against the calibration controls. It did not meet the prespecified general-gain criterion on SemEval 2018. Retain the current manuscript model.

## Exploratory removal of the lexical classifier intercept

Re-run the evaluator with `--lexical-component-ablation`. For the frozen constant-gate head, compare the full lexical correction, the correction with the intercept removed, and the correction consisting of the intercept alone. Keep the encoder and calibrators frozen. Apply the same fixed threshold to multilabel predictions and the same six-class top-one rule to speech and EmoEvent. These ablations remove votes before the bounded nonlinearity. They preserve the distinction between adding text-specific evidence to a fixed contextual model and shifting an emotion's score by a constant. They were defined after observing the main audit and do not change model selection or the primary comparisons.

On EMOVOME, the full hybrid scored 0.47937 and the intercept-only version scored 0.45663. The paired difference was 0.02274 (95% speaker-bootstrap interval 0.00934 to 0.03709). Removing the intercept from the frozen head left 0.46504, close to the independent affine control (0.46516). On SemEval 2018, the intercept-only version scored 0.64014 and the features-only version scored 0.62975. On SemEval 2025, the intercept-only version outscored the full hybrid by 0.00370 (95% interval 0.00020 to 0.00757). The input-dependent residual therefore contributed to the full head's performance on these speech messages, while the same residual did not improve the fixed-threshold SemEval results. This compares frozen components, so it does not estimate what a refitted intercept-free head would achieve.

## Refit with an empty-text reference

Freeze the original pooled encoders and the separately fitted affine calibrator. Remove the two lexical classifiers' intercepts and subtract their empty-text group scores before fitting the new residual. Five lexical training folds and the three existing contextual OOF folds supply training evidence. The same residual weights are shared by the three members. The eight candidates vary the active feature groups (NRC and surface cues, or all four groups), use of a Gaussian envelope around the calibrated score, and coefficient penalty. They minimize masked binary cross-entropy plus an L2 term. Fixed-threshold development Macro-F1 selects the highest-scoring lexical candidate, with cross-entropy as a tiebreaker. The affine control remains a separate benchmark.

The empty-text reference has exactly zero correction. With the contextual score fixed, the adjustment is a bounded tanh of a sum of group votes. Multiplying the votes by the common tanh-to-input ratio gives exact straight-line integrated contributions. The limit at zero preserves any cancelling signed contributions. The maximum checked prediction reconstruction error across the three seeds was 3.0e-7 logits.

Development selected the NRC and surface variant with no Gaussian envelope and L2 penalty 0.10. Its Macro-F1 was 0.65945 versus 0.66493 for the frozen affine control. On SemEval 2018 it scored 0.63591 versus 0.63954 (paired difference −0.00363, 95% interval −0.01093 to 0.00316). On EMOVOME it scored 0.46339 versus 0.46516 (difference −0.00177, interval −0.00959 to 0.00476). These are exploratory comparisons on already examined benchmarks.

## Unseen subtitle stress test

Compare the frozen full hybrid and centered refit against the shared raw encoder and independently fitted affine control on XED Spanish projections, upstream revision `76666d251f147cf518071bef4f8415dab6b96115`. Also compare the full hybrid against its own calibration with lexical input disabled. Keep the eight common labels, use the fixed zero logit threshold and resample source films 3,000 times for paired intervals. Remove blank or overlapping texts, ambiguous labels, and subtitles without a unique film match in the upstream alignment metadata. Use the first clean original-case text for each normalized key. No aspect of training or selection uses XED. XED is a test of transfer to subtitles with labels projected from aligned subtitles, so it cannot establish performance on direct Spanish annotations.

On 10,902 subtitles from 50 films, the raw encoder scored 0.33996 and the affine-only model scored 0.37196. The full hybrid scored 0.36866, a difference of −0.00330 versus the affine model (95% film-bootstrap interval −0.00588 to −0.00077). The centered refit scored 0.35859, a difference of −0.01337 versus the same affine control (interval −0.01636 to −0.01007). Both hybrids beat the raw encoder. The independently fitted calibration accounts for that apparent advantage in this transfer setting.

```text
python emoclin/runs/xhel_final_clinical/refit_centered_lexical.py joint-data-11 run-11 track_a/test/esp.csv emovome-v2 run-11/centered_refit
python emoclin/runs/xhel_final_clinical/evaluate_xed_transfer.py joint-data-11 run-11 track_a/test/esp.csv xed-repo
```

## Refit for the fixed decision threshold

Repeat the eight centered candidates with masked binary cross-entropy plus half of a soft Macro-F1 loss. A sigmoid with slope four approximates the zero-logit decision threshold. The affine-only calibration is refit first on the same contextual OOF logits with the same objective. It is then frozen for all lexical candidates and the paired control. The eight candidates otherwise use the same lexical folds, parameters and selection rule. Development selected NRC and surface cues with the Gaussian gate and L2 penalty 0.01. The selected candidate scored 0.65336 versus 0.64434 in development.

The evaluation gave 0.63519 versus 0.63886 for the matched affine control on SemEval 2018 (paired difference −0.00368, 95% interval −0.00829 to 0.00085), and 0.45678 versus 0.45126 on EMOVOME (difference 0.00553, interval −0.00357 to 0.01593). The maximum trace error was below 4.5e-7 logits. The improvement observed in development did not carry through to the two evaluation benchmarks.

## External check against human intensity rankings

Use the original Spanish files of Navas Alejo, Badia and Barnes ([paper](https://aclanthology.org/2020.peoples-1.14/), upstream revision `ff16ad403f00e8743c927c4454cef9bd92408617`). Each of the six emotion files has 342 scores ranging from −1 to 1. Normalization identifies 12 repeated text keys with two records each. Remove both records for each repeated key and protect all SemEval splits, leaving 318 distinct common texts. The source selected tweets with emotion search terms, so this result applies to that sample.

Predict all six intensities with the existing logits, without fitting on the source. Average the six per-emotion Spearman correlations, and resample tweets jointly across labels 5,000 times with ranks recalculated in each replicate. A shared positive affine transform preserves ranking apart from finite-precision ties. This examines input-dependent ordering without using the original classification thresholds. The full hybrid averaged 0.58251 versus 0.58293 for its matched control. The centered BCE candidate gave 0.57438 versus 0.58290 (difference −0.00852, 95% interval −0.01512 to −0.00213). The decision-trained centered candidate gave 0.58395 versus 0.58295 (difference 0.00100, interval −0.00020 to 0.00220). The interval includes zero and this ranking evaluation is separate from multiclass or multilabel classification.

```text
python emoclin/runs/xhel_final_clinical/refit_centered_lexical.py joint-data-11 run-11 track_a/test/esp.csv emovome-v2 run-11/decision_refit --decision-objective
python emoclin/runs/xhel_final_clinical/evaluate_spanish_intensity.py joint-data-11 run-11 track_a/test/esp.csv intensity-repo/dataset/es/original/test
```

## Direct sparse lexical residual

Train the feature coefficients against the calibrated contextual OOF logits. This removes the separate lexical classifiers and trains each feature only through the hybrid prediction objective. Fit word unigram and bigram TF-IDF, character 3–5-gram TF-IDF and the three cue groups (NRC counts and coverage, negated NRC counts, and surface cues) using the pooled training text. Subtract the empty-input value for each dense cue. The vocabulary contains no held-out examples. No supervised feature transform is fitted ahead of the residual.

Fit eight heads on CUDA for each of two objectives, masked BCE and masked BCE plus soft Macro-F1. Compare the three cue groups with all five groups, with and without the Gaussian envelope, at two L2 penalties. Freeze the same independently fitted affine calibration in the hybrid and control. Select the candidate by fixed-threshold development Macro-F1, with BCE as the tiebreaker.

The decision-oriented candidate used all five groups, a constant gate and penalty 0.003. It scored 0.64028 versus 0.63954 for the calibrated encoder on SemEval 2018 (difference 0.00074, 95% interval −0.00612 to 0.00710). On EMOVOME it scored 0.46039 versus 0.46516 (difference −0.00477, interval −0.02600 to 0.01259). The BCE candidate used the three cue groups, Gaussian attenuation and penalty 0.03. It scored 0.63878 on SemEval and 0.45877 on EMOVOME. These comparisons use previously examined evaluation sets and do not establish a reliable gain over the calibrated control.

Every audited score can be recovered from the group contributions on the three members. Maximum reconstruction error was 4.2e-7 logits. Independently verified feature-by-feature reconstruction for both saved heads on four synthetic probes, including an empty string, negated fear and explicit joy and surprise cues. The empty input produced exactly zero contribution. The two logit terms with the contextual score frozen are also exact for individual active features.

```text
python emoclin/runs/xhel_final_clinical/train_direct_lexical_residual.py joint-data-11 run-11 track_a/test/esp.csv emovome-v2 run-11/direct_residual --decision-objective
python emoclin/runs/xhel_final_clinical/train_direct_lexical_residual.py joint-data-11 run-11 track_a/test/esp.csv emovome-v2 run-11/direct_residual_bce
```

## Lexical evidence from an additional domain

Fit separate lexical classifiers on the eight shared Spanish XED emotion projections. Remove exact normalized matches to every available SemEval split and to the EMOVOME and Spanish-MEACorpus text before the subtitle fit. XED is training data in this experiment and is excluded from evaluation. The lexical branch may use either the SemEval classifier groups, the XED classifier groups or the two concatenated. Train SemEval lexical input out of fold and center each group on its empty-text output. Supply zero XED votes for labels absent from XED. Keep the encoders and independent affine calibration fixed.

Fit four CUDA heads per family using masked BCE, two L2 penalties and either a constant or a Gaussian gate. Select a head from the SemEval-only family and a separate head from the two families with XED. Use fixed-threshold development Macro-F1 with BCE as tiebreaker. Compare both heads against the same affine-only model. Report the auxiliary model's paired difference against the SemEval-only head as a direct check of the value of the added source. The external metrics use the six shared classes of EMOVOME and five classes in the official Spanish-MEACorpus test, with bootstrap resampling by speaker and video, respectively. These evaluation corpora were examined in earlier experiments.

```text
python emoclin/runs/xhel_final_clinical/train_auxiliary_subtitle_lexical.py joint-data-11 run-11 track_a/test/esp.csv emovome-v2 meacorpus-v1.csv xed-repo run-11/auxiliary_xed
```

The selected auxiliary head used XED alone, a constant gate and L2 penalty 0.10. It raised fixed SemEval Macro-F1 from 0.63647 to 0.63802 relative to the best SemEval-only lexical head and raised EMOVOME from 0.46633 to 0.46886. Both intervals included zero. The independently calibrated encoder scored 0.63954 and 0.46516, respectively. On Spanish-MEACorpus (628 transcripts from 493 videos), the auxiliary head scored 0.43617 versus 0.46267 for the affine control (paired difference −0.02650, 95% interval −0.05201 to −0.00479). Maximum explanation reconstruction error was 3.6e-7 logits. This auxiliary source did not provide a reliable gain.

## Full original XHEL audit and matched recalibration

Reconstruct all five lexical group contributions and the empty-input offset from the actual frozen stage-two heads for all 20 original SemEval runs. The three initially shipped seeds include their own input standardizer parameters. For the remaining runs, reconstruct the training-only standardizer and use the head constants from the 20-seed trainer. Compare the reconstructed logits to the archived model outputs and check the sign of each of the 627,880 decisions.

Fit unweighted and class-weighted positive affine maps on the saved original RigoBERTa OOF training logits. Weight each positive BCE term by the square root of negative-to-positive prevalence for its emotion. Compare the original XHEL output with the raw and independently calibrated text controls. Also apply each fitted map to both XHEL and the encoder and repeat the matched comparison. The affine scale multiplies every lexical attribution and the empty-input term. The bias cancels from the lexical correction. Both calibrated traces were checked directly.

| Fixed-threshold SemEval, 19 noncollapsed runs | XHEL | Matched or comparison control | Difference |
|---|---:|---:|---:|
| Original scale, raw encoder | 0.61209 | 0.60714 | +0.00494 |
| Original XHEL, class-weighted affine encoder | 0.61209 | 0.62957 | −0.01748 |
| Shared class-weighted affine mapping | 0.63204 | 0.62957 | +0.00247 |
| Shared unweighted affine mapping | 0.59034 | 0.58398 | +0.00635 |

For the shared class-weighted map, the paired bootstrap interval excluding seed 404 is [0.00145, 0.00359], with gains in 17 of 19 runs. Across all 20 runs the difference is +0.00935 [0.00172, 0.02372], with gains in 18 runs. For thresholds selected per label on development, the noncollapsed weighted difference is +0.00156 [−0.00052, 0.00356]. The weighted XHEL has slightly higher ECE than its weighted control (0.06819 versus 0.06672 among noncollapsed runs). The unweighted calibrated XHEL has lower ECE than its own control (0.01619 versus 0.01660), with lower absolute fixed-threshold Macro-F1 than the weighted operating point. The stronger fixed-threshold result is a retrospective comparison on the original SemEval test. The full audit reproduced every archived fixed decision, with maximum archive error 1.43e-6 logits and maximum calibrated trace closure error 9.50e-7 logits.

On Spanish-MEACorpus, the class-weighted XHEL scored 0.44308 versus 0.43012 for its matched encoder (paired difference +0.01297, 95% video-bootstrap interval +0.00058 to +0.02628). On EMOVOME it scored 0.44280 versus 0.44721 (difference −0.00441, interval −0.02392 to +0.01739). The unweighted matched results were +0.01304 [+0.00508, +0.02221] on Spanish-MEACorpus and −0.00129 [−0.01500, +0.01225] on EMOVOME. The calibration parameters come entirely from original OOF training logits. Both speech evaluations reuse previously observed benchmarks, so the weighted variant's external results are retrospective. The two corpora give different conclusions about the size and direction of transfer.

```text
python emoclin/runs/xhel_final_clinical/verify_original_20_seed_audit.py --emovome emovome-v2 --meacorpus meacorpus-v1.csv
```

## Seed 404 replication

The original 404 run is included in the 20-seed benchmark. The 19-seed result is a sensitivity analysis for the original encoder's all-negative predictions at threshold 0.5. We repeated seed 404 on the RTX 5070 Ti in a fresh output directory. Both final stages were retrained using the original splits, training procedure, shared out-of-fold inputs and lexical bundle. All four encoder epochs produced finite scores and zero positive predictions on validation. The archived and repeated runs gave the same fixed and tuned Macro-F1 for both models. The Windows System log around the archived run contained no matching restart, graphics-driver or hardware warnings. This check cannot rule out every past machine fault. The clean repetition shows the observed outcome can occur without an interruption.

Run `python emoclin/runs/xhel_final_clinical/rerun_original_seed.py 404 NEW_OUTPUT_DIRECTORY` from the project root. See `original_full_audit/seed_404_replication.csv` for the comparison with the original. The repeat is a reproducibility check, not a new independent seed.


