# External transfer protocol

Frozen before computing EmoEvent results on 28 November 2026.

Use the Spanish test split from the authors' repository at f55f01c78e77fb2c711b40f3ff6925f605bc5101. Exclude duplicate test IDs and test rows matching any Spanish SemEval text after whitespace cleanup and case folding. Verify the test labels before computing scores. Keep the SemEval checkpoint pairs for seeds 13, 21 and 34, the frozen lexicon and fusion parameters, with no fitting on EmoEvent. Compare the contextual baseline and XHEL within each seed.

The primary endpoint is macro-F1 over anger, disgust, fear, joy, sadness and surprise, conditional on the reference label belonging to one of those classes. Project logits onto those six labels and predict the class with the largest logit. Secondary endpoints are accuracy on that subset and seven-class macro-F1 and accuracy on the full filtered split. For the seven-class results, predict other when all six logits are below zero. Report every seed and the mean paired difference. The primary endpoint describes transfer to single-label social text and coverage of six shared emotions.

## Execution record

Test TSV SHA-256: 663ab54edc987b865ffd98545e87d85e9b75d920f644446d2f4635ea8688badc.

Test rows: 1,656 original, 1,627 eligible, and 830 in the primary six-class analysis. Evaluated all three checkpoint pairs on the RTX 5070 Ti. The primary difference is positive in one of three seed pairs. Seven-class macro-F1 and both accuracy summaries favor the matched encoder on average.

| Metric | Matched encoder | XHEL | Paired mean difference |
| --- | ---: | ---: | ---: |
| macro_f1_six | 0.183165 | 0.183910 | +0.000746 |
| accuracy_six | 0.305622 | 0.300000 | -0.005622 |
| macro_f1_seven | 0.162694 | 0.159544 | -0.003151 |
| accuracy_seven | 0.294407 | 0.289285 | -0.005122 |

Run from the repository root with the project Python environment and CUDA.

    python emoclin/runs/xhel_final_clinical/evaluate_emoevent_transfer.py <checkout>/splits/es/test.tsv --out <metrics.csv>
