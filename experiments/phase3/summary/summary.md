# Phase 3 summary (validation, 5,946 videos)

Generated 2026-12-05 by `scripts/summarize_phase3.py`.

**Baseline (EXP-003 settings, 8,000 videos):** average macro-F1 0.9265; spread 0.29 points. Spread measured from 3 identical runs (highest minus lowest).

A run is **better** if it beats its reference by more than the spread, **worse** if it falls below by more than the spread, otherwise **no real difference**. CNN-GRU runs are compared with the baseline; P3-CNN-ALL with CNN EXP-006, using the CNN-GRU's spread (no CNN seed repeats exist).

| Run | Question | What changes | Train videos | Macro-F1 (95% interval) | vs reference | Verdict | Best epoch | Val - train loss at best |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-003 | spread | none (seed 42), the chosen CNN-GRU | 8,000 | 0.9267 (0.920-0.933) |  |  | 14 of 20 | 0.123 |
| P3-SEED-2 | spread | seed 2 | 8,000 | 0.9249 (0.918-0.931) |  |  | 14 of 20 | 0.109 |
| P3-SEED-3 | spread | seed 3 | 8,000 | 0.9278 (0.921-0.934) |  |  | 14 of 20 | 0.098 |
| P3-LC-4000 | 1 | 4,000 training videos | 4,000 | 0.8876 (0.880-0.896) | -3.89 pts | worse | 20 of 20 | 0.265 |
| P3-LC-16000 | 1 | 16,000 training videos | 16,000 | no results yet |  |  |  |  |
| P3-LC-ALL | 1 | all 23,786 training videos | 23,786 | no results yet |  |  |  |  |
| P3-LR-COSINE | 2 | learning rate lowered to 0 (cosine) | 8,000 | 0.9183 (0.911-0.925) | -0.82 pts | worse | 10 of 16 | 0.061 |
| P3-DROPOUT-05 | 2 | dropout 0.5 at the end (was 0.3) | 8,000 | 0.9294 (0.923-0.936) | +0.29 pts | better | 14 of 20 | 0.057 |
| P3-FRAME-DROPOUT-05 | 2 | dropout 0.5 before the GRU | 8,000 | 0.9319 (0.925-0.938) | +0.54 pts | better | 19 of 20 | 0.122 |
| EXP-006 | reference | none, the chosen CNN | 8,000 | 0.7282 (0.718-0.739) |  |  | 11 of 17 | 0.104 |
| P3-CNN-ALL | fairness | CNN on all 23,786 training videos | 23,786 | no results yet |  |  |  |  |

- **Best epoch:** the epoch with the lowest validation loss (the checkpoint kept). EXP-003's was 14 of 20; later means the model kept improving longer.
- **Val - train loss:** the gap at the best epoch; smaller means less overfitting.
- EXP-003 was trained in three pieces (restarted twice); the Phase 3 runs train in one go.
- Learning curve: `learning_curve.png`.
