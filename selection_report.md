# Ensemble Selection Report

## Method & Honesty Note
- Selection is performed deterministically on the validation window (`d_1886`–`d_1913`, bottom-up `qmean` WRMSSE and bottom-level WSPL).
- Because `d_1886`–`d_1913` was also used for checkpoint selection/hyperparameter comparison during fine-tuning, validation metrics are slightly optimistic. Test-window evaluation (`d_1914`–`d_1941`) is run separately once without re-tuning.
- Pruning rule: drop candidates that fail to beat zero-shot (`WRMSSE=0.7471`, `WSPL=0.4208`) on both metrics or have `|bias_pct| > 5.0%`.
- Greedy forward rule (equal weights, no replacement): accept addition only if WRMSSE improves by ≥ 0.25% relative and WSPL worsens by ≤ 0.25% relative, up to `k=5`.

## Single-Model Validation Results (Bottom-Up)

| model | mode | ctx | scope | val_wrmsse_bu | val_wspl | bias_pct | status |
|---|---|---:|---|---:|---:|---:|---|
| zero-shot | zeroshot | 512 | bottom | 0.7471 | 0.4208 | +1.10% | reference |
| full_lr5e-6_s1000 | full | 512 | all | 0.5961 | 0.4015 | -0.53% | kept |
| lora_r8_lr1e-4_s1000 | lora | 512 | all | 0.6072 | 0.4023 | -0.58% | kept |
| lora_r8_lr5e-5_s1000 | lora | 512 | all | 0.6264 | 0.4049 | -0.89% | kept |
| full_lr1e-6_s1000 | full | 512 | all | 0.6532 | 0.4062 | -1.33% | kept |
| lora_r8_lr1e-5_s2000 | lora | 512 | all | 0.6810 | 0.4080 | -1.47% | kept |
| lora_r16_lr1e-5_s1000 | lora | 512 | all | 0.6908 | 0.4092 | -1.15% | kept |
| lora_r8_lr1e-5_s1000 | lora | 512 | all | 0.7037 | 0.4106 | -0.93% | kept |
| lora_r8_ctx730 | lora | 730 | all | 0.7091 | 0.4073 | -1.43% | kept |
| lora_r8_ctx365 | lora | 365 | all | 0.7152 | 0.4104 | -0.81% | kept |
| lora_r8_bottom_only | lora | 512 | bottom | 0.7354 | 0.4109 | -2.61% | kept |

## Greedy Forward Selection Path

| k | added | val_wrmsse | val_wspl | rel_wrmsse_change | rel_wspl_change |
|---:|---|---:|---:|---:|---:|
| 1 | full_lr5e-6_s1000 | 0.5961 | 0.4015 | +0.000% | +0.000% |

## Final Selected Ensemble
- **Members (k=1, equal weights):** `full_lr5e-6_s1000` (ctx=512)
- **Validation WRMSSE (bottom-up q-mean):** `0.5961` (best single: `0.5961`, zero-shot: `0.7471`)
- **Validation WSPL:** `0.4015` (best single: `0.4015`, zero-shot: `0.4208`)
- **Selection stop reason:** Stopped at k=1: best next candidate `lora_r8_lr1e-4_s1000` gave WRMSSE=0.6007 (+0.774% change) and WSPL=0.4017 (+0.052% change), which did not meet the >= 0.25% WRMSSE improvement threshold.

## Pairwise Diversity Matrix (Mean Squared Difference Between Members' q-means)

| model | lora_r8_lr1e-5_s1000 | lora_r8_lr5e-5_s1000 | lora_r8_lr1e-4_s1000 | lora_r8_lr1e-5_s2000 | lora_r16_lr1e-5_s1000 | lora_r8_ctx365 | lora_r8_ctx730 | lora_r8_bottom_only | full_lr1e-6_s1000 | full_lr5e-6_s1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lora_r8_lr1e-5_s1000 | 0.0000 | 0.0471 | 0.0747 | 0.0094 | 0.0022 | 0.0512 | 0.0319 | 0.0046 | 0.0281 | 0.1035 |
| lora_r8_lr5e-5_s1000 | 0.0471 | 0.0000 | 0.0068 | 0.0190 | 0.0325 | 0.0687 | 0.0638 | 0.0570 | 0.0104 | 0.0290 |
| lora_r8_lr1e-4_s1000 | 0.0747 | 0.0068 | 0.0000 | 0.0398 | 0.0572 | 0.0901 | 0.0866 | 0.0850 | 0.0210 | 0.0151 |
| lora_r8_lr1e-5_s2000 | 0.0094 | 0.0190 | 0.0398 | 0.0000 | 0.0030 | 0.0457 | 0.0330 | 0.0151 | 0.0099 | 0.0656 |
| lora_r16_lr1e-5_s1000 | 0.0022 | 0.0325 | 0.0572 | 0.0030 | 0.0000 | 0.0469 | 0.0303 | 0.0077 | 0.0177 | 0.0845 |
| lora_r8_ctx365 | 0.0512 | 0.0687 | 0.0901 | 0.0457 | 0.0469 | 0.0000 | 0.0670 | 0.0516 | 0.0569 | 0.1126 |
| lora_r8_ctx730 | 0.0319 | 0.0638 | 0.0866 | 0.0330 | 0.0303 | 0.0670 | 0.0000 | 0.0319 | 0.0500 | 0.1148 |
| lora_r8_bottom_only | 0.0046 | 0.0570 | 0.0850 | 0.0151 | 0.0077 | 0.0516 | 0.0319 | 0.0000 | 0.0371 | 0.1141 |
| full_lr1e-6_s1000 | 0.0281 | 0.0104 | 0.0210 | 0.0099 | 0.0177 | 0.0569 | 0.0500 | 0.0371 | 0.0000 | 0.0361 |
| full_lr5e-6_s1000 | 0.1035 | 0.0290 | 0.0151 | 0.0656 | 0.0845 | 0.1126 | 0.1148 | 0.1141 | 0.0361 | 0.0000 |

## Held-Out Test Window Evaluation (`d_1914`–`d_1941`, evaluated once)

| model | test_wrmsse_bu | test_wspl | bias_pct |
|---|---:|---:|---:|
| zero-shot (ctx=512) | 0.7378 | 0.4206 | -2.23% |
| best single (`full_lr5e-6_s1000`) | 0.6953 | 0.4024 | -5.70% |
| ensemble (k=1) | 0.6953 | 0.4024 | -5.70% |
