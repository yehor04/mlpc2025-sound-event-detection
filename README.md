# MLPC 2025 — Sound Event Detection Challenge

Course project for **Machine Learning and Pattern Classification (MLPC) 2025** at JKU Linz (course 921PECOMLPV20). 4-person team — *Team Yummy*: Hlib Oshchepkov, Olha Rybak, Yehor Larchenko, Luca Kasian Koren.

## Task

Build a sound event detection (SED) system that predicts the presence/absence of **10 acoustic event classes** (Speech, Dog Bark, Rooster Crow, Shout, Lawn Mower, Chainsaw, Jackhammer, Power Drill, Horn Honk, Siren) in 1.2-second segments of urban audio recordings. Performance is graded by a **custom cost-based metric** with class-specific false-negative penalties.

## Result

| Metric | Value |
|---|---|
| Naive zero-classifier baseline | 110.7 |
| **Our system (final test set)** | **42** |

The cost metric penalises rare-but-critical sound events (e.g., Chainsaw, Siren) more than common ones (e.g., Speech, Dog Bark). A lower number is better. Reduction from 110.7 → 42 represents the value our system added over predicting "no sound" everywhere.

## System architecture

Multi-stage neural SED pipeline:

1. **Dual-branch feature encoder** — audio embeddings (R²⁰⁶) and spectrogram features (R¹⁶⁰) processed by parallel 1D convolutions and linear layers, fused into a R¹⁰²⁴ per-frame vector.
2. **Cost-aware Transformer encoder** — 8 layers, 16 heads, FF=2048, GELU + Dropout. A logarithmic embedding of class-conditioned cost ratios is pre-pended; pooled outputs combine CLS token with multi-head attention pooling into a R²⁰⁴⁸ vector.
3. **Classifier head** — Linear(2048→1024) → GELU → Dropout → Linear(1024→10).
4. **Cost-sensitive loss** that scales BCE per-class by the false-negative cost ratio, biasing learning toward rare-but-important classes.
5. **Per-class threshold optimisation** — search over thresholds in 2-decimal precision on the validation split.

### Augmentation strategies that helped

- Time-axis stretching (zoom factor 1.2) on mel-spectrogram features
- Rare-class duplication (≥3000 positives per class) with Gaussian noise perturbation
- Mixup-style sample combination with logical-OR label merging
- Random channel-band dropout

### Training config

- Optimizer: AdamW, lr 1e-4, exponential decay (γ=0.98 per epoch)
- Batch size 128, 30 epochs

## My contributions

- **Evaluation setup** (§1 of report): file-level stratified train/val/test split (60/20/20) on dominant labels with `random_state=42`, designed to prevent information leakage.
- **Bonus task** (§5): end-to-end fine-tuning of a pre-trained sound event detection model (PretrainedSED, AudioSet-strong checkpoint) on the MLPC dataset — implementation, hyperparameter sweep, comparison against the from-scratch system above.

## Files

- `MLPC2025_Task4_1ab_task.ipynb` — main task notebook (system development)
- `MLPC_Bonus.ipynb` — bonus task notebook (PretrainedSED fine-tuning)
- `MLPC2025_Task4.pdf` — final 6-page team report submitted to the challenge

## Reproduction notes

Audio data and pre-extracted features are not included in this repository (course-provided dataset, redistribution restricted). The notebooks expect the official MLPC 2025 dataset on disk under the structure described in `metadata.csv`.

## Acknowledgements

Course staff: Tara Jadidi, Florian Schmid, Paul Primus (JKU Institute of Computational Perception). The pre-trained SED checkpoints used in the bonus task come from the [PretrainedSED](https://github.com/fschmid56/PretrainedSED) repository.
