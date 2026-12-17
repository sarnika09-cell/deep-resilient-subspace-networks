# deep-resilient-subspace-networks
Imputation-free tabular classification under missing data using LLM-guided subspaces and reliability-aware self-attention.
Deep Resilient Subspace Networks (DRSN)

## Overview

Conventional machine learning pipelines handle incomplete tabular data by estimating missing values first (via mean, KNN, or iterative imputation), causing downstream classifiers to treat guessed values as ground-truth observations.
Deep Resilient Subspace Networks (DRSN) eliminate conventional inference-time imputation by learning directly from partial observations \((X_{\text{obs}}, M)\) through a 3-stage architecture:
1. Task 1 — Balanced LLM-Guided Subspace Discovery: Partitions the 30 UCI Phishing attributes into 4 complementary semantic views (Transport & URL Identity, Page Structure & Content Links, External Reputation & Domain Trust, and Behavioral & Submission Exploitation), ensuring every subspace combines primary and supporting indicators.
2. Task 2 — Mask-Aware Subspace Representation Learning: Processes observed values and binary missingness masks jointly through residual MLP encoders with a learnable empty_token fallback when an entire subspace is missing, pretrained with mixed MCAR/MNAR masking.
3. Task 3 — Reliability-Guided Self-Attention Fusion: Models cross-subspace dependencies using a Transformer Self-Attention block paired with an adaptive reliability scorer that dynamically weights intact subspaces per sample.

## Experimental Results (UCI Phishing Websites Dataset)

Evaluated across 11,055 samples (30 features) using a stratified 70/15/15 train/validation/test split and multi-seed random masking (n=3 repeats per missingness tier).

1. Robustness Across MCAR Missingness (0% – 90%)


Missingness %	Mean Imputation + LR (Macro-F1)	Global Masked MLP (Macro-F1)	Random Subspaces + Attn (Macro-F1)	DRSN: Balanced LLM + Attn (Macro-F1)	DRSN Accuracy
0% (Clean)
	0.9332	0.9451	0.9555	0.9604	96.08%
20%
	0.8980	0.9049	0.9275	0.9357 (±0.0043)	93.67%
40%
	0.8565	0.8577	0.8802	0.8825 (±0.0027)	88.57%
50%
	0.8198	0.8262	0.8484	0.8522 (±0.0034)	85.73%
60%
	0.7749	0.7856	0.8120	0.8053 (±0.0126)	81.41%
80%
	0.6447	0.6809	0.6961	0.6964 (±0.0063)	71.81%
90%
	0.5242	0.6093	0.5795	0.6111 (±0.0085)	63.31%


2. MAR, MNAR & Block-Subspace Dropout (Module Failure)


Mechanism	Severity	Mean Impute + LR	Global Masked MLP	Random Subspaces	DRSN (Ours)	DRSN ROC-AUC
MAR
	20%	0.9013	0.9075	0.9190	0.9275	0.9848
MAR
	40%	0.8510	0.8542	0.8669	0.8676	0.9561
MNAR
	20%	0.9036	0.9305	0.9368	0.9447	0.9899
MNAR
	40%	0.8478	0.9196	0.9201	0.9270	0.9788
MNAR
	60%	0.7598	0.8809	0.8845	0.8867	0.9521
Block Dropout
	40%	0.8412	0.8445	0.8501	0.8692	0.9418
Block Dropout
	80%	0.6846	0.7143	0.7250	0.7423	0.8316

## Repository Structure

Show Code
Download diagram SVG

## Quickstart

1. Click the Open in Colab badge at the top of this page (or open notebooks/phishing_drsn_pipeline.ipynb).
2. Run Cells 1–6 top-to-bottom and upload Training Dataset.arff (UCI Phishing Websites dataset) when prompted in Cell 1.
3. All checkpoints, CSV tables, and high-resolution plots will be automatically generated and packaged into phishing_drsn_final_package.zip.

author
sarnika p
