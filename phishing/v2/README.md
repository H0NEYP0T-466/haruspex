# HARUSPEX V2 experiment

Run [the standalone notebook](haruspex-v2.ipynb) on a Kaggle GPU with `sid321axn/malicious-urls-dataset` attached. The notebook needs no internet connection and never visits a sample. To submit from the repository root, set the account in [kernel metadata](kernel-metadata.json) and run `kaggle kernels push -p phishing/v2`. The notebook exports `haruspex-v2.zip`. Use the installer described in the project README. V1 weights remain available for rollback by reinstalling the V1 archive.

## Research question

Does increasing the sampling frequency of less common URL classes help detect phishing on previously unseen domain groups? Phishing accounts for about 14% of the training data. An increase in phishing recall can come at the cost of more false alarms. We track both.

### Protocol

1. Repeat the V1 cleaning and group split with seed 42. Reserve the V1 validation and test groups. The test data has already been used for V1 reporting, so the comparison is a regression benchmark. A fresh, time-separated dataset would be needed for an independent estimate of deployment performance.
2. Within the training partition, use three stratified group folds. Retrain the same CNN from scratch for six epochs per fold and sampling setting. Use matching initialization seeds across settings. Stratification is approximate since a domain group cannot be split.
3. The control shuffles each example once per epoch. Weighted runs sample with replacement, using a weight of `count[class] ** (-alpha)` computed inside the training fold. Alpha 0.5 partially balances classes. Alpha 1 gives each class equal expected representation. Weighted sampling can repeat minority examples and skip majority examples. Only training batches are resampled.
4. Rank the two weighted settings by mean fold score, 60% macro F1 and 40% phishing F1. The unweighted setting is a control. Transfer the chosen exponent to three neural candidates. Fit XGBoost and CatBoost as unweighted reference models. Cross-validation covers the CNN sampling experiment only.
5. On validation groups, compare individual neural models and equal averages of their score vectors. Multiply the phishing score by a validation-selected factor and renormalize. Prefer candidates with at least 70% phishing precision and at most 5% of benign examples flagged as any threat. If no candidate qualifies, use the best unconstrained score. These scores are uncalibrated.
6. Evaluate the chosen configuration on the original grouped test set. Separately, train a CNN on a stratified random split of development data to measure sensitivity to the evaluation protocol. This diagnostic shares domain groups between partitions and is excluded from model selection.

The byte transformer groups four bytes at a time before two attention layers. The hybrid uses convolutions and pooling to learn local patterns before contextual attention. Both read the same normalized URL bytes as V1. The models are trained from scratch.

## What URLBERT-Tiny-v5 documents

The [author's model card and inference code](https://huggingface.co/CrabInHoney/urlbert-tiny-v5) describe a six-layer DistilBERT architecture with 768 hidden units, 12 heads, a 19,996-token vocabulary and about 58.2 million parameters. The author trained the encoder with masked language modeling, text generation, token classification and multiclass classification. They report no knowledge distillation or initialization from the original DistilBERT checkpoint.

For downstream datasets, the author froze the encoder. The example takes the first token representation through a dense layer, batch normalization, ReLU, dropout and a final classifier. The reported four-class result is 99.82% accuracy and 0.9965 macro F1. The card does not specify enough detail about the split, domain overlap, deduplication or pretraining exposure to reproduce that comparison. It provides no controlled ablation for attributing the score to any single choice. No paper specific to this checkpoint was located.

The released Kaggle head was already trained on this dataset. Using it directly on HARUSPEX test groups could expose the evaluation to examples previously seen by that head. It is excluded from model selection. A clean follow-up would require a documented pretraining corpus and an independent test period.

### Related research

Li et al., [Continuous Multi-Task Pre-training for Malicious URL Detection and Webpage Classification](https://arxiv.org/html/2402.11495v2), describe a separate urlBERT model. They first teach the encoder to identify reordered and substituted tokens, then add masked prediction, contrastive learning and virtual adversarial training. The design separates tasks that can interfere with one another. It motivates testing context-sensitive URL encoders. HARUSPEX V2 uses supervised byte models and does not reproduce that pretraining pipeline.
