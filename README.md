# CARE-Fuse and CARE-Lite | Research data and executable models

This archive contains the experiments reported in the article on local calibration and task-specific detection. The first two phases reproduce Tables 1–5. The first estimates transfer costs and fits the logistic branch used by the final score. The second fits the two support vector machines and tests the final model. Only analyses reported in the current manuscript and their dependencies are included.

## Offline checks

Use Python 3.12 on Linux with the versions in requirements.txt. In this directory, run the following commands.

    python -m venv ../care-env
    source ../care-env/bin/activate
    python -m pip install -r requirements.txt
    bash verify.sh

This checks the archive hashes, splits, thresholds, exact paired tests, bootstrap estimates, length analysis and twelve table exports. No model deserialization is required. Only load joblib files from a trusted copy. To refit the three task-specific classifiers offline on the numeric training sets and compare to the saved training margins, run

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python features.py

## Data dictionary

- features/ contains the actual sparse TF–IDF training matrices in SciPy NPZ format and matching ordered CSV files with normalized text hashes, class labels and raw fitting margins. Adapter uses 1,200 texts. Word and Char share 3,600 texts. training.csv records numerical refit discrepancies and in-sample statistics. Training AUC cannot estimate generalization.
- manifest.csv and new_manifest.csv map the transfer and final panels to zero-based source rows. group keeps every source with its variants. hash is the SHA-256 of NFKC-normalized, case-folded, whitespace-collapsed text. human denotes the source record and does not certify authorship. fit, cal and test denote disjoint partitions.
- cal.csv and test.csv store first-phase analysis data. The new_ prefix denotes the second phase. Join labels and scores to manifests by hash. Read scores with round-trip precision. Flags require strict exceedance. cuts.json and new_cuts.json contain full-precision thresholds.
- metrics, flags and paired CSVs document outcomes, conditional uncertainty and paired decisions. In the first phase, old denotes a transferred cutoff and guard the larger cutoff. In the second phase, wins and losses count gained and lost flags relative to each comparator. In new_paired.csv only the Base contrast has joint bootstrap limits. length_scores.csv and by_length.csv support Table 4. The six_error_diagnostic column uses test labels for Table 5 only.
- tables/ contains the exact tabular values. Rates are percentages where marked. pp denotes percentage points. Internal columns Adapter, V52, Char, Dual, DA (or Compact) and V52R correspond to Logistic, Base, Char. SVM, Dual SVM, CARE-Lite and CARE-Fuse. Archived score keys and historical design records remain unchanged to preserve provenance.
- refined.joblib, adapter.joblib and length.joblib are the fitted heads and diagnostic baseline. previous/ contains only dependencies and provenance of the frozen feature extractor, including the original training lock as a record. Its historical file map also names files outside this release. SHA256SUMS covers this release. The local plans are design records, not evidence of public preregistration.

## Raw-text reconstruction and use

The numeric datasets replace redistribution of third-party prose. Respect upstream terms for texts and derived models. The source repositories are

- Nicolai Thorer Sivesind, ChatGPT-Research-Abstracts, https://huggingface.co/datasets/NicolaiSivesind/ChatGPT-Research-Abstracts
- MIMIR SAGE, https://huggingface.co/datasets/bilgehanertan/mimir-sage-paraphrased-arxiv
- SciHRA-Detect, https://huggingface.co/datasets/mithu-ngl/SciHRA-Detect
- MixSet, https://github.com/Dongping-Chen/MixSet

Exact revisions and checksums are recorded in prep.py, newdata.py and previous/data/sources.json. Frozen provenance includes historical screening sources. The frozen models are inputs, not retrained here. To reconstruct the first two text datasets, use a disposable copy in an empty parent directory with g++ supporting C++17. Run python prep.py and python newdata.py with network access, or place research_abstracts-final.csv and data/train-00000-of-00001.parquet in the parent as NicolaiSivesind.csv and bilgehanertan.parquet. Run python predict_final.py --check after reconstruction. For a complete refit of the task-specific stages, use bash rebuild.sh in the disposable copy. It overwrites scores, manifests, locks and models. Compare generated tables with the untouched archive. Checksums apply to the original copy only.

For single-document research inference, use python predict_final.py followed by UTF-8 file paths, each with at least 25 words. The threshold applies to title-conditioned abstracts from this benchmark. It does not establish authorship or misconduct. No rights to third-party content are granted by this archive.

## Validation and controls

The locally recorded design and validation lock concern the third panel. This is a new evaluation of fixed models, not an independent source collection. The first two phases and the subsequent validation use different groups. The first two phases are also used for exploratory controls. All refits use the stated features, seed and hyperparameters. The frozen transformer comparison is documented below.

- validation.py repeats the original deterministic grouping and screening, selects groups at ranks 6700 through 9699 inclusive, checks disjointness and writes validation.csv. later_lengths.csv stores actual word counts in that order. The control cutoffs in new_cuts.json stay fixed. The two partial combinations are computed from saved inputs. validation_metrics.csv reports the estimates, marginal intervals, one-sided risk tests and paired decisions relative to R. validation_ci.csv distinguishes test-only and joint bootstrap estimates. validation_length.csv uses the original length bands.
- rank_check.csv identifies cutoff-setting records and binomial probabilities. six_paired.csv compares the complete score with other detectors after setting six false positives retrospectively. These thresholds are not prospective.
- pair_controls.py uses the frozen fitted vocabularies and the original training and development groups from the pinned SciHRA CSV. Three view files preserve standardized character margins in calibration then test order. CPU logs include scoring. ablation.csv combines character interventions and matched classifier comparisons. Class counts use binary feature presence and smoothing four. Controls that change only C do not change D, X or A.
- matched.csv contains scores of the matched models fitted on the first 600 or all 1800 pairs. matched_cost.csv records CPU seconds excluding vectorization. runtimeD.json and runtimeR.json report warm latency in milliseconds per document and peak resident memory in MiB in separate processes. Machine times vary. The warm prediction code checks its results against the archived scores.
- sage.csv evaluates the two SVMs and fusion on previously studied SAGE texts using the unchanged abstract cutoffs. external.csv contains a descriptive cross-task diagnostic. See https://huggingface.co/datasets/SpeedAI-Lab/SciDet-Bench and the revision and SHA-256 values in external.py. Supply human.parquet and ai.parquet in the parent folder or allow downloads. overlap.csv covers all 32997 source and generated records excluding the separate attack collection. The historical exclusion list matches records in all 292 papers. This diagnostic is not independent. external_by_generator.csv contains flag counts, not rates.
- audit_analysis.py recomputes Tables 6–9 and the added inferential outputs. Run bash verify.sh in the unmodified extraction. For the full computational workflow use bash rebuild.sh in a disposable copy. Extra inputs include the pinned SciHRA CSV under ../public/v5/ and the two SciDet files. Allow time for model scoring. Coefficient fits, wall time and memory can vary across hardware. Verification uses the saved run timings. All data and model rights remain subject to upstream terms.

## Cross-generator transfer and the compact implementation

CARE-Fuse combines 35% domain-adapted hybrid H* (0.20 frozen Hybrid + 0.80 discourse-register margin), 15% Logistic and 50% Dual SVM. CARE-Lite uses 20% Logistic and 80% Dual SVM. Both use strict exceedance of the third-highest calibration score estimated separately on 1500 controls. Run python predict_final.py or python compact.py with paths to UTF-8 text files. The full and compact names describe fixed configurations. Historical design files and internal identifiers predate the names. No claims about authorship should be drawn from a flag.

Tables 10 and 11 use the unattacked RAID release, https://github.com/liamdugan/raid and https://dataset.raid-bench.xyz/train_none.csv (Dugan and colleagues, 2024, https://doi.org/10.18653/v1/2024.acl-long.674). Only academic abstracts are used. The source revision is identified by the file digest in raid_panel.py. Place train_none.csv as ../ax/raid.csv for local reconstruction. Raw input documents are not included. The original RAID split name is train. This panel is used for evaluation only. Prior exposure to the collection is documented in raid_filter.json and the manuscript. The generation task requests an abstract from a title. It differs from the earlier generation task in the length instruction.

- raid_plan.md, raid_lock.json, raid_filter.json and raid_manifest.csv record the design, input checksums, exclusions and source links by identifier. The duplicate screen also requires the previously downloaded public SciHRA source. Original or generated texts are linked by group under one source title.
- raid_margins.csv and probe_test.csv contain scores. raid_flags.csv stores decisions. raid_rates.csv contains exact marginal intervals and operating thresholds. raid_macro.csv gives the paired macro recall difference and percentile intervals, first with fixed cutoffs and then with simultaneous calibration and source resampling. raid_contrasts.csv covers the four secondary paired comparisons. raid_length.csv supplies descriptive strata.
- Rebuilding the frozen DistilBERT comparison requires python -m pip install -r encoder_requirements.txt in addition to requirements.txt. encoder.py uses https://huggingface.co/Xenova/distilbert-base-uncased with pinned revision and hashes. Preload onnx/model_quantized.onnx and tokenizer.json as ../ax/db.onnx and ../ax/tokenizer.json to avoid downloads. encode_parallel.py truncates the graph after the requested hidden layer, verifies equivalence on four inputs and computes one document per inference without padding. The training embeddings are in features/probe.npz, ordered by hash references to new_manifest.csv. probe.joblib stores the fitted logistic head. probe_cal.csv contains scores for the same controls as all comparators. No backbone weights were optimized. The encoder is downloaded separately under its upstream terms.
- For numerical verification use bash verify.sh. The extra transformer packages, downloads and model deserialization are unnecessary for this step. For a new run install both lists of dependencies, supply upstream data as described or allow downloads and use bash rebuild.sh on a separate copy. The model scores and filters are reproducible subject to available upstream versions. Timings are machine specific. The local design records do not certify priority or public registration.

## Separate follow-up on the remaining 418 titles

Table 12 is exploratory and was added after the 700-title results. local_plan.md defines this follow-up. local_run.py confirms the first 700 identifiers and uses the remaining 418 titles, which contributed no outputs or controls to the initial panel. Only the original text scores of the 700 earlier titles determine the new thresholds. local_lock.json binds the design, scores and ordered records. extra_manifest.csv, extra_margins.csv and extra_probe.csv link the 2090 additional rows. local_counts.csv provides the per-generator rates and exact intervals. local_paired.csv reports within-title changes with 10000 bootstrap resamples conditional on the observed cutoffs. local_flags.csv records all decisions. No classifier was refitted during this step. These data cannot establish compliance with the target risk in a new population.
For trusted archives, python probe_check.py refits the logistic head from numeric features and checks its margins. Use python encode_parallel.py for the complete contextual probe workflow. The serial encoder module supplies shared functions.
