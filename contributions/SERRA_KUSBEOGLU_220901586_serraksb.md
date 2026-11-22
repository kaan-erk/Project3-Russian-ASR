# 👤 Serra Küsbeoğlu — `220901586` — [@serraksb](https://github.com/serraksb)

> **Role:** Evaluation Methodology, Russian Text Normalization & Error Analysis  
> **Status:** ✅ Completed

---

## 📋 Overview of Completed Contributions

Serra completed the evaluation methodology review, validated the Russian Cyrillic text-normalization policy, verified WER/CER metric calculations across all benchmarked systems, and conducted qualitative error analysis on the model predictions.

---

## 🛠️ Key Responsibilities & Deliverables

- **Russian Text-Normalization Policy Verification:**
  - Reviewed and verified the shared normalization pipeline in `src/common.py` to ensure fair scoring across models with different casing and punctuation habits.
  - Confirmed proper Unicode normalization, lower-casing, canonical mapping of `ё` to `е`, punctuation removal, and filtering to valid Russian Cyrillic characters and digits.
- **WER & CER Metric Validation:**
  - Audited the word-level and character-level Levenshtein distance calculations in `scripts/score_predictions.py` and verified unit test coverage in `tests/test_metrics.py`.
  - Cross-checked the consolidated metrics in `results/evaluation.csv` across all 1,936 test utterances (18,096 reference words and 114,037 reference characters).
- **Qualitative Error Analysis Across ASR Families:**
  - Compared prediction outputs (`runs/*/predictions.csv`) across model paradigms:
    - Analyzed why transducer/AED models (`Parakeet TDT 0.6B v3` at **3.34% WER**, `Canary 1B v2` at **7.41% WER**) outperform frame-level CTC models (`wav2vec 2.0 XLSR-53` at **8.03% WER**, `HuBERT` at **53.70% WER**) on Russian morphological endings.
    - Investigated character-level vs. word-level error gaps (e.g., low CER of 1.80% on `wav2vec2-ctc` despite 8.03% WER due to minor single-letter inflection errors).
    - Examined the predictions of `Whisper Small` (14.84% WER) vs. `Whisper Small + Russian LoRA` (15.07% WER) to explain the slight generalization shift after 16 short adaptation steps.

---

## 📁 Related Repository Artifacts

| Artifact / File | Contribution Scope |
| :--- | :--- |
| `src/common.py` | Verification of Russian text normalization rules (`ё` → `е`, Cyrillic filtering) |
| `scripts/score_predictions.py` & `tests/test_metrics.py` | Audit of Levenshtein WER/CER computation and test assertions |
| `results/evaluation.csv` | Verification of final aggregated word and character error counts |
| `runs/*/predictions.csv` | Qualitative inspection of model transcription errors on the test split |
