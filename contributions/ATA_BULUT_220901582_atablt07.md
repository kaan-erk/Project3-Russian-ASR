# 👤 Ata Bulut — `220901582` — [@atablt07](https://github.com/atablt07)

> **Role:** Dataset Provenance, Licensing & Split Integrity Verification  
> **Status:** ✅ Completed

---

## 📋 Overview of Completed Contributions

Ata completed the dataset provenance investigation, Mozilla Common Voice metadata review, open-source licensing verification, and statistical validation of the deterministic speaker-disjoint split for the Russian ASR benchmark.

---

## 🛠️ Key Responsibilities & Deliverables

- **Dataset Provenance & Metadata Audit:**
  - Inspected and verified the raw Mozilla Common Voice 21.0 Russian metadata (`data/metadata/`) and curated split manifests (`data/manifests/train.csv`, `val.csv`, `test.csv`).
  - Confirmed audio file integrity and exact duration measurements across the 20.11-hour corpus (14,040 mono MP3 recordings across 172 unique speakers).
- **Speaker-Disjoint Split Verification:**
  - Validated the deterministic splitting pipeline (`scripts/select_speaker_subset.py` and `scripts/audit_dataset.py` with fixed seed `220901564`).
  - Confirmed **zero speaker overlap** across Train (120 speakers, 9,902 utterances, 14.05h), Validation (26 speakers, 2,202 utterances, 3.04h), and Test (26 speakers, 1,936 utterances, 3.02h) splits.
  - Documented exact text-level overlap statistics (identifying the single verbatim sentence overlap in test and validation while verifying speaker separation).
- **Licensing & Compliance Checks:**
  - Verified **CC0 (Public Domain)** licensing compliance for the Mozilla Common Voice Russian audio corpus and **MIT License** compliance for the repository codebase.

---

## 📁 Related Repository Artifacts

| Artifact / File | Contribution Scope |
| :--- | :--- |
| `data/metadata/` & `data/manifests/` | Metadata review, manifest verification, and split distribution audit |
| `scripts/select_speaker_subset.py` | Verification of fixed-seed speaker grouping parameters |
| `scripts/audit_dataset.py` | Validation of zero speaker leakage and audio duration statistics |
| `LICENSE` & `README.md` | Dataset attribution and CC0 / MIT licensing checks |
