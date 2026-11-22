# Russian baseline support

All checkpoints below explicitly support Russian and include an ASR decoding head.

| Required family | Exact checkpoint | Evidence |
|---|---|---|
| MFCC + GMM-HMM | trained locally | Implemented and trained on the project training split |
| CTC encoder | `nvidia/stt_ru_conformer_ctc_large` | Russian Conformer-CTC model card |
| Attention encoder-decoder | `espnet/russian_commonvoice_blstm` | Russian Common Voice ESPnet BLSTM ASR model card |
| Transducer | `nvidia/stt_ru_conformer_transducer_large` | Russian Conformer-RNNT model card |
| wav2vec 2.0 + CTC | `jonatasgrosman/wav2vec2-large-xlsr-53-russian` | Fine-tuned Russian ASR model card |
| HuBERT + CTC | `jonatasgrosman/exp_w2v2t_ru_hubert_s451` | Russian HuBERT ASR model card; loads with `AutoModelForCTC` |
| Whisper | `openai/whisper-small` | Multilingual Whisper checkpoint |
| Canary | `nvidia/canary-1b-v2` | Russian is one of the 25 supported languages |
| Parakeet | `nvidia/parakeet-tdt-0.6b-v3` | Russian is one of the 25 supported languages |
| Qwen3-ASR | `Qwen/Qwen3-ASR-0.6B` | Russian is listed among the supported languages |

Model-card URLs are included in the README and should be checked again if a checkpoint revision changes.
