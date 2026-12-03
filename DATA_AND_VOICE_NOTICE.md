# Data and voice notice

This work uses the FeruzaSpeech corpus under its
[terms of use](https://huggingface.co/datasets/k2speech/FeruzaSpeech). They permit academic research and internal,
non-commercial use, including training and evaluating TTS models and publishing research findings, but not the
redistribution of the original recordings, transcripts or other dataset materials without written permission. Commercial
use of the corpus or of models trained on it requires a separate commercial licence from the dataset provider. This
repository therefore contains **code and numerical results only**.

## Not included

* audio of any kind: recordings, synthesized speech, listening-test clips;
* trained model weights (F5-TTS and VITS checkpoints) or any other artifact from which the voice could be reproduced;
* corpus transcripts and ASR transcripts of the test sentences;
* personal data of listening-test participants (names, browser information, free-text transcriptions).

## Included

* source code and tests;
* the IDs of the 200 test utterances (`data/test_ids.txt`), so that the same test set can be rebuilt from an
  authorized copy of FeruzaSpeech;
* per-utterance metrics (error counts, speaker similarity, predicted MOS, durations) without any text;
* summary tables and anonymized listening-test ratings (listener IDs L01–L20, group, age, headphones, scores).

## Using the code with other voices

Train only on speech you are licensed to use. The YouTube ingestion and the LLM agent of the original tool are not
part of this release. Do not use the code to imitate a person's voice without their consent, and disclose synthetic
speech as such.

## Third-party terms

To rebuild the corpus and the test set, obtain FeruzaSpeech yourself from its Hugging Face page and accept its terms of
use; the released utterance IDs then identify the same test sentences. Models you train on FeruzaSpeech are bound by
those terms: research and non-commercial use only, unless you hold a commercial licence. The F5-TTS pre-trained weights
and MMS-TTS are licensed CC BY-NC and are likewise for non-commercial use.
