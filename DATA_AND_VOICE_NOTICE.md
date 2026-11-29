# Data and voice notice

The speaker's voice used in this work is **licensed**. To respect that licence, this repository contains **code and
numerical results only**.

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

FeruzaSpeech, the F5-TTS pre-trained weights (CC BY-NC) and MMS-TTS (CC BY-NC) are distributed under their own terms,
which apply to any model you train or run with them.
