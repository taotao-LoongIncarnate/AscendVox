# English diagnostic material

This optional offline check uses OpenAI Whisper Tiny.en as converted by SYSTRAN to CTranslate2.
The exact repository, commit and original model checksum are recorded in `demo/source.json`.
The public model card declares MIT. See `licenses/OpenAI-MIT.txt` and the
[conversion repository](https://huggingface.co/Systran/faster-whisper-tiny.en).

The four short, original test phrases are synthesized during packaging with FFmpeg's
Flite audio source and the CMU voices slt and rms. Their PCM hashes are pinned in the
order and checked before comparing hypotheses. See `licenses/Flite.txt`.
No synthesizer, customer recordings or reference corpus are distributed.

This is an end-to-end functional test. A short set of generated English utterances
cannot establish word accuracy on natural speech, multilingual performance, time
alignment accuracy, stable concurrency or accelerator throughput.
