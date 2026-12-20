# Baseline providers

Baselines are reference points next to MELT and SMURF: off-the-shelf models loaded through `transformers` (Qwen2-Audio, Qwen3-Omni, Whisper, Apertus-1.5, Cohere Transcribe, Voxtral Mini) and DeSTA2.5-Audio and AZeroS, which come from their own packages.

Each is a thin subclass of `melteval/providers/hf.py`, which owns what they share. A subclass says which classes to load, how long a clip the model takes in one piece, and how its `generate()` takes arguments and returns output. Whisper and DeSTA2.5 override the batch step.

| Model                         | `--model`                   | Hub revision (pinned)                      | Longest clip         |
| ----------------------------- | --------------------------- | ------------------------------------------ | -------------------- |
| Qwen2-Audio-7B-Instruct       | `melt/hf/qwen2_audio`       | `0a095220c30b7b31434169c3086508ef3ea5bf0a` | 30 s                 |
| Qwen3-Omni-30B-A3B-Instruct   | `melt/hf/qwen3_omni`        | `26291f793822fb6be9555850f06dfe95f2d7e695` | no fixed limit       |
| Qwen3-ASR-1.7B                | `melt/hf/qwen3_asr`         | `bcd2b5b7f32b480ab5790554cfa8347f246a14f3` | not documented       |
| Whisper large-v3              | `melt/hf/whisper`           | `06f233fe06e710322aca913c1bc4249a0d71fce1` | no limit (long-form) |
| Cohere Transcribe (2B)        | `melt/hf/cohere_transcribe` | `d552dadc2922ba6f6c1f994f8db904d52dcaf942` | no limit (chunked)   |
| DeSTA2.5-Audio (Llama-3.1-8B) | `melt/hf/desta25`           | `1427f8725d35a0c9da0c7c54b1ffcc157a5948af` | 30 s                 |
| Apertus-v1.5-8B               | `melt/hf/apertus`           | `1519de0ae7f3d114879291810a58259966f64c99` | no fixed limit       |
| Voxtral Mini 3B               | `melt/hf/voxtral`           | `3060fe34b35ba5d44202ce9ff3c097642914f8f3` | no limit (30 s windows) |
| AZeroS (Qwen2.5-7B)           | `melt/hf/azeros`            | `e9392d32639e7079cb0e24f7373207ee658a8baf` | 50 s (the authors' evaluation) |

All run with `-T prompt_style=hf` (the launcher and `run_eval.sbatch` set it). The revision is set on the class (`repo`, `revision` in `melteval/providers/qwen*.py`) and loaded from the HF cache, offline too once downloaded (`scripts/evaluate.py prefetch`, or `huggingface-cli download <repo> --revision <sha>`). `-M revision=<sha>` loads another commit; `-M path=<dir>` loads a local checkpoint of the same architecture.

**Who builds what.** The solver (`instruction_prompt`) hands over the bare instruction; the provider adds the chat template and the audio token.

**Never write the audio token in an instruction.** The chat template adds its own (`<|AUDIO|>` for Qwen2-Audio, `<|audio_pad|>` for Qwen3-Omni). An instruction is plain text, e.g. `"Transcribe this audio."`.

Some benchmarks (AIR-Bench, MCIF) ship a prompt with an `{audio_token}` marker, e.g. `"{audio_token}\nWhat is the emotion?"`. For these models the marker is removed (`melteval.prompt.strip_audio_token`), since the template already adds the audio.

## Qwen2-Audio-7B-Instruct

```bash
inspect eval melteval/tasks.py@asr \
  --model melt/hf/qwen2_audio \
  -T frozen_set=/path/to/frozen-set \
  -T prompt_style=hf \
  -T instruction='"Transcribe this audio."' \
  -M batch_size=8 --log-format json
```

On a cluster, one job through SLURM (many at once: [running-evaluations.md](running-evaluations.md)):

```bash
infra/runners/submit_eval.sh <site> melt/hf/qwen2_audio /path/to/frozen-set-or-spec.yaml \
  -T task_filter=asr -T instruction='"Transcribe this audio."' -M batch_size=8 --log-format json
```

### What the model does for itself

**The chat template is the model's.** The provider wraps the bare instruction in the model card's conversation shape, `[{"type": "audio"}, {"type": "text", "text": instruction}]`, and renders it with `processor.apply_chat_template(..., add_generation_prompt=True)`. Qwen2-Audio's template adds its default system turn ("You are a helpful assistant.") and `Audio 1: <|audio_bos|><|AUDIO|><|audio_eos|>` before the instruction. The first sample's rendered prompt is logged at INFO; the instruction is in each sample's store (`melteval:prompt`, `melteval:format_spec`).

**The audio is expanded by the processor**, which replaces `<|AUDIO|>` with one token per encoder frame.

### Prompt variants

The instruction takes the placeholders of `render_smurf_prompt`: `{lang}` (language name, from the training package's table), `{lang_code}` (ISO code) and `{task}`. The choice changes the result, so it is always explicit:

- with language: `-T instruction='"Transcribe this audio in {lang}."'`
- without language: `-T instruction='"Transcribe this audio."'`

A frozen set whose samples carry their own `instruction` uses that one instead. The outer double quotes matter: inspect parses `-T` values as YAML (see docs/replication_notes.md).

## Qwen3-ASR-1.7B

ASR only (no translation, no chat). Needs `transformers>=5.13`, so it runs in the transformers-5 venv (`MELT_VENV_PATH`), not the main one.

- The processor builds the whole prompt (`processor.apply_transcription_request`); the provider does not use the chat template.
- **The instruction is the ISO language code** (`asr: "{lang_code}"`), forced per sample; the model's own language ID is bypassed. Benchmarks with their own prompts (MCIF) need `instruction_override: true`.
- Output is decoded with `return_format="transcription_only"` (the `language X<asr_text>` header is dropped).
- No clip limit is documented; MCIF `long` is skipped until measured.

```bash
infra/runners/submit_eval.sh <site> melt/hf/qwen3_asr <frozen-set> -T task_filter=asr -T instruction='"{lang_code}"' -M batch_size=16
```

Campaign config: `configs/eval/ood-baselines.yaml` (suite `configs/eval/suites/ood.yaml`).

## Qwen3-Omni-30B-A3B-Instruct

```bash
infra/runners/submit_eval.sh <site> melt/hf/qwen3_omni configs/hf/air-bench.yaml \
  -T task_filter=audio_mcq -T dataset_id=air-bench-foundation-speech -M batch_size=4
```

### What differs from Qwen2-Audio:

- **A different rendered prompt.** No default system turn and no `Audio 1:` prefix; the audio goes in as `<|audio_start|><|audio_pad|><|audio_end|>` right before the instruction, and the processor expands `<|audio_pad|>`. For "Transcribe this audio." the template renders:
  `<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|>Transcribe this audio.<|im_end|>\n<|im_start|>assistant\n`
- **Text only.** The model is a thinker (the LLM) plus a talker that speaks the
  answer. The talker is dropped after loading and `return_audio=False` is
  passed; `generate()` then returns `(token_ids, None)`.
- **Decoding arguments carry a `thinker_` prefix.** Its `generate()` does not
  reject a plain `max_new_tokens` — it drops it in favour of its own
  `thinker_max_new_tokens=1024`, so `--max-tokens 256` would silently decode
  up to 1024. The provider prefixes every argument (tested in
  `tests/test_provider.py::TestQwen3Omni`).
- **No 30 s window, but only because the provider asks for it.** The encoder
  takes audio of any length. The processor's feature extractor, however,
  still truncates to 30 s by default (`truncation=True`), again without a
  warning. The provider passes `truncation=False`, so long clips (MCIF
  `long`) go in whole. Size `batch_size` for the longest audio.
- Needs `transformers` with the `qwen3_omni_moe` model type (checked against
  4.57.6).

## Text-only translation baseline

`scripts/text_translate.py` gives a text LLM the reference transcript of each clip of a frozen ST set (the manifest's
`source_text`) and scores its translation against `target`, per language pair, with chrF++ and spBLEU (cased and
lowercased) from `melteval.st_metrics`. No audio is involved, so the numbers are a ceiling for a speech model built on
the same backbone, not a speech result. Prompt: "Translate the following content into {tgt_lang}, and write nothing
else." followed by the text, one chat turn (thinking off where the template has it), greedy decoding, 384 new tokens at
most. Outputs that hit the cap are counted in `scores.json` and still scored. Per pair it writes
`<dataset_id>.hyp.jsonl`; `scores.json` holds the metrics and the sacrebleu signatures.

```
source infra/sites/artemis.sh
sbatch --partition=a6000 --qos=gpu-short --gres=gpu:1 --time=04:00:00 infra/run_text_translate.sbatch \
    Qwen/Qwen3.5-2B /path/to/eval-sets/fleurs24-st-xen-test /path/to/out/qwen/xen --batch-size 64
```

## Whisper large-v3

```bash
inspect eval melteval/tasks.py@asr --model melt/hf/whisper -T frozen_set=... \
  -T prompt_style=hf -M batch_size=8
```

Not a chat model: no template, and the **instruction is ignored**, so the task
takes none (the launcher knows to ask for none even on benchmarks marked
`needs_instruction`). Model arguments set what it does: `-M task=transcribe`
(default) or `-M task=translate` (into English). The baseline matrix has one
Whisper entry and selects the mode per task (`args_by_task`), rather than one
entry and one run per direction.

- **Language is auto-detected.** A provider never sees a sample's metadata, so a short clip can get the wrong language.
- **Long audio** is decoded long-form (sequential 30 s windows, `return_timestamps=True`), not refused.
- Only ASR and X->en ST apply; the matrix skips AIR-Bench and MCIF for it.

## Cohere Transcribe (cohere-transcribe-03-2026)

```bash
infra/runners/submit_eval.sh <site> melt/hf/cohere_transcribe <frozen-set-or-spec.yaml> \
  -T task_filter=asr -T instruction='"{lang_code}"' -M batch_size=8
```

A dedicated 2B conformer encoder-decoder, transcription only: no translation,
no chat, no timestamps, no diarization. 14 languages: `ar de el en es fr it ja
ko nl pl pt vi zh`.

- **The language is the instruction.** The processor takes one language per call
  and builds the decoder prompt from it, and the model has no language detection
  of its own. The instruction is therefore the bare ISO code (`{lang_code}`);
  the provider validates it against the 14 and raises on anything else. A batch
  that mixes languages is split into one processor call per language.
- **Long audio is chunked, not truncated.** Past ~35 s the feature extractor
  splits the clip at quiet boundaries and returns `audio_chunk_index`; the
  provider hands it to `processor.decode`, which reassembles one string per
  sample.
- **Needs `transformers>=5.4`** (`CohereAsrForConditionalGeneration`). No
  separate venv.
- **A benchmark that ships its own prompt needs `-T instruction_override=true`.**
  MCIF and AIR-Bench samples carry an instruction of their own, and
  `instruction_prompt` prefers it to `-T instruction=`. Here the instruction *is*
  the language, so such a sample would reach the parser as free text; the
  override makes the campaign's `{lang_code}` win (the error message names the
  flag).
- **The Hub repository is gated.** `scripts/evaluate.py prefetch` (or
  `huggingface-cli download <repo> --revision <sha>`) needs an account that has
  accepted the terms, and `HF_TOKEN` on the login node; the compute nodes then
  load it offline from the cache.
- ASR only, so every ST benchmark is skipped, as are the VoxPopuli languages
  outside the 14.

## DeSTA2.5-Audio

```bash
inspect eval melteval/tasks.py@asr --model melt/hf/desta25 -T frozen_set=... \
  -T prompt_style=hf -T instruction='"Transcribe this audio."' -M batch_size=8
```

The Hub repo holds only the connector weights; the model class is `DeSTA25AudioModel` in the `desta` package ([github.com/kehanlu/DeSTA2.5-Audio](https://github.com/kehanlu/DeSTA2.5-Audio)), which also loads a Llama-3.1-8B-Instruct backbone (`DeSTA-ntu/Llama-3.1-8B-Instruct`, the `llm_model_id` in its `config.json`) and a Whisper encoder (`openai/whisper-large-v3`). It pins its own `transformers`/`torch`, so it needs **its own venv**; the matrix entry (`venv: ${DESTA_VENV_PATH}`) is skipped when that venv does not exist.

**Install.** Accept the [Llama-3.1 licence](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), then:

```bash
uv venv --python 3.12 ~/repos/eval/.venv-desta
source ~/repos/eval/.venv-desta/bin/activate
VIRTUAL_ENV=$PWD/.venv-desta uv pip install -e ".[hf,metrics]"
git clone https://github.com/kehanlu/DeSTA2.5-Audio.git ~/repos/DeSTA2.5-Audio
VIRTUAL_ENV=$PWD/.venv-desta uv pip install -e ~/repos/DeSTA2.5-Audio
huggingface-cli login   # token goes to $HF_HOME/token, which jobs read
# Silero-VAD: torch.hub asks to trust the repo and a job cannot answer, so cache it once
python -c "import torch; torch.hub.load('snakers4/silero-vad', 'silero_vad', trust_repo=True)"
```

Leave NumPy at 2.x; `Desta25API` restores the `np.sctypes` that `desta` needs. Silero-VAD is cached in `~/.cache/torch/hub`, which `scripts/evaluate.py prefetch` does not cover. `DESTA_VENV_PATH` defaults to `~/repos/eval/.venv-desta/bin/activate` in `infra/sites/bocconi.sh`.

### Things to now

- **System prompt.** Results are wrong without one: the model is an instruction-tuned LLM and otherwise answers like a chat assistant. The launcher passes the model entry's `system:` map, one prompt per task and `default` for the rest, as `-M system_prompt=...`; outside the launcher `Desta25API` sends the authors' default. Prompts follow the [README](https://github.com/kehanlu/DeSTA2.5-Audio) and `docs/evaluation_tips.md`; only the ASR and ST user instructions are ours, and so is applying the MCQ system prompt to AIR-Bench. ST and `audio_chat` use the default.
- **30 s window.** As for Qwen2-Audio, a clip over 30 s fails that sample alone (`AudioTooLongError`, `--fail-on-error` applies) and MCIF `long` is skipped.

## Apertus-v1.5-8B

```bash
inspect eval melteval/tasks.py@asr --model melt/hf/apertus -T frozen_set=... \
  -T prompt_style=hf -T instruction='"Transcribe this audio."' -M batch_size=8
```

An omni model (text, image and audio in; text out) from [swiss-ai/Apertus-v1.5-8B](https://huggingface.co/swiss-ai/Apertus-v1.5-8B). The Hub repo is **gated** (accept the licence and acceptable-use policy, then `huggingface-cli login`), and the `transformers` integration is only in Swiss AI's fork, so it needs **its own venv**; the matrix entry (`venv: ${APERTUS_VENV_PATH}`) is skipped when that venv does not exist.

```bash
uv venv --python 3.12 $PROJECT/$USER/venvs/apertus-eval
VIRTUAL_ENV=$PROJECT/$USER/venvs/apertus-eval uv pip install --prerelease=allow -e ".[hf,metrics]" librosa soundfile \
  "transformers[torch,vision] @ git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4"
huggingface-cli download swiss-ai/Apertus-v1.5-8B --revision 1519de0ae7f3d114879291810a58259966f64c99
```

The fork commit is the one the model card pins. The model card installs `transformers[torch,vision,audio]`; the `audio` extra is left out here because it pulls `kenlm`, which needs a C++ build with `Python.h` (not on JUPITER's login nodes) and is only for language-model decoding in ASR pipelines. `librosa` and `soundfile` are what the provider and the readers use.

- **24 kHz audio.** The processor takes 24 kHz mono and rejects any other declared rate. The readers resample to 16 kHz on load, so `ApertusAPI` upsamples each clip to 24 kHz before the batch. The content above 8 kHz is already gone, which does not matter for speech tasks, but the model hears slightly different audio from one fed the original recording.
- **Float32 audio tower.** The model card says not to recast the model: it loads with `dtype=auto` and the audio features are not cast to the model dtype (`cast_audio_features = False`).
- **The chat template is the model's**, system turn included ("You are Apertus 1.5 Omni..."); the instruction stays bare, like for the Qwen models.
- **Audio task prompts are the authors' LMMs-Eval instructions.** The technical report (§5.6) evaluates each task with its LMMs-Eval instruction: `Please recognize the speech and only output the recognized content:` for FLEURS ASR and `Translate the speech into {tgt_lang} and only output the translation:` for CoVoST2 ST. The `<|stt_transcribe|>` / `<|stt_translate|>` tokens in `apertus-omni-tokenizer` and `multimodal-data` are the pretraining task format, not an evaluation interface: through the chat template they made the model paraphrase audio (98 % WER on a 5-sample smoke) or answer like a chat assistant (0.0 BLEU). The campaign uses the authors' ST instruction; ASR keeps the campaign's own sentence (`Transcribe this {lang} audio. Output only the transcription.`), which reproduces the report's FLEURS WER (it 7.7 vs 7.6, es 9.1 vs 8.7, pl 48.2 vs 43.9) and beat the authors' exact FLEURS prompt on the same smoke (14.4 % vs 24.0 %).
- **Speech translation is into English only.** The released audio-translation data is X→English (24 EU + 5 Indian languages), and the report's only published ST number is CoVoST2 en→zh (15.3 BLEU; our suite drops zh, and a 50-sample en→zh check with the authors' prompt gave 9.2 BLEU). So X→en is run with the authors' instruction, while en→X and X→X are `n/a`.
- **Languages.** The model card lists no audio language subset; the audio training data covers 70+ languages, including the EU-24 and ru/uk, so ASR has no language filter (a language it handles badly shows as a low score, not as a skipped slice).

## Voxtral Mini 3B (Voxtral-Mini-3B-2507)

```bash
infra/runners/submit_eval.sh <site> melt/hf/voxtral <frozen-set-or-spec.yaml> \
  -T task_filter=asr -T instruction='"transcribe|{lang_code}"' -M batch_size=8
```

[mistralai/Voxtral-Mini-3B-2507](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507) (Apache-2.0), `VoxtralForConditionalGeneration` in `transformers>=4.54`; the `.venv-melt` stack (5.x) works. Its processor tokenizes through `mistral-common`, which no venv carries yet:

```bash
VIRTUAL_ENV=$PWD/.venv-melt uv pip install "mistral-common[audio]>=1.8.1"
huggingface-cli download mistralai/Voxtral-Mini-3B-2507 --revision 3060fe34b35ba5d44202ce9ff3c097642914f8f3
```

The repo also holds a `consolidated.safetensors` for vLLM that `transformers` does not use; `--include "model-*" "*.json" "tekken.json"` skips 9 GB.

- **Transcription uses the authors' request, not a chat prompt.** An instruction `transcribe|<lang>` calls `processor.apply_transcription_request` (`transcribe|` alone lets the model detect the language). Any other instruction is a chat prompt: audio, then text, no system turn (unsupported per the card). The campaign sets `asr`/`chunked_asr: "transcribe|{lang_code}"` with `instruction_override: [asr, chunked_asr]`, so MCIF's ASR prompt does not replace it. Other tasks (MCIF ST/SFP, AIR-Bench chat) keep the corpus's own prompts, like the other chat models — a bare `instruction_override: true` would make `plan` skip them, since they have no instruction set.
- **Languages.** English, Spanish, French, Portuguese, Hindi, German, Dutch, Italian: the campaign entry lists them in `languages`, and every other language is skipped rather than sent with a code the model does not claim.
- **Translation has no native request.** It is a chat prompt ("Translate this {src_lang} audio into {tgt_lang}."); the card shows none, so the wording is ours.
- **Long audio** is padded to 30 s multiples and split inside the processor (the card: up to 30 min of transcription), so there is no window check and MCIF `long` is not skipped.
- **`max_new_tokens`** is the card's 500 unless the task sets one. bf16, ~9.5 GB.
- The chat path writes one temporary WAV per request under `$TMPDIR`: the processor reads audio from a path, not an array.

## AZeroS (AudenAI/azeros)

```bash
inspect eval melteval/tasks.py@asr --model melt/hf/azeros -T frozen_set=... \
  -T prompt_style=hf -T instruction='"Transcribe this audio."' -M batch_size=8 -M auden_dir=$HOME/repos/Auden/examples/azeros
```

[AudenAI/azeros](https://huggingface.co/AudenAI/azeros) (Apache-2.0): a Qwen2.5-7B-Instruct behind two Zipformer encoders (speech and paralinguistic), only the projectors trained. The Hub repo is not self-contained: `pretrained.pt` (a pickle, which is why the revision is pinned) plus `llm/`, `speech_encoder/` and `paraling_encoder/` subfolders. The class that assembles them is in [AudenAI/Auden](https://github.com/AudenAI/Auden) (`examples/azeros`), so it needs **its own venv**; the entry (`venv: ${AZEROS_VENV_PATH}`) is skipped when that venv does not exist.

```bash
uv venv --python 3.12 ~/repos/eval/.venv-azeros
VIRTUAL_ENV=~/repos/eval/.venv-azeros uv pip install -e ".[hf,metrics]" soundfile
git clone https://github.com/AudenAI/Auden.git ~/repos/Auden && git -C ~/repos/Auden checkout 2f78687c446a946ff09e2ffd4335125b82baec32
VIRTUAL_ENV=~/repos/eval/.venv-azeros uv pip install -e ~/repos/Auden
huggingface-cli download AudenAI/azeros --revision e9392d32639e7079cb0e24f7373207ee658a8baf
```

`AUDEN_AZEROS_DIR` (set in `infra/sites/bocconi.sh`) or `-M auden_dir=` names `Auden/examples/azeros`. Auden's zipformer feature path may need `kaldifeat` and `k2`, which its `requirements.txt` does not list; the first smoke run says.

- **Encoder output is a dict, the example reads attributes.** At the pinned Auden commit `ZipformerEncoderModel` returns a plain `dict` (`return_dict=True`), while `examples/azeros/model.py` reads `encoder_output.encoder_out`, so an unmodified checkout fails every sample with `'dict' object has no attribute 'encoder_out'`. The provider bridges it with a forward hook on both encoders (`accept_dict_encoder_outputs`), without touching the checkout. The bocconi checkout carries an equivalent local edit (branch on `isinstance(..., dict)`, same tensors), so its results and the hook's are the same.
- **numpy 1.x pins.** Auden needs `numpy<2`, but the resolver can still pick SciPy ≥1.16, pandas 3 and pyarrow ≥22, all built for numpy 2; `infra/setup/baselines_venvs.sh` pins `scipy<1.16 pandas<3 pyarrow<22`.
- **Not what the quick start says.** The card imports `AZerosModel`; the class is `AzerosModel`. Its `model.py` does bare imports (`model_config`, `utils`), so the provider puts that directory on `sys.path` and refuses to run if another `model`/`utils` module is already loaded.
- **The revision pins the whole repo.** `AzerosModel.from_pretrained` takes no `revision=`, so the provider resolves the commit with `snapshot_download` and hands it the local directory.
- **Audio is a 16 kHz WAV path** (one temporary file per request under `$TMPDIR`); the prompt is the model's audio placeholder, then the bare instruction, inside its own ChatML template.
- **No instruction-following guarantee.** It was tuned without instructions (SIFT), and the card has no transcription or translation prompt, so those in the campaign are OURS (TODO). For AIR-Bench multiple choice the card adds "Please make your choice among A/B/C/D and do not output other texts." (the entry's `mcq_instruction`).
- **Clip length.** The card states no limit; Auden's evaluation script keeps clips to 1-50 s, so a longer one fails alone (`-M max_audio_seconds=...` moves the bound).
- **Languages.** The card lists none; none is excluded here.
- fp16 LLM, ~16.7 GB on disk.
