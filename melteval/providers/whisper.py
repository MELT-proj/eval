"""Whisper large-v3, an ASR/translation model (not a chat model).

It transcribes, or with ``task=translate`` translates into English. Two modes, same weights:

* ``melt/hf/whisper`` (:class:`WhisperAPI`): language auto-detected. The provider ignores the
  prompt text and only processes the audio; the launcher's instruction exists only because the
  launcher requires one per task. Whisper picks the language per clip, so a clip it misidentifies
  is transcribed or translated as that language.
* ``melt/hf/whisper_lang`` (:class:`WhisperLangAPI`): language forced per sample. The instruction
  is the sample's ISO 639-1 code (``asr: "{lang_code}"``, ``st: "{src_lang_code}"``), as for
  Qwen3-ASR, and is passed to ``generate(language=...)``. A sample in a language Whisper lacks
  (Irish) fails on its own.

In both, the direction comes from the model argument, not per-sample metadata: ASR and X->en ST
are separate runs of the same checkpoint (``-M task=transcribe`` and ``-M task=translate``).
"""

from __future__ import annotations

import logging

from melteval.providers.base import _Request
from melteval.providers.hf import HFSpeechChatAPI, check_audio


logger = logging.getLogger(__name__)

FAMILY = "Whisper"
#: Whisper's encoder window
WINDOW_SECONDS = 30 # this is just the encoder window length in seconds; but Whisper can handle longer clips in a long-form mode
TASKS = ("transcribe", "translate")


class WhisperAPI(HFSpeechChatAPI):
    """``openai/whisper-large-v3`` through ``transformers``."""

    family = FAMILY
    repo = "openai/whisper-large-v3"
    revision = "06f233fe06e710322aca913c1bc4249a0d71fce1"
    #: The prompt is never read: Whisper only sees the audio.
    ignores_instruction = True

    def __init__(self, *args: object, task: str = "transcribe", **kwargs: object) -> None:
        """Load Whisper.

        Args:
            task: ``transcribe`` (the audio's own language) or ``translate``
                (into English).
            *args: See :class:`HFSpeechChatAPI`.
            **kwargs: See :class:`HFSpeechChatAPI`.

        Raises:
            ValueError: If *task* is neither.
        """
        if task not in TASKS:
            raise ValueError(f"Whisper task must be one of {TASKS}, got {task!r}.")
        super().__init__(*args, **kwargs)
        self.task = task

    def _load_classes(self) -> tuple[type, type]:
        """Whisper's model and processor classes."""
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        return WhisperForConditionalGeneration, WhisperProcessor

    def _generate_batch(self, batch: list[_Request]) -> list[str]:
        """Transcribe (or translate) one padded batch; the prompt text is not used."""
        if self.text_only:
            raise ValueError("Whisper has no text-only mode: it cannot act as a judge.")
        return _transcribe(self.model, self.processor, self.device, batch, task=self.task)


class WhisperLangAPI(WhisperAPI):
    """Whisper with the language forced per sample, ``melt/hf/whisper_lang``.

    The instruction is the sample's ISO 639-1 code (``asr: "{lang_code}"`` in the config,
    with ``instruction_override: true`` so a benchmark's own prompt is replaced by it).
    """

    #: The prompt is read: it carries the language.
    ignores_instruction = False

    def _reject(self, request: _Request) -> str | None:
        """Fail a sample whose language Whisper does not have (Irish, in FLEURS) alone, not its batch."""
        try:
            parse_language(request.text)
        except ValueError as error:
            return str(error)
        return super()._reject(request)

    def _generate_batch(self, batch: list[_Request]) -> list[str]:
        """Transcribe (or translate) one batch, each request in the language its instruction names."""
        if self.text_only:
            raise ValueError("Whisper has no text-only mode: it cannot act as a judge.")
        languages = [parse_language(request.text) for request in batch]
        return _transcribe(self.model, self.processor, self.device, batch, task=self.task, languages=languages)


def parse_language(text: str) -> str:
    """The ISO language code in a rendered instruction, validated against Whisper's languages.

    Args:
        text: What the solver rendered, e.g. ``"it"`` (whitespace and case ignored).

    Returns:
        The code, lowercased.

    Raises:
        ValueError: If it is not one of Whisper's languages. Anything else would
            either be auto-detected silently or rejected deep inside ``generate()``.
    """
    from transformers.models.whisper.tokenization_whisper import LANGUAGES

    code = text.strip().lower()
    if code not in LANGUAGES:
        raise ValueError(
            f"{FAMILY} (whisper_lang) needs its language as the instruction, e.g. 'en'; got {text!r}. "
            "A benchmark whose samples carry their own prompt (MCIF) keeps it unless the task is run "
            "with -T instruction_override=true."
        )
    return code


def _transcribe(
    model, processor, device: str, batch: list[_Request], task: str, languages: list[str] | None = None
) -> list[str]:
    """Run one batch through Whisper. A module function so a test can pass fakes."""
    import torch

    sampling_rate = processor.feature_extractor.sampling_rate
    check_audio(batch, sampling_rate, FAMILY)
    audios = [r.audio for r in batch]

    long_form = any(r.duration > WINDOW_SECONDS for r in batch)
    if long_form:
        # Unpadded to the longest clip with an attention mask, so generate()
        # walks it window by window instead of cutting at 30 s.
        inputs = processor(
            audios,
            sampling_rate=sampling_rate,
            return_tensors="pt",
            truncation=False,
            padding="longest",
            return_attention_mask=True,
        )
    else:
        # Pads every clip to the 30 s the encoder expects.
        inputs = processor(audios, sampling_rate=sampling_rate, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items() if hasattr(value, "to")}
    inputs["input_features"] = inputs["input_features"].to(model.dtype)

    # Greedy, like every other provider. Language is auto-detected unless forced per sample.
    gen_kwargs: dict[str, object] = {"task": task, "do_sample": False}
    if languages is not None:
        gen_kwargs["language"] = languages
    if long_form:
        gen_kwargs["return_timestamps"] = True
    with torch.no_grad():
        generated = model.generate(**inputs, **gen_kwargs)
    return [text.strip() for text in processor.batch_decode(generated, skip_special_tokens=True)]
