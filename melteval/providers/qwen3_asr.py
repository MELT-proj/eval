"""Qwen3-ASR (``Qwen/Qwen3-ASR-1.7B-hf``), addressed as ``--model melt/hf/qwen3_asr``.

The ``melt`` provider builds this class (see :mod:`melteval.providers.router`),
loading the Hub revision pinned on the class.

Loading and batching come from :mod:`melteval.providers.hf`. Qwen3-ASR only
transcribes (no chat, no translation), so three things differ:

* **The processor builds the prompt.** ``apply_transcription_request`` takes the
  audio and a language and returns the model inputs; there is no chat template.
  Only the new tokens are decoded, as ``transcription_only``.
* **The instruction is the language code** (``asr: "{lang_code}"`` in the config).
  It is forced per sample, so the model does not guess the language itself.
* **No clip-length limit is documented**, so none is enforced. It needs
  ``transformers>=5.13``: run it in the transformers-5 venv.

Nothing heavy is imported at module scope: registering the provider must not
cost a torch import.
"""

from __future__ import annotations

from melteval.providers.base import _Request
from melteval.providers.hf import HFSpeechChatAPI, check_audio


FAMILY = "Qwen3-ASR"
#: ISO 639-1 codes of the languages on the model card
LANGUAGES = frozenset(
    "zh en ar de fr es pt id it ko ru th vi ja tr hi ms nl sv da fi pl cs fa el hu mk ro".split()
)


class Qwen3ASRAPI(HFSpeechChatAPI):
    """Generate text from Qwen3-ASR (or a checkpoint of the same architecture).

    Takes the constructor arguments of :class:`HFSpeechChatAPI`. At bf16 the 1.7B
    weights are ~4 GB: one GPU of any size holds them.
    """

    family = FAMILY
    repo = "Qwen/Qwen3-ASR-1.7B-hf"
    revision = "bcd2b5b7f32b480ab5790554cfa8347f246a14f3"

    def _load_classes(self) -> tuple[type, type]:
        """Qwen3-ASR's model and processor classes."""
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        return AutoModelForMultimodalLM, AutoProcessor

    def _reject(self, request: _Request) -> str | None:
        """Fail a sample in a language the model lacks alone, not its whole batch.

        A pooled multilingual slice (FLEURS) mixes covered and uncovered languages.
        """
        try:
            parse_language(request.text)
        except ValueError as error:
            return str(error)
        return super()._reject(request)

    def _generate_batch(self, batch: list[_Request]) -> list[str]:
        """Transcribe one batch; the language of each request is its instruction."""
        if self.text_only:
            raise ValueError(f"{FAMILY} has no text-only mode: it cannot act as a judge.")
        languages = [parse_language(request.text) for request in batch]
        gen_kwargs = self._gen_kwargs(batch[0].config)
        return _transcribe(self.model, self.processor, self.device, batch, languages, gen_kwargs)


def parse_language(text: str) -> str:
    """The ISO language code in a rendered instruction, validated.

    Args:
        text: What the solver rendered, e.g. ``"it"`` (whitespace and case ignored).

    Returns:
        The code, lowercased.

    Raises:
        ValueError: If it is not a language the model covers. Anything else would
            either be auto-detected silently or transcribed in the wrong language.
    """
    code = text.strip().lower()
    if code not in LANGUAGES:
        raise ValueError(
            f"{FAMILY} needs its language as the instruction, e.g. 'en'; got {text!r}. "
            f"Supported: {', '.join(sorted(LANGUAGES))}. A benchmark whose samples carry their own "
            "prompt (MCIF, AIR-Bench) keeps it unless the task is run with -T instruction_override=true."
        )
    return code


def _transcribe(
    model,
    processor,
    device: str,
    batch: list[_Request],
    languages: list[str],
    gen_kwargs: dict[str, object],
) -> list[str]:
    """Run one batch through the model. A module function so a test can pass fakes."""
    import torch

    check_audio(batch, processor.feature_extractor.sampling_rate, FAMILY)
    inputs = processor.apply_transcription_request(audio=[r.audio for r in batch], language=languages)
    inputs = inputs.to(device)
    if "input_features" in inputs:
        inputs["input_features"] = inputs["input_features"].to(model.dtype)

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)
    generated = output_ids[:, inputs["input_ids"].shape[1] :]
    return [text.strip() for text in processor.decode(generated, return_format="transcription_only")]

