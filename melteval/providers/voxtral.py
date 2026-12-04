"""Voxtral Mini 3B (``mistralai/Voxtral-Mini-3B-2507``), addressed as ``--model melt/hf/voxtral``.

Loaded through plain ``transformers`` (``VoxtralForConditionalGeneration``) and run as the model card does, not through the shared ``hf`` render-then-processor path:

* **Audio:** the processor tokenizes through ``mistral-common`` and reads audio from a path, URL or base64, never an array. Chat requests are therefore written to one temporary WAV each, under ``$TMPDIR``.
* **Two request kinds, chosen by the instruction:**
  - ``transcribe|<lang>`` uses the dedicated ``processor.apply_transcription_request``, which is how the authors run transcription; a chat prompt would penalise the model for a format it was not built for. ``<lang>`` is an ISO 639-1 code, or empty for the model's own language detection (the card's default).
  - Any other instruction is a chat prompt (translation, audio questions): audio, then text, and no system prompt (the card says they are not supported).
* **No clip-length check:** the model pads to multiples of 30 s and splits into windows (up to 30 min for
  transcription, 40 min for understanding), so nothing is truncated.
* **Decoding:** greedy, ``max_new_tokens`` 500 (the card's) unless the task sets one.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from melteval.providers.base import _Request
from melteval.providers.hf import HFSpeechChatAPI, check_audio


logger = logging.getLogger(__name__)

FAMILY = "Voxtral Mini"
#: What an instruction starts with to ask for the model's native transcription request.
TRANSCRIBE_PREFIX = "transcribe|"
#: The card's ``max_new_tokens``, used when the task sets none (the shared default, 256, can cut a long transcript).
DEFAULT_MAX_NEW_TOKENS = 500


class VoxtralAPI(HFSpeechChatAPI):
    """Generate from Voxtral Mini 3B (or a checkpoint of the same architecture)."""

    family = FAMILY
    repo = "mistralai/Voxtral-Mini-3B-2507"
    revision = "3060fe34b35ba5d44202ce9ff3c097642914f8f3"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Load the model, remembering where from: the transcription request is built for that id."""
        self.model_id = kwargs.get("path") or self.repo
        super().__init__(*args, **kwargs)

    def _load_classes(self) -> tuple[Any, Any]:
        """Voxtral's model and processor classes."""
        from transformers import AutoProcessor, VoxtralForConditionalGeneration

        return VoxtralForConditionalGeneration, AutoProcessor

    def _generate_batch(self, batch: list[_Request]) -> list[str]:
        """Run the batch's transcription requests together and its chat requests together."""
        check_audio(batch, self.processor.feature_extractor.sampling_rate, FAMILY)
        kinds = [parse_instruction(r.text) for r in batch]
        asr = [i for i, (is_asr, _) in enumerate(kinds) if is_asr]
        chat = [i for i, (is_asr, _) in enumerate(kinds) if not is_asr]
        if not self._logged_prompt:
            kind = "transcription" if kinds[0][0] else "chat"
            logger.info("%s first sample goes as a %s request: %r", FAMILY, kind, batch[0].text)
            self._logged_prompt = True

        results: dict[int, str] = {}
        if asr:
            completions = _transcribe(
                self.model,
                self.processor,
                self.device,
                self.model_id,
                [batch[i] for i in asr],
                [kinds[i][1] for i in asr],
            )
            results.update(zip(asr, completions))
        if chat:
            completions = _chat(self.model, self.processor, self.device, [batch[i] for i in chat])
            results.update(zip(chat, completions))
        return [results[i] for i in range(len(batch))]


def parse_instruction(text: str) -> tuple[bool, str | None]:
    """Split a rendered instruction into ``(is_transcription, language)``.

    Args:
        text: What the solver rendered: ``"transcribe|en"``, ``"transcribe|"`` (language
            detected by the model), or any other text, which is a chat prompt.

    Returns:
        ``(True, code)`` for a transcription request, with ``code`` lowercased or ``None`` when
        empty; ``(False, None)`` for a chat prompt.
    """
    stripped = text.strip()
    if not stripped.lower().startswith(TRANSCRIBE_PREFIX):
        return False, None
    code = stripped[len(TRANSCRIBE_PREFIX) :].strip().lower()
    return True, code or None


def chat_conversation(instruction: str, audio_path: str) -> list[dict]:
    """One user turn in the card's format: the audio, then the instruction. No system turn."""
    return [
        {
            "role": "user",
            "content": [{"type": "audio", "path": audio_path}, {"type": "text", "text": instruction}],
        }
    ]


def _finish(model, processor, device: str, inputs, config_tokens: int) -> list[str]:
    """Move *inputs* to the device, generate greedily and decode only the new tokens."""
    import torch

    inputs = inputs.to(device, dtype=model.dtype)
    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=config_tokens, do_sample=False, use_cache=True)
    new_tokens = generated[:, inputs["input_ids"].shape[1] :]
    return [text.strip() for text in processor.batch_decode(new_tokens, skip_special_tokens=True)]


def _max_new_tokens(batch: list[_Request]) -> int:
    """The task's ``max_tokens`` if it set one, else the card's 500."""
    return batch[0].config.max_tokens or DEFAULT_MAX_NEW_TOKENS


def _transcribe(
    model, processor, device: str, model_id: str, batch: list[_Request], languages: list[str | None]
) -> list[str]:
    """Native transcription requests, one language (or ``None``, detected) per request.

    A module function so a test can pass a fake model and processor. The audio goes in as arrays
    at the processor's 16 kHz, so no file is written.
    """
    inputs = processor.apply_transcription_request(
        audio=[r.audio for r in batch],
        model_id=model_id,
        language=languages,
        sampling_rate=processor.feature_extractor.sampling_rate,
        format=["wav"] * len(batch),
        return_tensors="pt",
    )
    return _finish(model, processor, device, inputs, _max_new_tokens(batch))


def _chat(model, processor, device: str, batch: list[_Request]) -> list[str]:
    """Chat requests, one temporary WAV per request (the processor reads audio from paths).

    The WAVs go under ``$TMPDIR`` (node-local scratch on a cluster), never the repo or ``$HOME``, and
    are removed with the directory once the batch is tokenized.
    """
    import soundfile as sf

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        conversations = []
        for i, request in enumerate(batch):
            wav = Path(tmp) / f"{i}.wav"
            sf.write(wav, request.audio, request.sample_rate)
            conversations.append(chat_conversation(request.text, str(wav)))
        inputs = processor.apply_chat_template(conversations, return_tensors="pt")
    return _finish(model, processor, device, inputs, _max_new_tokens(batch))
