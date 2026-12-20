"""AZeroS (``AudenAI/azeros``) as a baseline, addressed as ``--model melt/hf/azeros``.

AZeroS is not a ``transformers`` model. The Hub repo holds the projector weights
and the frozen parts (a Qwen2.5-7B-Instruct LLM and two Zipformer encoders), but the class that assembles them, ``AzerosModel``, lives in the Auden repo (https://github.com/AudenAI/Auden, ``examples/azeros``). That directory is not a package (its ``model.py`` uses bare imports), so it must be on ``sys.path``. It is imported lazily and is not a melteval dependency: install it in its own venv
(docs/baseline-providers.md) and point ``-M auden_dir=`` (or ``$AUDEN_AZEROS_DIR``) at it.

Workarounds in this provider:

* **Class name:** the model card says ``AZerosModel``; the code defines ``AzerosModel``.
* **Revision:** ``from_pretrained`` takes no ``revision=`` and always snapshots ``main``, so we resolve
  the pinned commit ourselves and pass it the local directory (as for DeSTA2.5).
* **Audio:** each request is written to a temporary 16 kHz WAV, which the Zipformer front end expects.
* **Prompt:** the bare instruction behind ``model.audio_token_wrapped``, i.e. the ``hf`` prompt path. The model builds the rest of the chat (ChatML, default Qwen system prompt) itself.
* **Decoding:** greedy, one beam, as in the card.

Caveat: the model was tuned without instructions and the card gives no transcription or translation prompt, so our per-task instructions are our OWN.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
from pathlib import Path

from inspect_ai.model import GenerateConfig

from melteval.providers.base import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BATCH_WINDOW,
    DEFAULT_MAX_TOKENS,
    BatchedSpeechAPI,
    _Request,
)


logger = logging.getLogger(__name__)

FAMILY = "AZeroS"
#: Environment variable naming Auden's ``examples/azeros`` directory when ``-M auden_dir=`` is not given.
AUDEN_DIR_ENV = "AUDEN_AZEROS_DIR"
#: The longest clip Auden's own evaluation script runs (it filters cuts to 1-50 s). The card states no
#: limit; clips past this fail alone rather than run on an input length the authors never exercised.
MAX_AUDIO_SECONDS = 50.0


class _AttrDict(dict):
    """A ``dict`` whose keys also read as attributes (``out.encoder_out`` == ``out["encoder_out"]``)."""

    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


def _attr_outputs(module, inputs, output):
    """Forward hook: hand a plain-``dict`` output back as an :class:`_AttrDict`; anything else unchanged."""
    if isinstance(output, dict) and not isinstance(output, _AttrDict) and not hasattr(output, "encoder_out"):
        return _AttrDict(output)
    return output


def accept_dict_encoder_outputs(model) -> None:
    """Let ``AzerosModel`` read its Zipformer encoders' outputs as attributes.

    At the pinned Auden commit the two halves disagree: ``auden.models.zipformer`` returns a plain
    ``dict`` (``return_dict=True`` by default), while ``examples/azeros/model.py`` reads
    ``encoder_output.encoder_out``, so every generation fails with ``'dict' object has no attribute
    'encoder_out'``. Fixed from outside with a forward hook on each encoder rather than by editing the
    checkout; a no-op for encoders that already return an attribute-style output (or are absent).
    """
    for name in ("speech_encoder", "paraling_encoder"):
        encoder = getattr(model, name, None)
        if encoder is not None and hasattr(encoder, "register_forward_hook"):
            encoder.register_forward_hook(_attr_outputs)


class AzerosAPI(BatchedSpeechAPI):
    """``AudenAI/azeros`` through the ``AzerosModel`` class of the Auden repository."""

    family = FAMILY
    repo = "AudenAI/azeros"
    revision = "e9392d32639e7079cb0e24f7373207ee658a8baf"

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig = GenerateConfig(),
        device: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        batch_window: int = DEFAULT_BATCH_WINDOW,
        path: str | None = None,
        revision: str | None = None,
        auden_dir: str | None = None,
        max_audio_seconds: float = MAX_AUDIO_SECONDS,
        **model_args: object,
    ) -> None:
        """Load the model.

        Args:
            model_name: The model's name in the log, e.g. ``hf/azeros``.
            base_url: Unused; a local model has no endpoint.
            api_key: Unused; a local model needs no credential.
            config: Default generation config.
            device: Torch device. Defaults to CUDA when available.
            batch_size: Requests generated together in one ``generate()`` call.
            batch_window: See :class:`BatchedSpeechAPI`.
            path: Hub id or local directory to load the weights from.
            revision: Hub commit to load; ``None`` for a local directory. The Qwen and Zipformer parts
                are subfolders of the same repository, so it pins them too.
            auden_dir: Auden's ``examples/azeros`` directory. Defaults to ``$AUDEN_AZEROS_DIR``.
            max_audio_seconds: Clips longer than this fail alone (see :data:`MAX_AUDIO_SECONDS`).
            **model_args: Forwarded to ``AzerosModel.from_pretrained`` (``strict``, ``map_location``).

        Raises:
            ImportError: If Auden's ``examples/azeros`` cannot be imported.
        """
        super().__init__(model_name, base_url, api_key, config, batch_size=batch_size, batch_window=batch_window)
        azeros_model = import_model_class(auden_dir or os.environ.get(AUDEN_DIR_ENV))
        import torch

        source = path or self.repo
        logger.info("Loading %s from %s (revision %s)", FAMILY, source, revision or "-")
        if revision and not os.path.isdir(source):
            from huggingface_hub import snapshot_download

            source = snapshot_download(source, revision=revision)
        self.model = azeros_model.from_pretrained(source, **model_args)
        accept_dict_encoder_outputs(self.model)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        self.max_audio_seconds = float(max_audio_seconds)
        self._logged_prompt = False

    def close(self) -> None:
        """Drop the model so the GPU memory is released."""
        self.model = None

    def _reject(self, request: _Request) -> str | None:
        """Return why a clip past the window cannot be run, or ``None``; that sample fails alone."""
        if request.duration <= self.max_audio_seconds:
            return None
        return (
            f"{FAMILY}: audio of {request.duration:.1f} s exceeds the {self.max_audio_seconds:g} s the authors "
            "evaluate on; sample not evaluated (-M max_audio_seconds=... raises the bound)."
        )

    def _generate_batch(self, batch: list[_Request]) -> list[str]:
        """Generate the whole batch in one ``AzerosModel.generate`` call."""
        if not self._logged_prompt:
            sent = build_messages(self.model.audio_token_wrapped, batch[0].text)
            logger.info("%s prompt as sent (first sample): %r", FAMILY, sent)
            self._logged_prompt = True
        return _generate(self.model, batch)


def import_model_class(auden_dir: str | None):
    """Import ``AzerosModel`` from Auden's ``examples/azeros`` directory.

    Args:
        auden_dir: That directory (a checkout of https://github.com/AudenAI/Auden), or ``None``.

    Returns:
        The ``AzerosModel`` class.

    Raises:
        ImportError: If no directory is given, it has no ``model.py``, or ``model`` resolves to some
            other module (the names ``model`` and ``utils`` are generic and may already be taken).
    """
    hint = (
        "AZeroS needs Auden's examples/azeros directory (git clone https://github.com/AudenAI/Auden && "
        f"pip install -e Auden), given as -M auden_dir=<path> or ${AUDEN_DIR_ENV}; see docs/baseline-providers.md."
    )
    if not auden_dir:
        raise ImportError(hint)
    directory = Path(auden_dir).expanduser().resolve()
    if not (directory / "model.py").is_file():
        raise ImportError(f"{directory} has no model.py. {hint}")
    for name in ("model", "model_config", "utils"):
        loaded = sys.modules.get(name)
        if loaded is not None and not _is_under(getattr(loaded, "__file__", None), directory):
            raise ImportError(
                f"The module {name!r} is already imported from {getattr(loaded, '__file__', '?')}, "
                f"and {directory} needs its own; run it in a venv of its own."
            )
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    try:
        from model import AzerosModel  # noqa: PLC0415 - bare import, by design: see the module docstring
    except ImportError as exc:
        raise ImportError(f"Importing AzerosModel from {directory} failed ({exc}). {hint}") from exc
    return AzerosModel


def _is_under(file: str | None, directory: Path) -> bool:
    """Whether *file* lies inside *directory*."""
    return file is not None and Path(file).resolve().is_relative_to(directory)


def build_messages(audio_token: str, instruction: str) -> list[dict]:
    """One user turn: the model's audio placeholder, then the instruction."""
    return [{"role": "user", "content": f"{audio_token} {instruction}".rstrip()}]


def _decoding(config: GenerateConfig) -> dict[str, object]:
    """The card's decoding: greedy, one beam, unless the task asks to sample."""
    kwargs: dict[str, object] = {"max_new_tokens": config.max_tokens or DEFAULT_MAX_TOKENS, "num_beams": 1}
    if config.temperature is not None and config.temperature > 0:
        kwargs.update(do_sample=True, temperature=config.temperature)
        if config.top_p is not None:
            kwargs["top_p"] = config.top_p
    else:
        kwargs["do_sample"] = False
    return kwargs


def _generate(model, batch: list[_Request]) -> list[str]:
    """One completion per request, from a single batched ``generate()`` call.

    A module function so a test can pass a fake model. Each request's audio is written to its own
    temporary WAV, under ``$TMPDIR`` (node-local scratch on a cluster), never the repo or ``$HOME``;
    they go with the directory when the batch is done. Decoding follows the first request's config.

    Raises:
        ValueError: If a request carries no audio.
    """
    import soundfile as sf

    missing = [i for i, r in enumerate(batch) if r.audio is None]
    if missing:
        raise ValueError(
            f"{len(missing)} sample(s) in the batch carry no audio. {FAMILY}'s prompt has an "
            "audio placeholder, so a text-only sample has nothing to fill it with."
        )

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        paths = []
        for i, request in enumerate(batch):
            wav = Path(tmp) / f"{i}.wav"
            sf.write(wav, request.audio, request.sample_rate)
            paths.append(str(wav))
        messages = [build_messages(model.audio_token_wrapped, r.text) for r in batch]
        outputs = model.generate(paths, messages, **_decoding(batch[0].config))
    return [text.strip() for text in outputs]
