"""Optional offline push-to-talk speech recognition and speech output."""

import json
import logging
from pathlib import Path
from typing import Any, Callable, Protocol

logger = logging.getLogger(__name__)


class SpeechRecognizer(Protocol):
    def listen_once(self) -> str: ...


class SpeechSynthesizer(Protocol):
    def speak(self, text: str) -> None: ...


class VoskPushToTalkRecognizer:
    """Capture one push-to-talk utterance and transcribe it with a local Vosk model."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        sample_rate: int = 16_000,
        device: int | str | None = None,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
        sounddevice_module: Any | None = None,
        vosk_module: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_dir():
            raise ValueError(f"Vosk model directory does not exist: {self.model_path}")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.sample_rate = sample_rate
        self.device = device
        self._input = input_fn
        self._output = output_fn
        self._sounddevice = sounddevice_module or self._load_sounddevice()
        self._vosk = vosk_module or self._load_vosk()
        self._model = self._vosk.Model(str(self.model_path))

    @staticmethod
    def _load_sounddevice() -> Any:
        try:
            import sounddevice
        except ImportError as error:
            raise RuntimeError(
                "offline voice capture requires the voice extra "
                "(pip install edge-llm-actuator[voice])"
            ) from error
        return sounddevice

    @staticmethod
    def _load_vosk() -> Any:
        try:
            import vosk
        except ImportError as error:
            raise RuntimeError(
                "offline speech recognition requires Vosk "
                "(pip install edge-llm-actuator[voice])"
            ) from error
        return vosk

    def listen_once(self) -> str:
        self._input("Press Enter to start push-to-talk recording.")
        self._output("Listening... press Enter again to stop.")
        chunks: list[bytes] = []
        statuses: list[str] = []

        def capture(indata: Any, _frames: int, _time_info: Any, status: Any) -> None:
            if status:
                statuses.append(str(status))
            to_bytes = getattr(indata, "tobytes", None)
            chunks.append(to_bytes() if callable(to_bytes) else bytes(indata))

        with self._sounddevice.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            device=self.device,
            callback=capture,
        ):
            self._input("Recording. Press Enter to finish.")
        if statuses:
            raise RuntimeError(f"audio capture reported device status: {statuses[0]}")

        recognizer = self._vosk.KaldiRecognizer(self._model, self.sample_rate)
        for chunk in chunks:
            recognizer.AcceptWaveform(chunk)
        result = json.loads(recognizer.FinalResult())
        transcript = result.get("text")
        if not isinstance(transcript, str):
            raise ValueError("Vosk returned a malformed transcription result")
        logger.info(
            "voice_transcription_completed",
            extra={
                "event": "voice_transcription_completed",
                "transcript_length": len(transcript),
            },
        )
        return transcript.strip()
