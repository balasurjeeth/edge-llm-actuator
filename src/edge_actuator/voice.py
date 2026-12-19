"""Optional offline push-to-talk speech recognition and speech output."""

import json
import logging
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Callable, Protocol

from .models import MotorSet, PwmSet, ServoSet, Stop, is_emergency_stop
from .runtime import ActuatorResult, SequenceResult

logger = logging.getLogger(__name__)


class SpeechRecognizer(Protocol):
    def listen_once(self) -> str: ...


class SpeechSynthesizer(Protocol):
    def speak(self, text: str) -> None: ...


class VoiceRuntime(Protocol):
    def submit_prompt(self, text: str) -> Future[ActuatorResult]: ...

    def emergency_stop(self) -> Future[ActuatorResult]: ...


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


class Pyttsx3Synthesizer:
    """Speak short status messages through the locally installed speech engine."""

    def __init__(self, *, pyttsx3_module: Any | None = None) -> None:
        if pyttsx3_module is None:
            try:
                import pyttsx3
            except ImportError as error:
                raise RuntimeError(
                    "offline speech output requires the voice extra "
                    "(pip install edge-llm-actuator[voice])"
                ) from error
            pyttsx3_module = pyttsx3
        self._engine = pyttsx3_module.init()

    def speak(self, text: str) -> None:
        if not text.strip():
            return
        self._engine.say(text)
        self._engine.runAndWait()


def spoken_result(result: ActuatorResult) -> str:
    """Create bounded, deterministic speech from the validated actuator result."""
    if isinstance(result, ServoSet):
        return f"Servo set to {result.angle_deg} degrees."
    if isinstance(result, MotorSet):
        direction = "reverse" if result.speed_pct < 0 else "forward"
        return f"Motor set to {abs(result.speed_pct)} percent {direction}."
    if isinstance(result, PwmSet):
        return f"PWM set to {result.pwm_pct} percent."
    if isinstance(result, Stop):
        return "Emergency stop acknowledged."
    if isinstance(result, SequenceResult):
        return (
            "Motion sequence completed."
            if result.completed
            else "Motion sequence interrupted."
        )
    raise TypeError(f"unsupported voice result type: {type(result).__name__}")


def process_voice_once(
    recognizer: SpeechRecognizer,
    synthesizer: SpeechSynthesizer,
    runtime: VoiceRuntime,
) -> ActuatorResult | None:
    """Transcribe and submit one utterance, bypassing inference for E-STOP phrases."""
    transcript = recognizer.listen_once()
    if not transcript:
        synthesizer.speak("I did not hear a command.")
        return None
    logger.info(
        "voice_prompt_received",
        extra={
            "event": "voice_prompt_received",
            "transcript_length": len(transcript),
        },
    )
    try:
        if is_emergency_stop(transcript):
            result = runtime.emergency_stop().result()
        else:
            result = runtime.submit_prompt(transcript).result()
    except Exception:
        logger.exception("Voice command failed")
        synthesizer.speak("Command failed. Check the local log.")
        raise
    synthesizer.speak(spoken_result(result))
    return result
