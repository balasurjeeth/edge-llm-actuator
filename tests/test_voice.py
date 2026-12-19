import json
from concurrent.futures import Future

import pytest

from edge_actuator.models import ServoSet, Stop
from edge_actuator.runtime import SequenceResult
from edge_actuator.voice import (
    Pyttsx3Synthesizer,
    VoskPushToTalkRecognizer,
    process_voice_once,
    spoken_result,
)


class FakeInputStream:
    def __init__(self, *, callback, **kwargs):
        self.callback = callback
        self.kwargs = kwargs

    def __enter__(self):
        self.callback(b"\x01\x00\x02\x00", 2, None, None)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


class FakeRecognizer:
    def __init__(self, model, sample_rate):
        self.chunks = []

    def AcceptWaveform(self, chunk):
        self.chunks.append(chunk)

    def FinalResult(self):
        return json.dumps({"text": "move servo to ninety degrees"})


class FakeVosk:
    Model = staticmethod(lambda path: path)
    KaldiRecognizer = FakeRecognizer


class FakeSoundDevice:
    InputStream = FakeInputStream


def test_push_to_talk_uses_local_vosk_and_returns_transcript(tmp_path):
    model_path = tmp_path / "model"
    model_path.mkdir()
    prompts = []
    messages = []
    recognizer = VoskPushToTalkRecognizer(
        model_path,
        input_fn=prompts.append,
        output_fn=messages.append,
        sounddevice_module=FakeSoundDevice,
        vosk_module=FakeVosk,
    )

    transcript = recognizer.listen_once()

    assert transcript == "move servo to ninety degrees"
    assert len(prompts) == 2
    assert any("Listening" in message for message in messages)


def test_push_to_talk_rejects_missing_local_model_directory(tmp_path):
    with pytest.raises(ValueError, match="model directory does not exist"):
        VoskPushToTalkRecognizer(
            tmp_path / "missing",
            sounddevice_module=FakeSoundDevice,
            vosk_module=FakeVosk,
        )


def test_push_to_talk_surfaces_audio_device_status(tmp_path):
    model_path = tmp_path / "model"
    model_path.mkdir()

    class FailedInputStream(FakeInputStream):
        def __enter__(self):
            self.callback(b"\x00\x00", 1, None, "overflow")
            return self

    class FailedSoundDevice:
        InputStream = FailedInputStream

    recognizer = VoskPushToTalkRecognizer(
        model_path,
        input_fn=lambda _: "",
        output_fn=lambda _: None,
        sounddevice_module=FailedSoundDevice,
        vosk_module=FakeVosk,
    )

    with pytest.raises(RuntimeError, match="overflow"):
        recognizer.listen_once()


def test_voice_estop_uses_runtime_fast_path_and_speaks_acknowledgement():
    class Recognizer:
        def listen_once(self):
            return "E stop immediately"

    class Synthesizer:
        messages = []

        def speak(self, text):
            self.messages.append(text)

    class Runtime:
        prompts = []
        stops = 0

        def submit_prompt(self, text):
            self.prompts.append(text)
            raise AssertionError("E-STOP must bypass inference")

        def emergency_stop(self):
            self.stops += 1
            future = Future()
            future.set_result(Stop(kind="stop"))
            return future

    synthesizer = Synthesizer()
    runtime = Runtime()

    result = process_voice_once(Recognizer(), synthesizer, runtime)

    assert result == Stop(kind="stop")
    assert runtime.prompts == []
    assert runtime.stops == 1
    assert synthesizer.messages == ["Emergency stop acknowledged."]


def test_voice_prompt_speaks_only_the_validated_runtime_result():
    class Recognizer:
        def listen_once(self):
            return "Set servo to 90 degrees"

    class Synthesizer:
        messages = []

        def speak(self, text):
            self.messages.append(text)

    class Runtime:
        prompts = []

        def submit_prompt(self, text):
            self.prompts.append(text)
            future = Future()
            future.set_result(ServoSet(kind="servo_set", angle_deg=90))
            return future

        def emergency_stop(self):
            raise AssertionError("ordinary prompt must not request E-STOP")

    synthesizer = Synthesizer()
    runtime = Runtime()

    result = process_voice_once(Recognizer(), synthesizer, runtime)

    assert runtime.prompts == ["Set servo to 90 degrees"]
    assert result == ServoSet(kind="servo_set", angle_deg=90)
    assert synthesizer.messages == ["Servo set to 90 degrees."]


def test_voice_blank_transcript_does_not_submit_a_command():
    class Recognizer:
        def listen_once(self):
            return ""

    class Synthesizer:
        messages = []

        def speak(self, text):
            self.messages.append(text)

    class Runtime:
        def submit_prompt(self, text):
            raise AssertionError("blank transcript must not be submitted")

        def emergency_stop(self):
            raise AssertionError("blank transcript is not E-STOP")

    synthesizer = Synthesizer()

    assert process_voice_once(Recognizer(), synthesizer, Runtime()) is None
    assert synthesizer.messages == ["I did not hear a command."]


def test_speech_synthesizer_uses_local_pyttsx3_engine():
    class Engine:
        messages = []

        def say(self, text):
            self.messages.append(text)

        def runAndWait(self):
            pass

    class Pyttsx3:
        engine = Engine()

        @classmethod
        def init(cls):
            return cls.engine

    synthesizer = Pyttsx3Synthesizer(pyttsx3_module=Pyttsx3)
    synthesizer.speak(spoken_result(SequenceResult("hidden-name-not-spoken", True, False)))

    assert Pyttsx3.engine.messages == ["Motion sequence completed."]
