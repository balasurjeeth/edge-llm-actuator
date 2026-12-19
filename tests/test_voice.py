import json

import pytest

from edge_actuator.voice import VoskPushToTalkRecognizer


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
