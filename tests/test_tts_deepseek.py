import http.client
import io
import json
from fractions import Fraction

import numpy as np
import pytest
from obliviousmic.sdk import AudioFormat, PortBundle, PrepareContext, StreamContext, TextSegment

from modules.tts.network import Module
from modules.tts.providers import Client, TTSError
from tests.test_tts import config


def settings(**change):
    return config(**{"provider": "deepseek", "deepseek_api_key": "fixture-deepseek-key", **change})


def response(body, framing=None, *, media_type="audio/pcm"):
    if framing is None:
        framing = f"Content-Length: {len(body)}"
    headers = f"HTTP/1.1 200 OK\r\nContent-Type: {media_type}\r\n{framing}\r\n\r\n".encode()

    class Socket:
        def makefile(self, _mode):
            return io.BytesIO(headers + body)

    message = http.client.HTTPResponse(Socket())
    message.begin()
    return message


@pytest.mark.parametrize(
    "change, voice, filter_markdown",
    [
        ({}, "stella", True),
        ({"deepseek_voice_id": "tide", "deepseek_filter_markdown": False}, "tide", False),
    ],
)
def test_deepseek_posts_complete_text_and_decodes_chunked_pcm(change, voice, filter_markdown):
    calls = []
    pcm = np.array([-32768, -1, 0, 32767], dtype="<i2")
    data = pcm.tobytes()

    def open(request, *, timeout):
        calls.append(request)
        assert 0 < timeout <= 25
        # HTTP chunks can split a signed 16-bit sample.
        return response(
            b"1\r\n" + data[:1] + b"\r\n7\r\n" + data[1:] + b"\r\n0\r\n\r\n",
            "Transfer-Encoding: chunked",
        )

    samples = Client(settings(language="ja", **change), open).synthesize("你好 **DeepSeek**", "zh")
    (request,) = calls
    assert request.get_method() == "POST"
    assert request.full_url == "https://api.deepseek.com/v1/tools/tts"
    assert request.get_header("Authorization") == "Bearer fixture-deepseek-key"
    assert request.get_header("Content-type") == "application/json"
    assert request.get_header("Accept") == "audio/pcm"
    assert json.loads(request.data) == {
        "text": "你好 **DeepSeek**",
        "voice_id": voice,
        "format": "pcm",
        "filter_markdown": filter_markdown,
    }
    assert samples.dtype == np.float32 and samples.shape == (4, 1)
    np.testing.assert_array_equal(samples[:, 0], pcm.astype(np.float32) / 32768)


@pytest.mark.parametrize(
    "body, framing, media_type, code",
    [
        (b"", None, "audio/pcm", "tts_audio_response_invalid"),
        (b"\x00", None, "audio/pcm", "tts_audio_response_invalid"),
        (b"{}", None, "application/json", "tts_audio_response_invalid"),
        (b"\x00\x00", "Content-Length: 4", "audio/pcm", "tts_provider_unavailable_or_timeout"),
        (bytes(48002), None, "audio/pcm", "tts_response_exceeds_limit"),
    ],
    ids=["empty", "partial-sample", "json", "truncated-content-length", "over-duration"],
)
def test_deepseek_rejects_invalid_or_excess_audio(body, framing, media_type, code):
    def open(*_args, **_kwargs):
        return response(body, framing, media_type=media_type)

    with pytest.raises(TTSError, match=code):
        Client(settings(maximum_audio_seconds=1), open).synthesize("test")


def test_deepseek_interrupted_chunked_body_skips_utterance_and_next_message_uses_new_settings():
    calls = []
    pcm = bytes(960)

    def open(request, **_kwargs):
        calls.append(json.loads(request.data))
        if len(calls) == 1:
            return response(b"2\r\n\x00\x00\r\n", "Transfer-Encoding: chunked")
        return response(pcm)

    def text(segment_id):
        segment = TextSegment(segment_id, "test", Fraction(0), Fraction(1))
        return PortBundle({"text": (segment.to_packet("keyboard"),)})

    worker = Module(lambda config: Client(config, open))
    worker.prepare(PrepareContext("tts", {}, {"audio": AudioFormat(24000)}), settings())
    worker.start(StreamContext())
    assert not any(worker.process(text("interrupted")).ports.values())
    assert worker.report_monitor()["request_error_code"] == "tts_provider_unavailable_or_timeout"

    worker.update_parameters({"deepseek_voice_id": "tide", "deepseek_filter_markdown": False})
    assert not any(worker.process(text("interrupted")).ports.values())
    output = worker.process(text("next"))
    (audio,) = output.ports["audio"]
    assert audio.frames == 480 and audio.media_start == 0
    assert audio.flags == frozenset({"generated"}) and len(output.ports["text"]) == 1
    assert [call["voice_id"] for call in calls] == ["stella", "tide"]
    assert calls[1]["filter_markdown"] is False
    assert worker.report_monitor() == {
        "request_successes": 1,
        "request_failures": 1,
        "request_error_code": None,
    }
