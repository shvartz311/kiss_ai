"""Voice input without an OpenAI key: :mod:`kiss.server.aws_speech`.

The daemon's real requests go, signed with stand-in credentials, to
:class:`AwsApi`, a local stand-in for Amazon Transcribe and Amazon
Translate (``AWS_ENDPOINT_URL_TRANSCRIBE`` / ``_TRANSLATE``) that
answers what a test tells it to and keeps what it was asked.  What
the services make of real speech is measured, not tested: the numbers
are in the module's docstring.

Not reachable here: a request that cannot be made at all (no network);
the branch is the same ``except`` an answer of AWS's refusal takes.
"""

from __future__ import annotations

import base64
import http.server
import io
import json
import os
import threading
import wave
from typing import Any
from unittest import IsolatedAsyncioTestCase

from kiss.core import config as config_module
from kiss.server import aws_speech
from kiss.server.dictation import transcribe
from kiss.server.speech import transcribe_pcm
from kiss.tests.server.test_voice_dual_check import _tone_pcm

SPEECH = _tone_pcm(1.0)


class AwsApi:
    """A local Transcribe and Translate that answer as scripted."""

    def __init__(self, heard: list[dict[str, Any]], status: int = 200) -> None:
        self.heard = heard
        self.status = status
        self.asked: list[tuple[str, dict[str, Any], str]] = []
        api = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                target = self.headers["X-Amz-Target"]
                api.asked.append((target, body, self.headers["Authorization"]))
                if api.status != 200:
                    answer: dict[str, Any] = {"__type": "AccessDeniedException"}
                elif target == "Transcribe.TranscribeAudio":
                    heard = api.heard[min(len(api.asked) - 1, len(api.heard) - 1)]
                    metadata = {"LanguageCode": heard["language"]} if heard["language"] else {}
                    answer = {"TranscriptResponse": {
                        "Metadata": metadata,
                        "Results": {"Transcript": heard["text"]},
                    }}
                else:
                    answer = {"TranslatedText": f"English of {body['Text']}"}
                data = json.dumps(answer).encode()
                self.send_response(api.status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/"

    def targets(self) -> list[str]:
        """Return the operations asked for, in order."""
        return [target.split(".")[-1] for target, _, _ in self.asked]

    def close(self) -> None:
        """Stop the server."""
        self.server.shutdown()
        self.server.server_close()


def _restore_env(key: str, value: str | None) -> None:
    """Put the environment variable *key* back to *value* (``None``: unset)."""
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value


def use_aws_api(test: Any, heard: list[dict[str, Any]], status: int = 200) -> AwsApi:
    """Start an :class:`AwsApi` for *test*, with no OpenAI key, and send AWS requests to it."""
    api = AwsApi(heard, status)
    test.addCleanup(api.close)
    env = {
        "AWS_ENDPOINT_URL_TRANSCRIBE": api.url,
        "AWS_ENDPOINT_URL_TRANSLATE": api.url,
        "AWS_ACCESS_KEY_ID": "AKIDKISSTEST",
        "AWS_SECRET_ACCESS_KEY": "kiss-test-secret",
        "AWS_REGION": "us-west-2",
        "AWS_CONFIG_FILE": os.devnull,
        "AWS_SHARED_CREDENTIALS_FILE": os.devnull,
    }
    for key in (*env, "OPENAI_API_KEY", "AWS_ROLE_ARN", "AWS_WEB_IDENTITY_TOKEN_FILE",
                "AWS_PROFILE", "AWS_SESSION_TOKEN"):
        test.addCleanup(_restore_env, key, os.environ.get(key))
        os.environ.pop(key, None)
    os.environ.update(env)
    saved_key = config_module.DEFAULT_CONFIG.OPENAI_API_KEY
    config_module.DEFAULT_CONFIG.OPENAI_API_KEY = ""
    test.addCleanup(setattr, config_module.DEFAULT_CONFIG, "OPENAI_API_KEY", saved_key)
    aws_speech._session.cache_clear()
    test.addCleanup(aws_speech._session.cache_clear)
    return api


def _wav_pcm(body: dict[str, Any]) -> bytes:
    """Return the PCM of the WAV a TranscribeAudio request carries."""
    data = base64.b64decode(body["Media"]["MediaBytes"])
    with wave.open(io.BytesIO(data)) as audio:
        frames: bytes = audio.readframes(audio.getnframes())
    return frames


class AwsSpeechTest(IsolatedAsyncioTestCase):
    """What the composer's mic and the wake word get from AWS."""

    async def test_the_mic_types_english_and_translates_other_speech(self) -> None:
        for heard, transcript, targets in (
            ([{"text": "Fix the bug.", "language": "en-US"}],
             {"text": "Fix the bug.", "language": "en"}, ["TranscribeAudio"]),
            # Other speech is heard again for the translation.
            ([{"text": "Corrige le bug.", "language": "fr-FR"}],
             {"text": "English of Corrige le bug.", "language": "fr"},
             ["TranscribeAudio", "TranscribeAudio", "TranslateText"]),
            # The product's name: transcribe_pcm decides, and drops nothing of it.
            ([{"text": "Tell Sorcar to commit.", "language": "en-US"}],
             {"text": "Tell Sorcar to commit.", "language": "en"},
             ["TranscribeAudio", "TranscribeAudio"]),
            # No words in it, or none in a language Transcribe knows.
            ([{"text": "", "language": None}], {"text": "", "language": None}, ["TranscribeAudio"]),
        ):
            with self.subTest(heard=heard):
                api = use_aws_api(self, heard)
                self.assertEqual(await transcribe(SPEECH), transcript)
                self.assertEqual(api.targets(), targets)
                target, body, authorization = api.asked[0]
                self.assertEqual(_wav_pcm(body), SPEECH)
                self.assertEqual(body["LanguageDetectionMode"], "IDENTIFY_LANGUAGE")
                self.assertEqual(body["VocabularySettings"],
                                 [{"Language": "en", "Phrases": [{"Text": "Sorcar"}]}])
                self.assertIn("Credential=AKIDKISSTEST/", authorization)
                self.assertIn("/us-west-2/transcribe/aws4_request", authorization)
        api = use_aws_api(self, [{"text": "Hola.", "language": "es-US"}])
        await transcribe(SPEECH)
        _, body, authorization = api.asked[-1]
        self.assertEqual(
            body, {"Text": "Hola.", "SourceLanguageCode": "es", "TargetLanguageCode": "en"},
        )
        self.assertIn("/us-west-2/translate/aws4_request", authorization)

    async def test_a_refusal_types_nothing_and_says_why(self) -> None:
        api = use_aws_api(self, [], status=400)
        self.assertEqual(await transcribe(SPEECH), {"text": "", "language": None})
        self.assertEqual(api.targets(), ["TranscribeAudio", "TranscribeAudio"])
        with self.assertRaisesRegex(RuntimeError, "transcribe answered 400: .*AccessDenied"):
            aws_speech.transcription_reply(b"RIFF")

    async def test_no_credentials_types_nothing(self) -> None:
        use_aws_api(self, [])
        for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
            os.environ.pop(key)
        os.environ["AWS_EC2_METADATA_DISABLED"] = "true"
        self.addCleanup(os.environ.pop, "AWS_EC2_METADATA_DISABLED", None)
        with self.assertRaisesRegex(RuntimeError, "no AWS credentials"):
            aws_speech.transcription_reply(b"RIFF")

    def test_the_wake_word_is_confirmed_and_cut(self) -> None:
        use_aws_api(self, [{"text": "Hey Sorcar, run the tests.", "language": "en-US"}])
        self.assertEqual(transcribe_pcm(SPEECH, expect_wake_prefix=True),
                         {"text": "run the tests.", "language": "en"})
        use_aws_api(self, [{"text": "Run the tests.", "language": "en-US"}])
        self.assertEqual(transcribe_pcm(SPEECH, expect_wake_prefix=True),
                         {"text": "", "language": None})

    def test_an_openai_key_keeps_voice_on_openai(self) -> None:
        use_aws_api(self, [])
        self.assertTrue(aws_speech.enabled())
        os.environ["OPENAI_API_KEY"] = "sk-kiss-aws-speech-test"
        self.assertFalse(aws_speech.enabled())
