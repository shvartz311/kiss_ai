# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Speech to text on AWS for a daemon that has no OpenAI key.

Without an OpenAI key the voice input asks Amazon Transcribe
(``TranscribeAudio``, one request per utterance, no S3) for the words
and the spoken language, and Amazon Translate for the English of speech
in another language.  The daemon's AWS credentials sign the requests
(an IRSA role on a pod); they need ``transcribe:TranscribeAudio`` and
``translate:TranslateText``.  ``AWS_ENDPOINT_URL_TRANSCRIBE`` and
``AWS_ENDPOINT_URL_TRANSLATE`` redirect the requests, as they do the
AWS SDKs'.

Measured on 8 Dec 2026 with ten synthesized commands (seven English,
one French, one Spanish, one Russian) in us-west-2: Transcribe wrote
every English word, and the wake word as "Sorcar" or "Sircar" with
"Sorcar" in its inline vocabulary ("Hazergar" and "Sarkar" without
it), in 0.3 to 0.7 s; Translate gave the English of the French and the
Spanish ones in 0.1 s.  TranscribeAudio knows eleven languages (en, de,
es, fr, it, pt, ja, ko and three of Chinese): the Russian command came
back without words.  Hebrew and Ukrainian are not among them either.
"""

from __future__ import annotations

import base64
import functools
import json
import os
from typing import Any

import httpx
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.session import Session, get_session

from kiss.core import config as config_module

#: Words Transcribe is told to expect, as it should write them.
VOCABULARY = [{"Text": "Sorcar"}]
#: Bound of one Transcribe or Translate request.
REQUEST_TIMEOUT_SECONDS = 15.0
_TARGETS = {
    "transcribe": "Transcribe.TranscribeAudio",
    "translate": "AWSShineFrontendService_20170701.TranslateText",
}


def enabled() -> bool:
    """Return whether voice input goes to AWS: no OpenAI key is configured."""
    return not (
        os.environ.get("OPENAI_API_KEY", "")
        or config_module.DEFAULT_CONFIG.OPENAI_API_KEY
    )


@functools.cache
def _session() -> Session:
    """Return the AWS session whose credentials sign every request.

    One for the process: its credentials renew themselves, and a new
    session would ask STS for new ones on every utterance.
    """
    return get_session()


def _call(service: str, body: dict[str, Any]) -> dict[str, Any]:
    """Send one signed JSON request to *service* and return its answer.

    Args:
        service: ``"transcribe"`` or ``"translate"``.
        body: The request's parameters.

    Returns:
        The decoded JSON answer.

    Raises:
        httpx.HTTPError: The request could not be made.
        RuntimeError: No AWS credentials were found, or AWS refused the
            request (the message says why, an AccessDenied for one).
    """
    session = _session()
    credentials = session.get_credentials()
    if credentials is None:
        raise RuntimeError("no AWS credentials for voice input")
    region = session.get_config_variable("region") or "us-west-2"
    url = os.environ.get(f"AWS_ENDPOINT_URL_{service.upper()}", "").strip() or (
        f"https://{service}.{region}.amazonaws.com/"
    )
    request = AWSRequest(
        method="POST",
        url=url,
        data=json.dumps(body),
        headers={
            "Content-Type": "application/x-amz-json-1.1",
            "X-Amz-Target": _TARGETS[service],
        },
    )
    SigV4Auth(credentials.get_frozen_credentials(), service, region).add_auth(request)
    answer = httpx.post(
        url,
        content=request.body,
        headers=dict(request.headers),
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    if answer.is_error:
        raise RuntimeError(f"{service} answered {answer.status_code}: {answer.text[:300]}")
    result: dict[str, Any] = answer.json()
    return result


def transcribe_wav(wav: bytes) -> tuple[str, str | None]:
    """Return the words of *wav* as spoken and the base tag of their language.

    Args:
        wav: The utterance as a WAV file.

    Returns:
        ``(text, language)``: ``language`` is a base tag such as
        ``"en"``, ``None`` when Transcribe named none.
    """
    reply = _call("transcribe", {
        "Media": {"MediaBytes": base64.b64encode(wav).decode()},
        "LanguageDetectionMode": "IDENTIFY_LANGUAGE",
        "VocabularySettings": [{"Language": "en", "Phrases": VOCABULARY}],
    })["TranscriptResponse"]
    text = str(reply["Results"].get("Transcript", "")).strip()
    code = str(reply.get("Metadata", {}).get("LanguageCode", "")).split("-")[0]
    return text, code.lower() or None


def transcription_reply(wav: bytes) -> str:
    """Return what a transcription agent would: the language tag, then the English.

    Args:
        wav: The utterance as a WAV file.

    Returns:
        Two lines for :func:`kiss.server.speech.parse_transcription_reply`:
        the spoken language and the English of the words (Translate's,
        when they are not English); the words alone when Transcribe
        named no language.
    """
    text, language = transcribe_wav(wav)
    if language is None:
        return text
    if text and language != "en":
        text = str(_call("translate", {
            "Text": text,
            "SourceLanguageCode": language,
            "TargetLanguageCode": "en",
        })["TranslatedText"])
    return f"{language}\n{text}"
