"""Always-listening Ear QA self-monitor for awvoice.

Verifies synthesized speech against expected text (protected brand pronunciations,
digit parity, audio sanity) via AitherVoice's ``POST /phonemes/verify`` endpoint or
any local/callable verifier.

Three policies are supported:

* ``off``         -- no verification; zero overhead.
* ``async_audit`` -- play audio immediately and verify in the background; on a
  measured failure, fire ``on_correction(verdict)`` so the agent gets a real-time
  self-correction signal for the next turn.
* ``gate_reroll`` -- verify before playback and auto-reroll up to ``max_rerolls``
  times on FAIL, returning the first passing take (or the best candidate plus an
  ``on_correction`` callback if all attempts still fail).

Standard library only (optional ``httpx`` / local verifiers plug in via the
``EarVerifier`` protocol).
"""

from __future__ import annotations

import base64
import json
import os
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, Union

EAR_QA_MODES: Tuple[str, ...] = ("off", "async_audit", "gate_reroll")
DEFAULT_EAR_BASE_URL = "http://127.0.0.1:8084"
_STRIP_TTS_SUFFIXES = (
    "/phonemes/verify",
    "/voice/synthesize/stream",
    "/voice/synthesize",
    "/api/v1/synthesize",
    "/synthesize/stream",
    "/synthesize",
    "/voice/transcribe",
    "/api/v1/transcribe",
    "/transcribe",
)


def normalize_ear_qa_mode(
    mode: Optional[str],
    *,
    default: str = "off",
    strict: bool = True,
) -> str:
    """Normalize an Ear QA mode string to ``off``, ``async_audit``, or ``gate_reroll``."""
    raw = (mode or "").strip().lower()
    if not raw:
        return default
    if raw in ("none", "false", "0", "disabled"):
        return "off"
    if raw in EAR_QA_MODES:
        return raw
    if strict:
        raise ValueError(
            f"invalid ear_qa mode {mode!r} (expected one of: {', '.join(EAR_QA_MODES)})"
        )
    return default


def derive_ear_base_url(url: Optional[str]) -> str:
    """Derive the AitherVoice base URL from a TTS/STT/service URL."""
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        return ""
    parsed = urllib.parse.urlsplit(cleaned)
    path = parsed.path.rstrip("/")
    lower = path.lower()
    for suffix in _STRIP_TTS_SUFFIXES:
        if lower.endswith(suffix):
            path = path[: len(path) - len(suffix)].rstrip("/")
            break
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", "")).rstrip("/")


def default_ear_base_url(tts_url: Optional[str] = None) -> str:
    """Resolve the AitherVoice base URL for Ear QA from args or environment."""
    for candidate in (
        tts_url,
        os.environ.get("AWVOICE_EAR_URL"),
        os.environ.get("AITHER_VOICE_URL"),
        os.environ.get("AWVOICE_TTS_URL"),
    ):
        derived = derive_ear_base_url(candidate)
        if derived:
            return derived
    return DEFAULT_EAR_BASE_URL


def _ssl_context(ca_bundle: Optional[str]) -> Optional[ssl.SSLContext]:
    if not ca_bundle:
        return None
    return ssl.create_default_context(cafile=ca_bundle)


def _str_list(value: Any) -> List[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set)):
        out: List[str] = []
        for item in value:
            if isinstance(item, dict):
                out.append(json.dumps(item, sort_keys=True))
            elif item is not None:
                out.append(str(item))
        return out
    return [str(value)]


@dataclass
class EarVerdict:
    """Structured outcome of an Ear QA verification check."""

    passed: bool = True
    measured: bool = True
    failed_tokens: List[str] = field(default_factory=list)
    heard_phones: str = ""
    heard_text: str = ""
    digit_mismatches: List[str] = field(default_factory=list)
    latency_ms: float = 0.0
    repair_hint: str = ""
    attempts: int = 1
    mode: str = ""
    warnings: List[str] = field(default_factory=list)
    expected_text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "measured": bool(self.measured),
            "failed_tokens": list(self.failed_tokens),
            "heard_phones": str(self.heard_phones),
            "heard_text": str(self.heard_text),
            "digit_mismatches": list(self.digit_mismatches),
            "latency_ms": round(float(self.latency_ms), 2),
            "repair_hint": str(self.repair_hint),
            "attempts": int(self.attempts),
            "mode": str(self.mode),
            "warnings": list(self.warnings),
            "expected_text": str(self.expected_text),
        }

    as_dict = to_dict

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        *,
        expected_text: str = "",
        attempts: int = 1,
        mode: str = "",
        latency_ms: Optional[float] = None,
    ) -> "EarVerdict":
        """Build an ``EarVerdict`` from a JSON dict (e.g. ``/phonemes/verify`` response)."""
        if not isinstance(data, dict):
            return cls(
                passed=True,
                measured=False,
                latency_ms=float(latency_ms or 0.0),
                attempts=attempts,
                mode=mode,
                warnings=["ear_qa_invalid_payload"],
                expected_text=expected_text,
            )
        heard_phones_raw = data.get("heard_phones", "")
        if isinstance(heard_phones_raw, (list, tuple)):
            heard_phones = " ".join(str(x) for x in heard_phones_raw if x)
        elif isinstance(heard_phones_raw, dict):
            heard_phones = json.dumps(heard_phones_raw, sort_keys=True)
        else:
            heard_phones = str(heard_phones_raw or "")

        raw_latency = data.get("latency_ms")
        if raw_latency is None:
            resolved_latency = float(latency_ms or 0.0)
        else:
            try:
                resolved_latency = float(raw_latency)
            except (TypeError, ValueError):
                resolved_latency = float(latency_ms or 0.0)

        return cls(
            passed=bool(data.get("passed", True)),
            measured=bool(data.get("measured", True)),
            failed_tokens=_str_list(data.get("failed_tokens")),
            heard_phones=heard_phones,
            heard_text=str(data.get("heard_text") or ""),
            digit_mismatches=_str_list(data.get("digit_mismatches")),
            latency_ms=resolved_latency,
            repair_hint=str(data.get("repair_hint") or ""),
            attempts=int(data.get("attempts") or attempts),
            mode=str(data.get("mode") or mode),
            warnings=_str_list(data.get("warnings")),
            expected_text=str(data.get("expected_text") or expected_text),
        )

    def correction_event(self, *, text: str = "") -> str:
        """Render a concise ``[EAR_QA_SELF_CORRECTION]`` prompt/event line for the thinker."""
        spoken = (text or self.expected_text or "").strip()
        parts: List[str] = ["[EAR_QA_SELF_CORRECTION]"]
        if spoken:
            parts.append(f"spoken={spoken!r}")
        if self.failed_tokens:
            parts.append("failed_tokens=" + ", ".join(self.failed_tokens))
        if self.digit_mismatches:
            parts.append("digit_mismatches=" + ", ".join(self.digit_mismatches))
        if self.heard_phones:
            parts.append(f"heard_phones={self.heard_phones!r}")
        if self.heard_text:
            parts.append(f"heard_text={self.heard_text!r}")
        if self.repair_hint:
            parts.append(f"repair_hint={self.repair_hint!r}")
        parts.append(
            "Briefly correct any mispronounced name or number aloud on your next turn."
        )
        return " ".join(parts)

    def correction_payload(self, *, text: str = "") -> Dict[str, Any]:
        """Structured event dictionary emitted on uncorrected/async Ear QA failures."""
        spoken = (text or self.expected_text or "").strip()
        return {
            "event": "EAR_QA_SELF_CORRECTION",
            "message": self.correction_event(text=spoken),
            "spoken_text": spoken,
            "verdict": self.to_dict(),
        }


class EarVerifier(Protocol):
    """Protocol implemented by HTTP and callable Ear QA verifiers."""

    def verify(
        self,
        audio: bytes,
        expected_text: str,
        *,
        engine: str = "",
        filename: str = "utterance.wav",
    ) -> EarVerdict:
        """Check synthesized ``audio`` against ``expected_text``."""


class HttpEarVerifier:
    """HTTP Ear QA client targeting AitherVoice ``POST {base_url}/phonemes/verify``.

    Gracefully degrades to ``EarVerdict(passed=True, measured=False)`` if the
    endpoint returns HTTP 404/503 or cannot be reached, so speech playback is
    never crashed by a missing or restarting Ear QA endpoint.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_EAR_BASE_URL,
        *,
        timeout: float = 15.0,
        headers: Optional[Dict[str, str]] = None,
        ca_bundle: Optional[str] = None,
        opener: Optional[Callable[..., Any]] = None,
    ) -> None:
        cleaned = (base_url or DEFAULT_EAR_BASE_URL).strip().rstrip("/")
        if cleaned.lower().endswith("/phonemes/verify"):
            self.endpoint = cleaned
            self.base_url = cleaned[: -len("/phonemes/verify")]
        else:
            self.base_url = derive_ear_base_url(cleaned) or cleaned
            self.endpoint = self.base_url + "/phonemes/verify"
        self.timeout = float(timeout)
        self.headers = dict(headers or {})
        self._context = _ssl_context(ca_bundle)
        self._opener = opener

    def verify(
        self,
        audio: bytes,
        expected_text: str,
        *,
        engine: str = "",
        filename: str = "utterance.wav",
    ) -> EarVerdict:
        started = time.monotonic()
        payload = {
            "audio_base64": base64.b64encode(audio or b"").decode("ascii"),
            "expected_text": expected_text,
            "engine": engine or "",
            "filename": filename or "utterance.wav",
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        headers.update(self.headers)
        req = urllib.request.Request(
            self.endpoint, data=body, headers=headers, method="POST"
        )

        try:
            raw = self._send(req)
        except urllib.error.HTTPError as exc:
            elapsed = (time.monotonic() - started) * 1000.0
            detail = ""
            try:
                detail = exc.read()[:200].decode("utf-8", "replace")
            except Exception:
                detail = str(getattr(exc, "reason", ""))
            return EarVerdict(
                passed=True,
                measured=False,
                latency_ms=round(elapsed, 2),
                warnings=[f"ear_qa_http_{exc.code}: {detail}".strip()],
                expected_text=expected_text,
            )
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            elapsed = (time.monotonic() - started) * 1000.0
            return EarVerdict(
                passed=True,
                measured=False,
                latency_ms=round(elapsed, 2),
                warnings=[f"ear_qa_unreachable: {exc}"],
                expected_text=expected_text,
            )

        elapsed = (time.monotonic() - started) * 1000.0
        try:
            parsed = json.loads(raw.decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError) as exc:
            return EarVerdict(
                passed=True,
                measured=False,
                latency_ms=round(elapsed, 2),
                warnings=[f"ear_qa_bad_json: {exc}"],
                expected_text=expected_text,
            )

        return EarVerdict.from_dict(
            parsed,
            expected_text=expected_text,
            latency_ms=round(elapsed, 2),
        )

    def verify_file(
        self,
        audio_path: Union[str, Path],
        expected_text: str,
        *,
        engine: str = "",
    ) -> EarVerdict:
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        return self.verify(
            path.read_bytes(),
            expected_text,
            engine=engine,
            filename=path.name,
        )

    def _send(self, req: urllib.request.Request) -> bytes:
        if self._opener is not None:
            with self._opener(req, timeout=self.timeout) as resp:
                return resp.read()
        with urllib.request.urlopen(
            req, timeout=self.timeout, context=self._context
        ) as resp:
            return resp.read()


class CallableEarVerifier:
    """Wrap a plain callable for deterministic unit tests and local custom verifiers.

    The callable may accept ``(audio, expected_text, *, engine, filename)`` or
    simply ``(audio, expected_text)`` and may return an ``EarVerdict``, a dict,
    or a bool.
    """

    def __init__(self, fn: Callable[..., Any]) -> None:
        self._fn = fn

    def verify(
        self,
        audio: bytes,
        expected_text: str,
        *,
        engine: str = "",
        filename: str = "utterance.wav",
    ) -> EarVerdict:
        started = time.monotonic()
        try:
            raw = self._fn(audio, expected_text, engine=engine, filename=filename)
        except TypeError:
            raw = self._fn(audio, expected_text)
        elapsed = (time.monotonic() - started) * 1000.0

        if isinstance(raw, EarVerdict):
            if not raw.expected_text:
                raw.expected_text = expected_text
            if raw.latency_ms <= 0.0:
                raw.latency_ms = round(elapsed, 2)
            return raw
        if isinstance(raw, dict):
            return EarVerdict.from_dict(
                raw, expected_text=expected_text, latency_ms=round(elapsed, 2)
            )
        return EarVerdict(
            passed=bool(raw),
            measured=True,
            latency_ms=round(elapsed, 2),
            expected_text=expected_text,
        )

    def verify_file(
        self,
        audio_path: Union[str, Path],
        expected_text: str,
        *,
        engine: str = "",
    ) -> EarVerdict:
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        return self.verify(
            path.read_bytes(),
            expected_text,
            engine=engine,
            filename=path.name,
        )


def ear_verify(
    audio: Union[bytes, bytearray, str, Path],
    expected_text: str,
    *,
    base_url: Optional[str] = None,
    verifier: Optional[EarVerifier] = None,
    engine: str = "",
    filename: str = "",
    timeout: float = 15.0,
    headers: Optional[Dict[str, str]] = None,
    ca_bundle: Optional[str] = None,
) -> EarVerdict:
    """Verify an audio clip (raw bytes or file path) against ``expected_text``."""
    if isinstance(audio, (bytes, bytearray)):
        audio_bytes = bytes(audio)
        resolved_name = filename or "utterance.wav"
    else:
        path = Path(audio)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        audio_bytes = path.read_bytes()
        resolved_name = filename or path.name

    active_verifier = verifier or HttpEarVerifier(
        base_url or default_ear_base_url(),
        timeout=timeout,
        headers=headers,
        ca_bundle=ca_bundle,
    )
    return active_verifier.verify(
        audio_bytes,
        expected_text,
        engine=engine,
        filename=resolved_name,
    )


def _invoke_speaker(speaker: Any, text: str) -> Tuple[bytes, str]:
    """Call either a ``Speaker`` protocol object or a plain callable."""
    speak = getattr(speaker, "speak", None)
    result = speak(text) if callable(speak) else speaker(text)
    if isinstance(result, tuple):
        audio, fmt = result[0], result[1]
        return bytes(audio or b""), str(fmt or "wav")
    return bytes(result or b""), "wav"


def _verdict_rank(verdict: EarVerdict) -> Tuple[int, int, int]:
    """Higher tuple is better when choosing the best failed candidate."""
    issues = len(verdict.failed_tokens) + len(verdict.digit_mismatches)
    return (
        1 if verdict.passed else 0,
        1 if verdict.measured else 0,
        -issues,
    )


class SelfMonitor:
    """Always-listening Ear QA monitor that wraps any ``Speaker``.

    Can be used directly as a ``Speaker`` (via ``SelfMonitor(..., speaker=sp)`` or
    ``monitor.wrap(sp)``) or passed to ``VoiceLoop(..., self_monitor=monitor)``.
    """

    def __init__(
        self,
        verifier: Optional[EarVerifier],
        mode: str = "gate_reroll",
        max_rerolls: int = 2,
        on_correction: Optional[Callable[[EarVerdict], None]] = None,
        *,
        speaker: Optional[Any] = None,
        engine: str = "",
        on_verdict: Optional[Callable[[EarVerdict], None]] = None,
        repair_fn: Optional[Callable[[str, EarVerdict], str]] = None,
    ) -> None:
        self.verifier = verifier
        self.mode = normalize_ear_qa_mode(mode)
        self.max_rerolls = max(0, int(max_rerolls))
        self.on_correction = on_correction
        self.speaker = speaker
        self.engine = engine or ""
        self.on_verdict = on_verdict
        self.repair_fn = repair_fn
        self.last_verdict: Optional[EarVerdict] = None
        self._lock = threading.Lock()
        self._pending: List[threading.Thread] = []

    def wrap(self, speaker: Any) -> "SelfMonitor":
        """Return a new ``SelfMonitor`` bound to ``speaker`` with the same policy."""
        return SelfMonitor(
            self.verifier,
            mode=self.mode,
            max_rerolls=self.max_rerolls,
            on_correction=self.on_correction,
            speaker=speaker,
            engine=self.engine,
            on_verdict=self.on_verdict,
            repair_fn=self.repair_fn,
        )

    def speak(self, text: str) -> Tuple[bytes, str]:
        """``Speaker`` protocol adapter: synthesize with active Ear QA policy."""
        audio, fmt, _ = self.speak_verified(text)
        return audio, fmt

    def speak_verified(
        self,
        text: str,
        *,
        speaker: Optional[Any] = None,
        engine: Optional[str] = None,
        on_correction: Optional[Callable[[EarVerdict], None]] = None,
        wait_async: bool = False,
    ) -> Tuple[bytes, str, EarVerdict]:
        """Synthesize ``text`` and apply Ear QA according to ``self.mode``.

        Returns ``(audio_bytes, audio_format, EarVerdict)``.
        """
        active_speaker = speaker if speaker is not None else self.speaker
        if active_speaker is None:
            raise ValueError(
                "SelfMonitor.speak_verified requires a speaker (pass speaker= or wrap())"
            )
        active_engine = self.engine if engine is None else engine

        if self.mode == "off" or self.verifier is None:
            audio, fmt = _invoke_speaker(active_speaker, text)
            verdict = EarVerdict(
                passed=True,
                measured=False,
                mode="off",
                attempts=1,
                expected_text=text,
            )
            self._record(verdict)
            return audio, fmt, verdict

        if self.mode == "async_audit":
            return self._speak_async_audit(
                text,
                active_speaker,
                engine=active_engine,
                extra_on_correction=on_correction,
                wait_async=wait_async,
            )

        return self._speak_gate_reroll(
            text,
            active_speaker,
            engine=active_engine,
            extra_on_correction=on_correction,
        )

    def wait_pending(self, timeout: float = 5.0) -> None:
        """Wait for any in-flight ``async_audit`` background checks to finish."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            with self._lock:
                threads = [t for t in self._pending if t.is_alive()]
                self._pending = threads
            if not threads:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            threads[0].join(timeout=remaining)

    flush = wait_pending

    def _speak_gate_reroll(
        self,
        text: str,
        speaker: Any,
        *,
        engine: str,
        extra_on_correction: Optional[Callable[[EarVerdict], None]],
    ) -> Tuple[bytes, str, EarVerdict]:
        total_attempts = 1 + self.max_rerolls
        best_audio = b""
        best_fmt = "wav"
        best_verdict: Optional[EarVerdict] = None
        current_text = text

        for attempt in range(1, total_attempts + 1):
            audio, fmt = _invoke_speaker(speaker, current_text)
            filename = f"utterance.{fmt or 'wav'}"
            verdict = self._safe_verify(
                audio, text, engine=engine, filename=filename
            )
            verdict.attempts = attempt
            verdict.mode = "gate_reroll"
            verdict.expected_text = text

            if best_verdict is None or _verdict_rank(verdict) >= _verdict_rank(best_verdict):
                best_audio, best_fmt, best_verdict = audio, fmt, verdict

            if verdict.passed or not verdict.measured:
                self._record(verdict)
                return audio, fmt, verdict

            if attempt < total_attempts and self.repair_fn is not None:
                try:
                    repaired = self.repair_fn(text, verdict)
                    if repaired and repaired.strip():
                        current_text = repaired
                except Exception as exc:
                    print(f"awvoice: ear repair_fn failed: {exc!r}", file=sys.stderr)

        assert best_verdict is not None
        best_verdict.attempts = total_attempts
        self._record(best_verdict)
        if best_verdict.measured and not best_verdict.passed:
            self._fire_correction(best_verdict, extra_on_correction)
        return best_audio, best_fmt, best_verdict

    def _speak_async_audit(
        self,
        text: str,
        speaker: Any,
        *,
        engine: str,
        extra_on_correction: Optional[Callable[[EarVerdict], None]],
        wait_async: bool,
    ) -> Tuple[bytes, str, EarVerdict]:
        audio, fmt = _invoke_speaker(speaker, text)
        filename = f"utterance.{fmt or 'wav'}"

        if wait_async:
            verdict = self._run_audit(
                audio,
                text,
                engine=engine,
                filename=filename,
                extra_on_correction=extra_on_correction,
            )
            return audio, fmt, verdict

        pending_verdict = EarVerdict(
            passed=True,
            measured=False,
            mode="async_audit",
            attempts=1,
            warnings=["async_audit_pending"],
            expected_text=text,
        )

        thread = threading.Thread(
            target=self._run_audit,
            args=(audio, text),
            kwargs={
                "engine": engine,
                "filename": filename,
                "extra_on_correction": extra_on_correction,
            },
            name="awvoice-ear-audit",
            daemon=True,
        )
        with self._lock:
            self._pending = [t for t in self._pending if t.is_alive()]
            self._pending.append(thread)
        thread.start()
        return audio, fmt, pending_verdict

    def _run_audit(
        self,
        audio: bytes,
        text: str,
        *,
        engine: str,
        filename: str,
        extra_on_correction: Optional[Callable[[EarVerdict], None]],
    ) -> EarVerdict:
        verdict = self._safe_verify(audio, text, engine=engine, filename=filename)
        verdict.mode = "async_audit"
        verdict.attempts = 1
        verdict.expected_text = text
        self._record(verdict)
        if verdict.measured and not verdict.passed:
            self._fire_correction(verdict, extra_on_correction)
        return verdict

    def _safe_verify(
        self,
        audio: bytes,
        expected_text: str,
        *,
        engine: str,
        filename: str,
    ) -> EarVerdict:
        assert self.verifier is not None
        try:
            return self.verifier.verify(
                audio, expected_text, engine=engine, filename=filename
            )
        except Exception as exc:
            return EarVerdict(
                passed=True,
                measured=False,
                warnings=[f"ear_qa_verifier_error: {exc}"],
                expected_text=expected_text,
            )

    def _record(self, verdict: EarVerdict) -> None:
        with self._lock:
            self.last_verdict = verdict
        if self.on_verdict is not None:
            try:
                self.on_verdict(verdict)
            except Exception as exc:
                print(f"awvoice: on_verdict failed: {exc!r}", file=sys.stderr)

    def _fire_correction(
        self,
        verdict: EarVerdict,
        extra_on_correction: Optional[Callable[[EarVerdict], None]],
    ) -> None:
        for cb in (self.on_correction, extra_on_correction):
            if cb is None:
                continue
            try:
                cb(verdict)
            except Exception as exc:
                print(f"awvoice: on_correction failed: {exc!r}", file=sys.stderr)
