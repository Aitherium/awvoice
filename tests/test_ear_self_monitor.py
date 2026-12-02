"""Offline unit tests for awvoice Ear QA self-monitor, VoiceLoop hook, and CLI.

    cd AitherOS/packages/awvoice && python3 -m pytest tests/test_ear_self_monitor.py -q
"""

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from awvoice.cli import main as cli_main
from awvoice.ear import (
    CallableEarVerifier,
    EarVerdict,
    HttpEarVerifier,
    SelfMonitor,
    derive_ear_base_url,
    ear_verify,
)
from awvoice.loop import (
    CallableSpeaker,
    CallableThinker,
    CallableTranscriber,
    OpenAICompatThinker,
    VoiceLoop,
)


# ---------------------------------------------------------------------------
# EarVerdict & helpers
# ---------------------------------------------------------------------------

class TestEarVerdict:
    def test_round_trip_and_correction_event(self):
        raw = {
            "passed": False,
            "measured": True,
            "failed_tokens": ["AitherOS"],
            "heard_phones": "aɪ ð ɚ",
            "heard_text": "either O S on port 8433",
            "digit_mismatches": ["8443!=8433"],
            "latency_ms": 42.5,
            "repair_hint": "Speak 'Aither O S' and 'eighty four forty three'",
            "attempts": 2,
            "mode": "gate_reroll",
        }
        verdict = EarVerdict.from_dict(raw, expected_text="AitherOS on port 8443")
        assert verdict.passed is False
        assert verdict.measured is True
        assert verdict.failed_tokens == ["AitherOS"]
        assert verdict.digit_mismatches == ["8443!=8433"]
        assert verdict.attempts == 2

        dumped = verdict.to_dict()
        assert dumped["passed"] is False
        assert dumped["heard_phones"] == "aɪ ð ɚ"
        assert dumped["repair_hint"] == raw["repair_hint"]

        msg = verdict.correction_event()
        assert msg.startswith("[EAR_QA_SELF_CORRECTION]")
        assert "AitherOS" in msg
        assert "8443!=8433" in msg
        assert "aɪ ð ɚ" in msg

        payload = verdict.correction_payload()
        assert payload["event"] == "EAR_QA_SELF_CORRECTION"
        assert payload["verdict"]["failed_tokens"] == ["AitherOS"]

    def test_derive_ear_base_url_strips_tts_suffixes(self):
        assert derive_ear_base_url("http://127.0.0.1:8084/synthesize") == "http://127.0.0.1:8084"
        assert derive_ear_base_url("http://127.0.0.1:8084/voice/synthesize") == "http://127.0.0.1:8084"
        assert derive_ear_base_url("http://127.0.0.1:8084/api/v1/synthesize") == "http://127.0.0.1:8084"
        assert derive_ear_base_url("http://127.0.0.1:8084/") == "http://127.0.0.1:8084"


# ---------------------------------------------------------------------------
# SelfMonitor modes
# ---------------------------------------------------------------------------

class TestSelfMonitor:
    def test_gate_reroll_retries_fail_then_passes(self):
        takes = [b"BAD_TAKE_1", b"GOOD_TAKE_2"]
        synth_calls = []

        def speak(text):
            idx = len(synth_calls)
            synth_calls.append(text)
            return takes[idx], "wav"

        def verify(audio, expected_text, engine="", filename=""):
            if audio == b"BAD_TAKE_1":
                return EarVerdict(
                    passed=False,
                    measured=True,
                    failed_tokens=["AitherOS"],
                    heard_phones="aɪ ð ɚ",
                    repair_hint="Say Aither O S",
                )
            return EarVerdict(
                passed=True,
                measured=True,
                heard_phones="eɪ θ ɚ",
                heard_text=expected_text,
            )

        corrections = []
        monitor = SelfMonitor(
            CallableEarVerifier(verify),
            mode="gate_reroll",
            max_rerolls=2,
            on_correction=corrections.append,
        )
        audio, fmt, verdict = monitor.speak_verified(
            "Welcome to AitherOS.", speaker=CallableSpeaker(speak)
        )
        assert audio == b"GOOD_TAKE_2"
        assert fmt == "wav"
        assert verdict.passed is True
        assert verdict.measured is True
        assert verdict.attempts == 2
        assert verdict.mode == "gate_reroll"
        assert len(synth_calls) == 2
        assert corrections == []

    def test_gate_reroll_exhausted_picks_best_and_fires_correction(self):
        takes = [b"TAKE_2_ERRORS", b"TAKE_1_ERROR", b"TAKE_2_ERRORS_AGAIN"]
        idx = {"n": 0}

        def speak(text):
            out = takes[idx["n"]]
            idx["n"] += 1
            return out, "wav"

        def verify(audio, expected_text):
            if audio == b"TAKE_1_ERROR":
                return EarVerdict(
                    passed=False,
                    measured=True,
                    failed_tokens=["AitherCert"],
                    heard_phones="aɪ ð ɚ",
                )
            return EarVerdict(
                passed=False,
                measured=True,
                failed_tokens=["AitherCert"],
                digit_mismatches=["8443!=8433"],
                heard_phones="iː ð ɚ",
            )

        corrections = []
        wrapped = SelfMonitor(
            CallableEarVerifier(verify),
            mode="gate_reroll",
            max_rerolls=2,
            on_correction=corrections.append,
        ).wrap(CallableSpeaker(speak))

        audio, fmt, verdict = wrapped.speak_verified("AitherCert listens on 8443")
        assert audio == b"TAKE_1_ERROR"
        assert fmt == "wav"
        assert verdict.passed is False
        assert verdict.attempts == 3
        assert len(corrections) == 1
        assert corrections[0].failed_tokens == ["AitherCert"]

    def test_async_audit_fires_on_correction_without_blocking(self):
        gate = threading.Event()
        corrections = []

        def verify(audio, expected_text):
            gate.wait(timeout=2.0)
            return EarVerdict(
                passed=False,
                measured=True,
                failed_tokens=["AitherOS"],
                heard_phones="aɪ ð ɚ",
                heard_text="either OS",
                repair_hint="Pronounce Aither as AY-ther",
            )

        monitor = SelfMonitor(
            CallableEarVerifier(verify),
            mode="async_audit",
            on_correction=corrections.append,
        )
        audio, fmt, immediate_verdict = monitor.speak_verified(
            "AitherOS is ready.",
            speaker=CallableSpeaker(lambda t: (b"AUDIO_STREAM", "mp3")),
        )
        # Returned immediately before the background audit finished.
        assert audio == b"AUDIO_STREAM"
        assert fmt == "mp3"
        assert immediate_verdict.mode == "async_audit"
        assert corrections == []

        gate.set()
        monitor.wait_pending(timeout=2.0)
        assert len(corrections) == 1
        assert corrections[0].passed is False
        assert corrections[0].failed_tokens == ["AitherOS"]
        assert monitor.last_verdict is not None
        assert monitor.last_verdict.passed is False

    def test_off_mode_skips_verifier(self):
        called = {"verify": 0}

        def verify(audio, expected_text):
            called["verify"] += 1
            return EarVerdict(passed=False, measured=True)

        monitor = SelfMonitor(
            CallableEarVerifier(verify),
            mode="off",
            speaker=CallableSpeaker(lambda t: (b"RAW", "wav")),
        )
        audio, fmt, verdict = monitor.speak_verified("AitherOS")
        assert audio == b"RAW" and fmt == "wav"
        assert verdict.measured is False and verdict.passed is True
        assert called["verify"] == 0


# ---------------------------------------------------------------------------
# VoiceLoop self-correction integration
# ---------------------------------------------------------------------------

class TestVoiceLoopEarMonitor:
    def test_voiceloop_gate_reroll_injects_self_correction_on_uncorrected_fail(self):
        histories_seen = []
        ear_events = []

        def think(text, *, history=()):
            histories_seen.append(list(history))
            if len(histories_seen) == 1:
                return "AitherCert is bound to port 8443."
            return "Correction: Aither Cert is on port eighty four forty three."

        verifier = CallableEarVerifier(
            lambda audio, expected: EarVerdict(
                passed=False,
                measured=True,
                failed_tokens=["AitherCert"],
                digit_mismatches=["8443!=8433"],
                heard_phones="aɪ ð ɚ",
                repair_hint="Pronounce Aither Cert and 8443 clearly",
            )
            if "8443" in expected
            else EarVerdict(passed=True, measured=True)
        )
        monitor = SelfMonitor(verifier, mode="gate_reroll", max_rerolls=1)
        loop = VoiceLoop(
            CallableTranscriber(lambda pcm: "check port"),
            CallableThinker(think),
            CallableSpeaker(lambda t: (b"WAV", "wav")),
            self_monitor=monitor,
            on_ear_correction=ear_events.append,
        )

        turn1 = loop.answer("what port is AitherCert on?")
        assert turn1.ear_verdict is not None
        assert turn1.ear_verdict["passed"] is False
        assert turn1.ear_verdict["attempts"] == 2
        assert len(ear_events) == 1
        assert ear_events[0]["event"] == "EAR_QA_SELF_CORRECTION"
        assert "[EAR_QA_SELF_CORRECTION]" in ear_events[0]["message"]
        # Correction entry is appended AFTER assistant reply in loop.history
        assert loop.history[-1]["role"] == "system"
        assert "[EAR_QA_SELF_CORRECTION]" in loop.history[-1]["content"]
        assert "AitherCert" in loop.history[-1]["content"]

        # Next turn's thinker sees the [EAR_QA_SELF_CORRECTION] event in history!
        turn2 = loop.answer("say that again")
        assert any(
            h["role"] == "system" and "[EAR_QA_SELF_CORRECTION]" in h["content"]
            for h in histories_seen[1]
        )
        assert turn2.ear_verdict is not None
        assert turn2.ear_verdict["passed"] is True

    def test_voiceloop_async_audit_injects_self_correction_for_next_turn(self):
        histories_seen = []
        events = []

        def think(text, *, history=()):
            histories_seen.append(list(history))
            return "AitherOS node online."

        verifier = CallableEarVerifier(
            lambda audio, expected: EarVerdict(
                passed=False,
                measured=True,
                failed_tokens=["AitherOS"],
                heard_phones="iː ð ɚ",
            )
        )
        monitor = SelfMonitor(verifier, mode="async_audit")
        loop = VoiceLoop(
            CallableTranscriber(lambda pcm: "status"),
            CallableThinker(think),
            CallableSpeaker(lambda t: (b"STREAM", "mp3")),
            self_monitor=monitor,
            on_ear_correction=events.append,
        )

        loop.answer("status?")
        monitor.wait_pending(timeout=2.0)

        assert len(events) == 1
        assert events[0]["event"] == "EAR_QA_SELF_CORRECTION"
        assert any(
            h["role"] == "system" and "[EAR_QA_SELF_CORRECTION]" in h["content"]
            for h in loop.history
        )

        loop.answer("next?")
        assert any(
            h["role"] == "system" and "[EAR_QA_SELF_CORRECTION]" in h["content"]
            for h in histories_seen[1]
        )

    def test_voiceloop_answer_stream_monitors_each_sentence(self):
        verified_texts = []

        def verify(audio, expected):
            verified_texts.append(expected)
            return EarVerdict(passed=True, measured=True, heard_text=expected)

        monitor = SelfMonitor(CallableEarVerifier(verify), mode="gate_reroll", max_rerolls=1)
        loop = VoiceLoop(
            CallableTranscriber(lambda pcm: "q"),
            CallableThinker(lambda t: "AitherOS is up. Port 8443 is open."),
            CallableSpeaker(lambda t: (b"AUDIO", "wav")),
            self_monitor=monitor,
        )
        emitted = []
        turn = loop.answer_stream("q", emit=lambda s, a, f: emitted.append(s))
        assert verified_texts == ["AitherOS is up.", "Port 8443 is open."]
        assert emitted == ["AitherOS is up.", "Port 8443 is open."]
        assert turn.ear_verdict is not None and turn.ear_verdict["passed"] is True

    def test_openai_compat_thinker_forwards_system_self_correction_history(self):
        captured = {}

        class _ChatHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):  # noqa: N802
                n = int(self.headers.get("Content-Length") or 0)
                captured["body"] = json.loads(self.rfile.read(n).decode("utf-8"))
                resp = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _ChatHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            thinker = OpenAICompatThinker(base, "test-model", system="You are Aither.")
            reply = thinker.think(
                "repeat please",
                history=[
                    {"role": "user", "content": "status"},
                    {"role": "assistant", "content": "AitherOS ready"},
                    {"role": "system", "content": "[EAR_QA_SELF_CORRECTION] failed_tokens=AitherOS"},
                ],
            )
            assert reply == "ok"
            roles = [m["role"] for m in captured["body"]["messages"]]
            assert roles == ["system", "user", "assistant", "system", "user"]
            assert "[EAR_QA_SELF_CORRECTION]" in captured["body"]["messages"][3]["content"]
        finally:
            server.shutdown()


# ---------------------------------------------------------------------------
# HttpEarVerifier + CLI tests against local loopback HTTP server
# ---------------------------------------------------------------------------

class _EarRecorder:
    def __init__(self) -> None:
        self.requests = []
        self.verify_status = 200
        self.verify_responses = []
        self.tts_responses = [b"WAV_1", b"WAV_2"]
        self.tts_calls = 0


class _EarHandler(BaseHTTPRequestHandler):
    rec: _EarRecorder

    def log_message(self, *args):
        pass

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n)
        self.rec.requests.append((self.path, raw))

        if self.path == "/phonemes/verify":
            if self.rec.verify_status != 200:
                msg = b'{"detail":"unavailable"}'
                self.send_response(self.rec.verify_status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                return
            if self.rec.verify_responses:
                body_obj = self.rec.verify_responses.pop(0)
            else:
                body_obj = {"passed": True, "measured": True, "heard_phones": "eɪ θ ɚ"}
            payload = json.dumps(body_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path == "/synthesize":
            idx = min(self.rec.tts_calls, len(self.rec.tts_responses) - 1)
            self.rec.tts_calls += 1
            audio = self.rec.tts_responses[idx]
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(audio)))
            self.end_headers()
            self.wfile.write(audio)
            return

        if self.path == "/speak":
            body = json.loads(raw.decode("utf-8") or "{}")
            payload = json.dumps({"ok": True, "chars": len(body.get("text", ""))}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        self.send_response(404)
        self.end_headers()


@pytest.fixture()
def ear_server():
    rec = _EarRecorder()

    class Handler(_EarHandler):
        pass

    Handler.rec = rec
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield rec, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()


class TestHttpEarVerifier:
    def test_posts_expected_json_payload_and_parses_verdict(self, ear_server):
        rec, base = ear_server
        rec.verify_responses.append({
            "passed": False,
            "measured": True,
            "failed_tokens": ["AitherOS"],
            "heard_phones": "aɪ ð ɚ",
            "heard_text": "either OS",
            "digit_mismatches": [],
            "latency_ms": 18.4,
            "repair_hint": "Use Aither O S",
            "attempts": 1,
        })
        verifier = HttpEarVerifier(base)
        verdict = verifier.verify(
            b"RIFF_FAKE_WAV",
            "AitherOS ready",
            engine="chatterbox",
            filename="clip.wav",
        )
        assert verdict.passed is False
        assert verdict.measured is True
        assert verdict.failed_tokens == ["AitherOS"]
        assert verdict.heard_phones == "aɪ ð ɚ"
        assert verdict.repair_hint == "Use Aither O S"

        path, raw = rec.requests[-1]
        assert path == "/phonemes/verify"
        sent = json.loads(raw.decode("utf-8"))
        assert sent["expected_text"] == "AitherOS ready"
        assert sent["engine"] == "chatterbox"
        assert sent["filename"] == "clip.wav"
        assert base64.b64decode(sent["audio_base64"]) == b"RIFF_FAKE_WAV"

    @pytest.mark.parametrize("status_code", [404, 503])
    def test_graceful_degradation_on_404_and_503(self, ear_server, status_code):
        rec, base = ear_server
        rec.verify_status = status_code
        verifier = HttpEarVerifier(base)
        verdict = verifier.verify(b"AUDIO", "AitherOS")
        assert verdict.passed is True
        assert verdict.measured is False
        assert any(f"ear_qa_http_{status_code}" in w for w in verdict.warnings)

    def test_graceful_degradation_when_unreachable(self):
        verifier = HttpEarVerifier("http://127.0.0.1:1", timeout=1.0)
        verdict = verifier.verify(b"AUDIO", "AitherOS")
        assert verdict.passed is True
        assert verdict.measured is False
        assert any("ear_qa_unreachable" in w for w in verdict.warnings)

    def test_ear_verify_helper_reads_file(self, ear_server, tmp_path: Path):
        rec, base = ear_server
        wav = tmp_path / "hello.wav"
        wav.write_bytes(b"RIFF_TEST")
        verdict = ear_verify(wav, "AitherOS", base_url=base, engine="piper")
        assert verdict.passed is True
        assert verdict.measured is True
        _, raw = rec.requests[-1]
        sent = json.loads(raw.decode("utf-8"))
        assert sent["filename"] == "hello.wav"
        assert sent["engine"] == "piper"


class TestEarCli:
    def test_cli_verify_pass_and_json(self, ear_server, tmp_path: Path, capsys):
        rec, base = ear_server
        wav = tmp_path / "sample.wav"
        wav.write_bytes(b"RIFF_OK")
        rec.verify_responses.append({
            "passed": True,
            "measured": True,
            "heard_phones": "eɪ θ ɚ",
            "heard_text": "AitherOS",
        })
        code = cli_main([
            "verify", str(wav), "--text", "AitherOS", "--tts-url", base, "--json"
        ])
        assert code == 0
        out = json.loads(capsys.readouterr().out)
        assert out["passed"] is True
        assert out["measured"] is True
        assert out["heard_phones"] == "eɪ θ ɚ"

    def test_cli_verify_fail_returns_exit_1(self, ear_server, tmp_path: Path, capsys):
        rec, base = ear_server
        wav = tmp_path / "bad.wav"
        wav.write_bytes(b"RIFF_BAD")
        rec.verify_responses.append({
            "passed": False,
            "measured": True,
            "failed_tokens": ["AitherOS"],
            "heard_phones": "aɪ ð ɚ",
        })
        code = cli_main([
            "verify", str(wav), "--text", "AitherOS", "--tts-url", base
        ])
        assert code == 1
        out = capsys.readouterr().out
        assert "FAIL" in out
        assert "AitherOS" in out

    def test_cli_verify_missing_file_returns_exit_2(self, capsys):
        code = cli_main(["verify", "/nonexistent/clip.wav", "--text", "AitherOS"])
        assert code == 2
        assert "File error" in capsys.readouterr().err

    def test_cli_synthesize_with_ear_qa_gate_reroll(self, ear_server, tmp_path: Path):
        rec, base = ear_server
        rec.tts_responses = [b"BAD_WAV_1", b"GOOD_WAV_2"]
        rec.verify_responses = [
            {"passed": False, "measured": True, "failed_tokens": ["AitherOS"]},
            {"passed": True, "measured": True, "heard_phones": "eɪ θ ɚ"},
        ]
        out_wav = tmp_path / "out.wav"
        code = cli_main([
            "--tts-url", base + "/synthesize",
            "synthesize", "AitherOS", "-o", str(out_wav),
            "--ear-qa", "gate_reroll",
        ])
        assert code == 0
        assert out_wav.read_bytes() == b"GOOD_WAV_2"
        assert rec.tts_calls == 2

    def test_cli_say_forwards_ear_qa_to_desk(self, ear_server):
        rec, base = ear_server
        code = cli_main([
            "say", "AitherOS ready", "--desk-url", base, "--ear-qa", "async_audit"
        ])
        assert code == 0
        path, raw = rec.requests[-1]
        assert path == "/speak"
        sent = json.loads(raw.decode("utf-8"))
        assert sent["text"] == "AitherOS ready"
        assert sent["ear_qa"] == "async_audit"
