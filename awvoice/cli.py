"""awvoice CLI — transcribe audio or synthesize speech.

Exit codes:
  0 — success
  1 — service error (unreachable, bad response, etc.)
  2 — configuration error (service not configured) or bad input
  3 — could not complete operation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .client import ServiceConfigError, ServiceError, VoiceClient


def main(argv: list[str] | None = None) -> int:
    """Main entry point for the CLI."""
    # GENERATED doctor intercept (gen_aw_doctor.py) -- do not edit
    _dv = locals().get("argv")
    if (_dv if _dv is not None else __import__("sys").argv[1:])[:1] == ["doctor"]:
        from ._doctor import report
        return report()
    # GENERATED repo-state intercept (gen_aw_doctor.py) -- do not edit
    try:
        from awgit import state as _aw_state
    except Exception:
        _aw_state = None
    if _aw_state is not None:
        _sv = locals().get("argv")
        if _aw_state.cli_banner(_sv if _sv is not None else __import__("sys").argv[1:]):
            return 0
    ap = argparse.ArgumentParser(
        prog="awvoice",
        description="Transcribe speech or synthesize text with a service you host.",
    )

    # Global options
    ap.add_argument(
        "--stt-url",
        help="STT service endpoint (or set AWVOICE_STT_URL)",
    )
    ap.add_argument(
        "--tts-url",
        help="TTS service endpoint (or set AWVOICE_TTS_URL)",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run self-tests (no external service required)",
    )

    sub = ap.add_subparsers(dest="cmd", required=False)

    # transcribe subcommand
    transcribe_cmd = sub.add_parser("transcribe", help="Convert speech to text")
    transcribe_cmd.add_argument("audio", help="Path to audio file")
    transcribe_cmd.add_argument(
        "-o", "--output", help="Write output to file (default: stdout)"
    )

    # synthesize subcommand
    synthesize_cmd = sub.add_parser("synthesize", help="Convert text to speech")
    synthesize_cmd.add_argument("text", help="Text to synthesize")
    synthesize_cmd.add_argument(
        "-o", "--output", required=True, help="Output audio file path"
    )
    synthesize_cmd.add_argument(
        "--voice",
        help="local:aither speaks on this machine with no service; custom:<name> speaks "
             "in your workspace's custom voice (see `awvoice voices`); omit for the "
             "AWVOICE_TTS_URL service",
    )
    synthesize_cmd.add_argument(
        "--speed", type=float, help="Local and custom voices only: 0.5-2.0 (default 1.0)"
    )
    synthesize_cmd.add_argument(
        "--ear-qa",
        choices=("off", "async_audit", "gate_reroll"),
        default=None,
        help="Real-time Ear QA mode: off, async_audit, or gate_reroll (default: AWVOICE_EAR_QA or off)",
    )
    synthesize_cmd.add_argument(
        "--max-rerolls",
        type=int,
        default=2,
        help="Max Ear QA rerolls in gate_reroll mode (default 2)",
    )

    # voices subcommand: the custom voices your workspace built
    voices_cmd = sub.add_parser(
        "voices", help="List your workspace's custom voices (ids are custom:<name>)"
    )
    voices_cmd.add_argument("--json", action="store_true", dest="as_json",
                            help="Machine-readable list")

    # say subcommand: the desk avatar says it (awdesk owns playback + lip-sync)
    say_cmd = sub.add_parser(
        "say", help="Have the desk avatar say it aloud (via the local awdesk bridge)"
    )
    say_cmd.add_argument("text", help="What to say")
    say_cmd.add_argument(
        "--voice",
        help="local:aither synthesizes on THIS machine and writes a wav (no desk, no "
             "service); any other name is passed to the desk as-is (custom:<name> is "
             "resolved by the desk)",
    )
    say_cmd.add_argument(
        "-o", "--output", default="awvoice-say.wav",
        help="With a local: voice, where the wav is written (default awvoice-say.wav)",
    )
    say_cmd.add_argument("--speed", type=float, help="Playback rate 0.25-4.0 (desk default 1.35)")
    say_cmd.add_argument(
        "--desk-url", help="awdesk bridge (or set AWVOICE_DESK_URL; default 127.0.0.1:47931)"
    )
    say_cmd.add_argument(
        "--ear-qa",
        choices=("off", "async_audit", "gate_reroll"),
        default=None,
        help="Real-time Ear QA mode: off, async_audit, or gate_reroll (default: AWVOICE_EAR_QA or off)",
    )
    say_cmd.add_argument(
        "--max-rerolls",
        type=int,
        default=2,
        help="Max Ear QA rerolls in gate_reroll mode (default 2)",
    )

    # verify subcommand: Ear QA verification of an audio file against expected text
    verify_cmd = sub.add_parser(
        "verify", help="Verify an audio file against expected text via Ear QA (/phonemes/verify)"
    )
    verify_cmd.add_argument("audio", help="Path to audio file to verify")
    verify_cmd.add_argument("--text", required=True, help="Expected spoken text")
    verify_cmd.add_argument(
        "--tts-url",
        dest="verify_tts_url",
        default=None,
        help="AitherVoice base/TTS URL (or set AWVOICE_EAR_URL / AITHER_VOICE_URL / AWVOICE_TTS_URL)",
    )
    verify_cmd.add_argument("--engine", default="", help="Optional TTS engine hint")
    verify_cmd.add_argument("--json", action="store_true", dest="as_json",
                            help="Machine-readable JSON verdict")

    # reply subcommand: the Claude Code Stop hook -- speak the agent's final reply on the desk
    sub.add_parser(
        "reply",
        help="Stop-hook entrypoint: read the hook JSON on stdin and speak the reply "
             "(opt-in AITHER_SPEAK_REPLIES=1; always exits 0)",
    )

    # listen subcommand: THIS machine's microphone, not a file somebody already recorded.
    listen_cmd = sub.add_parser(
        "listen", help="Record from the microphone and print what was heard"
    )
    listen_cmd.add_argument("--seconds", type=float, default=6.0,
                            help="How long to record (default 6)")
    listen_cmd.add_argument("--steer", default="",
                            help="Send the transcript to this session as the OWNER speaking "
                                 "(a session id, or a prefix of one)")
    listen_cmd.add_argument("--surface", default="awsh",
                            help="Who is holding the microphone, for the lease (default awsh)")
    listen_cmd.add_argument("--vad", action="store_true",
                            help="Auto-endpoint on natural speech pause using shared awvoice.loop VAD")
    listen_cmd.add_argument("--json", action="store_true", dest="as_json",
                            help="Machine-readable result")

    args = ap.parse_args(argv)

    # Handle self-test
    if args.self_test:
        return _run_self_tests()

    # If no command specified, show help
    if not args.cmd:
        ap.print_help()
        return 0

    if args.cmd == "say":
        from .local import split_local
        if split_local(args.voice):
            return _say_local(
                args.text, args.voice, args.output, args.speed,
                ear_qa=args.ear_qa, max_rerolls=args.max_rerolls, tts_url=args.tts_url,
            )
        return _say(args.text, args.voice, args.desk_url, args.speed, ear_qa=args.ear_qa)

    if args.cmd == "verify":
        return _verify(
            args.audio,
            args.text,
            tts_url=args.verify_tts_url or args.tts_url,
            engine=args.engine,
            as_json=args.as_json,
        )

    if args.cmd == "reply":
        from .reply import main as _reply_main
        return _reply_main()

    if args.cmd == "listen":
        return _listen(args.seconds, args.steer, args.surface, args.as_json, vad=args.vad)

    if args.cmd == "voices":
        return _voices(args.as_json)

    # Create client
    client = VoiceClient(stt_url=args.stt_url, tts_url=args.tts_url)

    # Run the requested command
    try:
        if args.cmd == "transcribe":
            return _transcribe(client, args.audio, args.output)
        elif args.cmd == "synthesize":
            return _synthesize(
                client, args.text, args.output, args.voice, args.speed,
                ear_qa=args.ear_qa, max_rerolls=args.max_rerolls,
            )
    except ServiceConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except ServiceError as exc:
        print(f"Service error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 3


def _listen(seconds: float, steer: str, surface: str, as_json: bool, *, vad: bool = False) -> int:
    """Hold the mic, record, transcribe, optionally steer one session.

    Exit codes follow this CLI's contract: 1 the service refused or was unreachable, 2 there
    is no capture stack or another surface holds the microphone (both are things the CALLER
    must change), 3 anything else. Silence exits 0 with an empty transcript -- "I heard
    nothing" is a true answer, and turning it into an error would make a quiet room a fault.
    """
    from .listen import MicBusyError, listen_once

    try:
        result = listen_once(seconds, surface=surface, steer=steer, vad=vad)
    except MicBusyError as exc:
        print(f"awvoice: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:          # no capture stack -- the message names the fix
        print(f"awvoice: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"awvoice: could not listen: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if as_json:
        print(json.dumps(result))
        return 0
    if not result["heard"]:
        print("(heard nothing)")
        return 0
    print(result["heard"])
    if result["steered"]:
        print(f"-- steered to {result['steered']} (seq {result['seq']})", file=sys.stderr)
    return 0


def _transcribe(client: VoiceClient, audio_path: str, output: str | None) -> int:
    """Transcribe an audio file."""
    try:
        text = client.transcribe(audio_path)
        if output:
            Path(output).write_text(text, encoding="utf-8")
            print(f"Transcription written to {output}")
        else:
            print(text)
        return 0
    except FileNotFoundError as exc:
        print(f"File error: {exc}", file=sys.stderr)
        return 2


def _voices(as_json: bool) -> int:
    """List custom voices. An empty list is a normal answer and exits 0."""
    from .genesis import list_custom_voices

    try:
        voices = list_custom_voices()
    except ServiceConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except ServiceError as exc:
        print(f"Service error: {exc}", file=sys.stderr)
        return 1
    if as_json:
        print(json.dumps({"voices": voices}))
        return 0
    if not voices:
        print("(no custom voices yet)")
        return 0
    for v in voices:
        extra = " ".join(str(x) for x in (v.get("reader"), v.get("language")) if x)
        print(f"{v['id']}	{extra}".rstrip())
    return 0


def _resolve_cli_ear_qa(ear_qa: str | None) -> str:
    import os
    from .ear import normalize_ear_qa_mode

    raw = ear_qa if ear_qa is not None else os.environ.get("AWVOICE_EAR_QA")
    return normalize_ear_qa_mode(raw, default="off", strict=True)


def _format_ear_verdict(verdict) -> str:
    if not verdict.measured:
        reason = "; ".join(verdict.warnings) if verdict.warnings else "endpoint unavailable"
        return f"UNMEASURED ({reason})"
    status = "PASS" if verdict.passed else "FAIL"
    details: list[str] = []
    if verdict.failed_tokens:
        details.append("failed_tokens=" + ",".join(verdict.failed_tokens))
    if verdict.digit_mismatches:
        details.append("digit_mismatches=" + ",".join(verdict.digit_mismatches))
    if verdict.heard_phones:
        details.append(f"heard_phones={verdict.heard_phones!r}")
    if verdict.heard_text:
        details.append(f"heard_text={verdict.heard_text!r}")
    if verdict.repair_hint:
        details.append(f"repair_hint={verdict.repair_hint!r}")
    if verdict.attempts > 1:
        details.append(f"attempts={verdict.attempts}")
    suffix = " (" + "; ".join(details) + ")" if details else ""
    return f"{status}{suffix}"


def _verify(audio_path: str, expected_text: str, *, tts_url: str | None = None,
            engine: str = "", as_json: bool = False) -> int:
    """Verify an audio file against expected text via Ear QA."""
    from .ear import default_ear_base_url, ear_verify

    if not (expected_text or "").strip():
        print("Invalid input: --text must not be empty", file=sys.stderr)
        return 2
    try:
        base_url = default_ear_base_url(tts_url)
        verdict = ear_verify(
            audio_path,
            expected_text,
            base_url=base_url,
            engine=engine,
        )
    except FileNotFoundError as exc:
        print(f"File error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 3

    if as_json:
        print(json.dumps(verdict.to_dict()))
    else:
        print(f"Ear QA: {_format_ear_verdict(verdict)}")
    return 0 if verdict.passed else 1


def _synthesize(client: VoiceClient, text: str, output: str,
                voice: str | None = None, speed: float | None = None,
                *, ear_qa: str | None = None, max_rerolls: int = 2) -> int:
    """Synthesize speech from text."""
    from .ear import HttpEarVerifier, SelfMonitor, default_ear_base_url
    from .genesis import split_voice
    from .local import split_local

    # --voice/--speed only reach a local or custom voice; the stock service takes
    # neither, so refuse them rather than silently synthesize in a voice nobody asked for.
    if voice is not None and not (split_voice(voice) or split_local(voice)):
        print(f"Invalid input: --voice takes local:aither or custom:<name> (got {voice!r}); "
              "omit it for the AWVOICE_TTS_URL service's own voice", file=sys.stderr)
        return 2
    if speed is not None and voice is None:
        print("Invalid input: --speed applies to local and custom voices only (add --voice "
              "local:aither or custom:<name>)", file=sys.stderr)
        return 2
    try:
        mode = _resolve_cli_ear_qa(ear_qa)
        if mode != "off":
            ext = Path(output).suffix.lstrip(".") or "wav"
            monitor = SelfMonitor(
                HttpEarVerifier(default_ear_base_url(client.tts_url)),
                mode=mode,
                max_rerolls=max_rerolls,
                engine=voice or "",
            )
            audio, _, verdict = monitor.speak_verified(
                text,
                speaker=lambda t: (client.synthesize(t, voice=voice, speed=speed), ext),
                wait_async=(mode == "async_audit"),
            )
            if verdict.measured and not verdict.passed:
                print(f"[EAR_QA] {_format_ear_verdict(verdict)}", file=sys.stderr)
        else:
            audio = client.synthesize(text, voice=voice, speed=speed)
        Path(output).write_bytes(audio)
        print(f"Audio written to {output}")
        return 0
    except ValueError as exc:
        print(f"Invalid input: {exc}", file=sys.stderr)
        return 2


def _say_local(text: str, voice: str, output: str, speed: float | None = None,
               *, ear_qa: str | None = None, max_rerolls: int = 2,
               tts_url: str | None = None) -> int:
    """Synthesize on this machine into ``output``. 0 written, 1 fetch/speak failed,
    2 bad input or the local runtime is not installed (the message names the fix)."""
    from .ear import HttpEarVerifier, SelfMonitor, default_ear_base_url
    from .local import say_local, split_local

    try:
        mode = _resolve_cli_ear_qa(ear_qa)
        local_name = split_local(voice) or ""
        if mode != "off":
            monitor = SelfMonitor(
                HttpEarVerifier(default_ear_base_url(tts_url)),
                mode=mode,
                max_rerolls=max_rerolls,
                engine=voice,
            )
            audio, _, verdict = monitor.speak_verified(
                text,
                speaker=lambda t: (say_local(local_name, t, speed=speed), "wav"),
                wait_async=(mode == "async_audit"),
            )
            if verdict.measured and not verdict.passed:
                print(f"[EAR_QA] {_format_ear_verdict(verdict)}", file=sys.stderr)
        else:
            audio = say_local(local_name, text, speed=speed)
    except ValueError as exc:
        print(f"Invalid input: {exc}", file=sys.stderr)
        return 2
    except ServiceConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except ServiceError as exc:
        print(f"Voice error: {exc}", file=sys.stderr)
        return 1
    Path(output).write_bytes(audio)
    print(f"Audio written to {output} ({voice}, on this machine)")
    return 0


def _say(text: str, voice: str | None, desk_url: str | None,
         speed: float | None = None, *, ear_qa: str | None = None) -> int:
    """The desk avatar says the line. Exit 0 spoken, 1 desk unavailable, 2 bad input."""
    from .desk import DeskUnavailableError, say

    try:
        mode = _resolve_cli_ear_qa(ear_qa)
        verdict = say(
            text, voice, speed=speed,
            ear_qa=mode if mode != "off" else None,
            base_url=desk_url,
        )
    except ValueError as exc:
        print(f"Invalid input: {exc}", file=sys.stderr)
        return 2
    except DeskUnavailableError as exc:
        print(f"Desk error: {exc}", file=sys.stderr)
        return 1
    print(f"Spoken on the desk ({verdict.get('chars', len(text))} chars).")
    return 0


def _run_self_tests() -> int:
    """Run self-tests that do not require external services.

    Tests that the client structure is sound and error handling works.
    """
    try:
        # Test 1: Client initialization
        client = VoiceClient(stt_url="http://example.com/stt")
        assert client.stt_url == "http://example.com/stt"

        # Test 2: Missing TTS raises clear error
        client_no_tts = VoiceClient(stt_url="http://example.com/stt")
        try:
            client_no_tts.synthesize("test")
            print("FAIL: Should have raised ServiceConfigError for missing TTS")
            return 1
        except ServiceConfigError as exc:
            assert "TTS endpoint not configured" in str(exc)

        # Test 3: Missing STT raises clear error
        client_no_stt = VoiceClient(tts_url="http://example.com/tts")
        try:
            client_no_stt.transcribe("test.wav")
            print("FAIL: Should have raised ServiceConfigError for missing STT")
            return 1
        except ServiceConfigError as exc:
            assert "STT endpoint not configured" in str(exc)

        # Test 4: Empty text is rejected
        client_with_tts = VoiceClient(tts_url="http://example.com/tts")
        try:
            client_with_tts.synthesize("")
            print("FAIL: Should have raised ValueError for empty text")
            return 1
        except ValueError as exc:
            assert "empty" in str(exc).lower()

        # Test 5: Non-existent audio file is rejected
        client_with_stt = VoiceClient(stt_url="http://example.com/stt")
        file_not_found_raised = False
        try:
            client_with_stt.transcribe("/nonexistent/file.wav")
        except FileNotFoundError:
            file_not_found_raised = True

        if not file_not_found_raised:
            print("FAIL: Should have raised FileNotFoundError")
            return 1

        # Test 6: local voice ids are recognised without touching the network
        from .local import split_local
        assert split_local("local:aither") == "aither"
        assert split_local("custom:aither") is None and split_local(None) is None

        print("All self-tests passed")
        return 0

    except Exception as exc:
        print(f"Self-test failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
