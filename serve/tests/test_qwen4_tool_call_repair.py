"""Standalone unit tests for Qwen4 malformed `tool_call(calls=...)` repair (serve/tool_calls.py, serve/output_parser.py).

Covers the exact failing payloads observed in Hermes default state.db (#13427, #14142) and
profiles/mail/state.db (#2416, #2343), plus valid calls, multi-item batches, streaming mode,
and non-interference with unrelated tools.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.frontend import OutputParser, parse_tool_call  # noqa: E402


TOOL_CALL_SCHEMA = {
    "name": "tool_call",
    "description": "Invoke deferred tools.",
    "parameters": {
        "type": "object",
        "properties": {
            "calls": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "arguments": {"type": "object"},
                    },
                    "required": ["name", "arguments"],
                },
            }
        },
        "required": ["calls"],
    },
}


def run_parser(xml_text: str, *, stream_tools: bool, chunk_size: int = 7):
    parser = OutputParser(thinking=False, tools=[TOOL_CALL_SCHEMA], stream_tools=stream_tools)
    events = []
    for i in range(0, len(xml_text), chunk_size):
        events.extend(parser.feed(xml_text[i:i + chunk_size]))
    events.extend(parser.finish())
    return events


class TestQwen4ToolCallRepair(unittest.TestCase):
    def _assert_parses_all_modes(self, body: str, expected_calls: list[dict]):
        # 1. Direct parse_tool_call (with schema and without schema)
        for schema in (TOOL_CALL_SCHEMA, None):
            call = parse_tool_call(body, schema)
            self.assertEqual(call.name, "tool_call")
            self.assertEqual(call.arguments, {"calls": expected_calls})

        # 2. OutputParser non-streaming and streaming (small chunk size to test tag/boundary splitting)
        full_xml = f"<tool_call>\n{body}\n</tool_call>"
        for stream_tools in (False, True):
            events = run_parser(full_xml, stream_tools=stream_tools, chunk_size=5)
            # In streaming mode, tool_call must NOT emit premature tool_start/tool_args before repair
            self.assertEqual([e for e in events if e.kind in ("tool_start", "tool_args")], [])
            tc_events = [e for e in events if e.kind == "tool_call"]
            self.assertEqual(len(tc_events), 1)
            self.assertEqual(tc_events[0].call.name, "tool_call")
            self.assertEqual(tc_events[0].call.arguments, {"calls": expected_calls})
            # Ensure serialized OpenAI arguments round-trip cleanly as JSON
            wire = json.loads(json.dumps(tc_events[0].call.arguments, ensure_ascii=False))
            self.assertEqual(wire, {"calls": expected_calls})

    def test_default_13427_extra_brace_before_name(self):
        """Exact payload from state.db #13427 / #13429."""
        body = (
            "<function=tool_call>\n"
            "<parameter=calls>\n"
            '[{"arguments": {"action": "poll", "session_id": "proc_a55de3e763a3"}}, "name": "process_manage"}]\n'
            "</parameter>\n"
            "</function>"
        )
        self._assert_parses_all_modes(
            body,
            [{"name": "process_manage", "arguments": {"action": "poll", "session_id": "proc_a55de3e763a3"}}],
        )

    def test_default_14142_extra_brace_before_name(self):
        """Exact payload from state.db #14142."""
        body = (
            "<function=tool_call>\n"
            "<parameter=calls>\n"
            '[{"arguments": {"action": "list"}}, "name": "browser_vault"}]\n'
            "</parameter>\n"
            "</function>"
        )
        self._assert_parses_all_modes(
            body,
            [{"name": "browser_vault", "arguments": {"action": "list"}}],
        )

    def test_mail_2416_early_close_and_sibling_name(self):
        """Exact payload from profiles/mail/state.db #2416."""
        expected_args = {
            "due": "2027-04-01",
            "item_id": "info-appstore-ios265-sdk-2027-04",
            "section": "info",
            "source_msgid": "1884249709291097935",
            "text": (
                "App Store Connect: repeated SDK-version warnings on every Second Roll: Film Studio upload "
                "(Dec 4-10: builds 4-12, latest v0.4.0 build 12, all iOS 26.5 SDK). Apple requires iOS 27 SDK "
                "(Xcode 27+) from April 2027 - rebuild with new SDK before submitting versions after that date. "
                "No immediate action."
            ),
        }
        body = (
            "<function=tool_call>\n"
            "<parameter=calls>\n"
            '[{"arguments": ' + json.dumps(expected_args, ensure_ascii=False) + "}\n"
            "</parameter>\n"
            "<parameter=name>\n"
            "mcp__gmail__ledger_update\n"
            "</parameter>\n"
            "</function>"
        )
        self._assert_parses_all_modes(
            body,
            [{"name": "mcp__gmail__ledger_update", "arguments": expected_args}],
        )

    def test_mail_2343_unicode_sibling_name(self):
        """Exact payload from profiles/mail/state.db #2343 (includes em-dash unicode)."""
        expected_args = {
            "item_id": "info-appstore-ios265-sdk-2027-04",
            "section": "info",
            "source_msgid": "1884186853112078091",
            "text": (
                "App Store Connect: repeated SDK-version warnings on every Second Roll: Film Studio upload "
                "(Dec 4 builds 4-5; Dec 5 build 6; Dec 6 builds 7-8; Dec 10 build 9 v0.3.0 \u2014 all iOS 26.5 SDK). "
                "Apple requires iOS 27 SDK (Xcode 27+) from April 2027 \u2014 rebuild with new SDK before submitting "
                "versions after that date. Warnings repeat per upload; no immediate action."
            ),
        }
        body = (
            "<function=tool_call>\n"
            "<parameter=calls>\n"
            '[{"arguments": ' + json.dumps(expected_args, ensure_ascii=False) + "}\n"
            "</parameter>\n"
            "<parameter=name>\n"
            "mcp__gmail__ledger_update\n"
            "</parameter>\n"
            "</function>"
        )
        self._assert_parses_all_modes(
            body,
            [{"name": "mcp__gmail__ledger_update", "arguments": expected_args}],
        )

    def test_valid_calls_untouched(self):
        """Valid calls including embedded brace/name strings parse identically."""
        expected_calls = [
            {
                "name": "mcp__gmail__ledger_update",
                "arguments": {"text": 'literal }}, "name": "not_a_key"}] inside string'},
            }
        ]
        body = (
            "<function=tool_call>\n"
            "<parameter=calls>\n"
            + json.dumps(expected_calls, ensure_ascii=False)
            + "\n</parameter>\n"
            "</function>"
        )
        self._assert_parses_all_modes(body, expected_calls)

    def test_multi_item_batch_with_nested_args(self):
        """Multiple items with nested objects and extra braces all repair cleanly."""
        body = (
            "<function=tool_call>\n"
            "<parameter=calls>\n"
            '[{"arguments": {"a": {"nested": 1}}}, "name": "tool_one"}, '
            '{"arguments": {"b": [1, 2]}}, "name": "tool_two"}]\n'
            "</parameter>\n"
            "</function>"
        )
        self._assert_parses_all_modes(
            body,
            [
                {"name": "tool_one", "arguments": {"a": {"nested": 1}}},
                {"name": "tool_two", "arguments": {"b": [1, 2]}},
            ],
        )

    def test_unrelated_tool_with_calls_and_name_untouched(self):
        """A tool whose schema explicitly declares both `calls` and `name` is never rewritten."""
        schema = {
            "name": "custom_logger",
            "parameters": {
                "type": "object",
                "properties": {
                    "calls": {"type": "array"},
                    "name": {"type": "string"},
                },
            },
        }
        body = (
            "<function=custom_logger>\n"
            "<parameter=calls>\n"
            '[{"x": 1}]\n'
            "</parameter>\n"
            "<parameter=name>\n"
            "batch_a\n"
            "</parameter>\n"
            "</function>"
        )
        call = parse_tool_call(body, schema)
        self.assertEqual(call.arguments, {"calls": [{"x": 1}], "name": "batch_a"})

    def test_normal_tool_still_streams_incrementally(self):
        """Non-`tool_call` tools keep normal incremental tool_start + tool_args streaming."""
        schema = {
            "name": "read_file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        }
        xml = "<tool_call>\n<function=read_file>\n<parameter=path>\n/tmp/a.txt\n</parameter>\n</function>\n</tool_call>"
        parser = OutputParser(thinking=False, tools=[schema], stream_tools=True)
        events = []
        for i in range(0, len(xml), 6):
            events.extend(parser.feed(xml[i:i + 6]))
        events.extend(parser.finish())
        self.assertTrue(any(e.kind == "tool_start" for e in events))
        self.assertTrue(any(e.kind == "tool_args" for e in events))
        tc = [e for e in events if e.kind == "tool_call"]
        self.assertEqual(len(tc), 1)
        self.assertEqual(tc[0].call.arguments, {"path": "/tmp/a.txt"})

    def test_unparseable_garbage_falls_back_to_string(self):
        """Genuinely broken non-JSON values safely remain raw strings without raising."""
        body = (
            "<function=tool_call>\n"
            "<parameter=calls>\n"
            "not json at all : nope\n"
            "</parameter>\n"
            "</function>"
        )
        call = parse_tool_call(body, TOOL_CALL_SCHEMA)
        self.assertEqual(call.arguments, {"calls": "not json at all : nope"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
