"""#4622's "call" mode (the parser's `deferred`): a well-formed call naming a tool the request did not declare is a call,
never printed text - in the answer, in a request that declared no tools at all, inside the thinking, and in the JSON form.

Seen in a live incident: a model wrote `<tool_call><function=NAME>...` for a tool the harness has but this turn did not
advertise; the call came back as content, and the agent saw its own call as prose.  With "undeclared_tool_calls": "call"
it becomes a real tool_call with no schema, so the harness answers tool-not-found and the agent recovers.  The default
("text") is unchanged: the call is the text the model wrote, counted for the server's log.

    python -m pytest serve/test_tool_call_undeclared.py -q
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.frontend import OutputParser, json_tool_call  # noqa: E402

TOOLS = [{"name": "read", "parameters": {"properties": {"path": {"type": "string"}}}}]
CALL = ('<tool_call>\n<function=stage_settings>\n<parameter=changes>\n{"a": 1}\n</parameter>\n</function>\n'
        '</tool_call>')
WANT = ("stage_settings", {"changes": {"a": 1}})


def run(text, thinking, tools, stream_tools, recover, declared_only, step, deferred=True):
    p = OutputParser(thinking=thinking, tools=tools, stream_tools=stream_tools, recover=recover,
                     declared_only=declared_only, deferred=deferred)
    evs = []
    for i in range(0, len(text), step):                # fed in small pieces, as a stream arrives
        evs += p.feed(text[i:i + step])
    evs += p.finish("stop")
    calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
    return calls, "".join(e.text for e in evs if e.kind == "content"), p


class UndeclaredName(unittest.TestCase):
    def check_call(self, text, want, thinking=False, tools=TOOLS, declared_only=False):
        for stream_tools in (False, True):
            for recover in (False, True):
                for step in (1, 3, 7, 4096):
                    with self.subTest(stream_tools=stream_tools, recover=recover, step=step):
                        calls, content, _ = run(text, thinking, tools, stream_tools, recover, declared_only, step)
                        self.assertEqual(calls, [want])
                        self.assertEqual(content.strip(), "")

    def test_unknown_name_in_answer_becomes_a_real_call(self):
        self.check_call(CALL, WANT)

    def test_no_tools_declared_at_all_declared_only(self):
        # Anthropic with no tools this turn: the model writing its trained format still gets a call, not prose
        self.check_call(CALL, WANT, tools=None, declared_only=True)

    def test_text_mode_keeps_the_text_and_counts_the_name(self):
        # the default ("undeclared_tool_calls": "text") is as before: the text the model wrote, its name logged
        for step in (1, 7, 4096):
            with self.subTest(step=step):
                calls, content, p = run(CALL, False, TOOLS, True, True, True, step, deferred=False)
                self.assertEqual(calls, [])
                self.assertEqual(content, CALL)
                self.assertEqual(p.unread, 1)
                self.assertEqual(p.unread_names, ["stage_settings"])

    def test_call_inside_the_thinking_recovers(self):
        for tools in (TOOLS, None):
            for stream_tools in (False, True):
                for step in (1, 7, 4096):
                    with self.subTest(tools=bool(tools), stream_tools=stream_tools, step=step):
                        p = OutputParser(thinking=True, tools=tools, stream_tools=stream_tools, declared_only=True,
                                         deferred=True)
                        evs = []
                        text = "I'll try that tool.\n" + CALL + "\n"
                        for i in range(0, len(text), step):
                            evs += p.feed(text[i:i + step])
                        evs += p.finish("stop")
                        calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
                        self.assertEqual(calls, [WANT])

    def test_json_form_of_an_unknown_name_is_a_call(self):
        # the JSON spelling is read as a call with tool_call_recovery on (unchanged); "call" mode lifts its name gate
        text = '<tool_call>\n{"name": "not_declared", "arguments": {"a": 1}}\n</tool_call>'
        for tools in (TOOLS, None):
            for step in (1, 3, 7, 4096):
                with self.subTest(tools=bool(tools), step=step):
                    calls, content, _ = run(text, False, tools, False, True, True, step)
                    self.assertEqual(calls, [("not_declared", {"a": 1})])
                    self.assertEqual(content.strip(), "")

    def test_json_form_text_mode_unchanged(self):
        text = '<tool_call>\n{"name": "not_declared", "arguments": {"a": 1}}\n</tool_call>'
        calls, content, _ = run(text, False, TOOLS, False, True, True, 4096, deferred=False)
        self.assertEqual((calls, content), ([], text))

    def test_declared_names_are_unchanged(self):
        text = '<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>'
        self.check_call(text, ("read", {"path": "a.py"}))


class JsonToolCallGate(unittest.TestCase):
    def test_unknown_names_pass_the_gate_in_call_mode(self):
        self.assertEqual(json_tool_call('{"name": "x", "arguments": {"a": 1}}', {}, any_name=True).arguments, {"a": 1})
        self.assertIsNone(json_tool_call('{"name": "x", "arguments": {"a": 1}}', {}))

    def test_prose_still_returns_none(self):
        self.assertIsNone(json_tool_call("not json at all", {}, any_name=True))
        self.assertIsNone(json_tool_call('{"arguments": {"a": 1}}', {}, any_name=True))
        self.assertIsNone(json_tool_call('{"name": "  ", "arguments": {}}', {}, any_name=True))


if __name__ == "__main__":
    unittest.main()
