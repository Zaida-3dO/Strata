"""Claude's dialect (`<function_calls>` / `<invoke name=...>` / `<parameter name=...>`) beyond #5969 / #6022's cases:
the one-line block, a value that quotes the dialect, two blocks in one answer, and #4622's "call" mode (an undeclared
name, a request with no tools).

Seen in a live incident: a local model imitating Claude wrote its whole call in Claude's markup and it landed in the
transcript as text.  Like the rest of the dialect this is read with tool_call_recovery on (the server's default); a
quoted example in a code fence stays text.

    python -m pytest serve/test_tool_call_invoke_shape.py -q
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.frontend import OutputParser  # noqa: E402

PLAIN = ('<function_calls><invoke name="search"><parameter name="query">\nsolar flux\n</parameter>'
         '</invoke></function_calls>')
LINES = ('<function_calls>\n<invoke name="get_weather">\n<parameter name="city">\n'
         'Oslo\n</parameter>\n</invoke>\n</function_calls>')
TOOLS = [{"name": "run", "parameters": {"properties": {"count": {"type": "integer"},
                                                       "code": {"type": "string"}}}}]
SEARCH = [{"name": "search", "parameters": {"properties": {"query": {"type": "string"}}}},
          {"name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}}}]


def run(text, tools, step, deferred=True, stream_tools=False, recover=True):
    p = OutputParser(thinking=False, tools=tools, stream_tools=stream_tools, recover=recover, declared_only=True,
                     deferred=deferred)
    evs = []
    for i in range(0, len(text), step):                # fed in small pieces, as a stream arrives
        evs += p.feed(text[i:i + step])
    evs += p.finish("stop")
    return ([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
            "".join(e.text for e in evs if e.kind == "content"))


class InvokeShape(unittest.TestCase):
    def check(self, text, want, tools=None, deferred=True):
        for stream_tools in (False, True):
            for step in (1, 3, 7, 4096):
                with self.subTest(stream_tools=stream_tools, step=step):
                    self.assertEqual(run(text, tools, step, deferred, stream_tools), ([want], ""))

    def test_one_line_block_of_a_declared_tool(self):
        self.check(PLAIN, ("search", {"query": "solar flux"}), tools=SEARCH, deferred=False)

    def test_lines_block_of_a_declared_tool(self):
        self.check(LINES, ("get_weather", {"city": "Oslo"}), tools=SEARCH, deferred=False)

    def test_no_tools_declared_in_call_mode(self):
        self.check(PLAIN, ("search", {"query": "solar flux"}))
        self.check(LINES, ("get_weather", {"city": "Oslo"}))

    def test_unknown_name_in_call_mode(self):
        self.check(PLAIN, ("search", {"query": "solar flux"}), tools=TOOLS)    # not declared: the harness answers

    def test_unknown_name_in_text_mode_stays_text(self):
        self.assertEqual(run(PLAIN, TOOLS, 4096, deferred=False), ([], PLAIN))

    def test_schema_types_the_values(self):
        text = ('<function_calls><invoke name="run"><parameter name="count">\n5\n</parameter>\n'
                '<parameter name="code">\nx = 1\n</parameter></invoke></function_calls>')
        self.check(text, ("run", {"count": 5, "code": "x = 1"}), tools=TOOLS)

    def test_quoted_in_a_code_fence_stays_text(self):
        text = "The format looks like this:\n```\n" + PLAIN + "\n```\nand that runs it."
        for step in (1, 7, 4096):
            with self.subTest(step=step):
                self.assertEqual(run(text, None, step), ([], text))

    def test_prose_around_the_block_stays_text(self):
        text = "Sending it now.\n" + PLAIN + "\nWatch this space."
        for step in (1, 7, 4096):
            with self.subTest(step=step):
                calls, content = run(text, None, step)
                self.assertEqual(calls, [("search", {"query": "solar flux"})])
                self.assertEqual(content, "Sending it now.Watch this space.")   # newlines around a call are eaten

    def test_a_value_holding_the_format_still_ends_at_the_real_closer(self):
        text = ('<function_calls><invoke name="run"><parameter name="code">\n'
                'example:\n</parameter>\n</invoke>\nstill the value\n</parameter>'
                '</invoke></function_calls>')
        self.check(text, ("run", {"code": "example:\n</parameter>\n</invoke>\nstill the value"}), tools=TOOLS)

    def test_two_blocks_in_one_answer(self):
        for step in (1, 7, 4096):
            with self.subTest(step=step):
                self.assertEqual(run(PLAIN + "\n" + LINES, None, step),
                                 ([("search", {"query": "solar flux"}), ("get_weather", {"city": "Oslo"})], ""))

    def test_off_without_recovery_as_before(self):
        self.assertEqual(run(PLAIN, SEARCH, 7, recover=False), ([], PLAIN))


if __name__ == "__main__":
    unittest.main()
