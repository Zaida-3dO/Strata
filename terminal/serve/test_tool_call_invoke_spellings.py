"""serve/test_tool_call_invoke_spellings.py - two spellings of Claude's `<function_calls>` / `<invoke>` dialect (#5969 /
#6022, recovery on) that went out as text: the whole block on one line, and the tags with their namespace prefix.  Both
were written by local models imitating Claude.  Quoted ones, and recovery off, stay as written.

    python -m pytest serve/test_tool_call_invoke_spellings.py -q
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import _NS, OutputParser  # noqa: E402

TOOLS = [{"name": "search", "parameters": {"properties": {"query": {"type": "string"}}}}]
ONE_LINE = ('<function_calls><invoke name="search"><parameter name="query">solar flux</parameter>'
            '</invoke></function_calls>')
LINES = ('<function_calls>\n<invoke name="search">\n<parameter name="query">solar flux</parameter>\n</invoke>\n'
         '</function_calls>')
CALL = [("search", {"query": "solar flux"})]


def spaced(text):
    """`text` with the namespace prefix on the dialect's tags."""
    return re.sub(r"<(/?)(function_calls|invoke|parameter)\b", lambda m: "<" + m.group(1) + _NS + m.group(2), text)


def run(text, step, stream_tools, recover=True):
    p = OutputParser(thinking=False, tools=TOOLS, stream_tools=stream_tools, recover=recover)
    evs = []
    for i in range(0, len(text), step):                # fed in small pieces, as a stream arrives
        evs += p.feed(text[i:i + step])
    evs += p.finish("stop")
    return ([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
            "".join(e.text for e in evs if e.kind == "content"))


class Spellings(unittest.TestCase):
    def check(self, text, want, recover=True):
        for stream_tools in (False, True):
            for step in (1, 2, 3, 7, 4096):
                with self.subTest(stream_tools=stream_tools, step=step):
                    self.assertEqual(run(text, step, stream_tools, recover), want)

    def test_one_line_block(self):
        self.check(ONE_LINE, (CALL, ""))

    def test_one_line_block_without_the_wrapper(self):
        self.check('<invoke name="search"><parameter name="query">solar flux</parameter></invoke>', (CALL, ""))

    def test_namespaced_tags(self):
        self.check(spaced(ONE_LINE), (CALL, ""))
        self.check(spaced(LINES), (CALL, ""))

    def test_quoted_in_a_code_fence_stays_text(self):
        for block in (ONE_LINE, spaced(LINES)):
            text = "The format:\n```\n" + block + "\n```\ndone."
            self.check(text, ([], text))

    def test_recovery_off_stays_text(self):
        for block in (ONE_LINE, spaced(LINES)):
            self.check(block, ([], block), recover=False)

    def test_prose_naming_the_tag_stays_text(self):
        text = 'Write <invoke name="search"> and then the parameters.'
        self.check(text, ([], text))

    def test_a_namespaced_word_that_is_no_tag_is_untouched(self):
        for text in ("a <" + _NS + "parameterless> b", "x <" + _NS + "inv", "<a href='x'>link</a>", "ends with <a"):
            with self.subTest(text=text):
                self.check(text, ([], text))


if __name__ == "__main__":
    unittest.main()
