"""The parser's `salvage` (#4622's "call" mode): a call the end of the output cut before it was announced becomes a call of
the parameters that closed whole, never the raw format as text.

Seen in a live incident: max tokens cut a call, its text went out as the answer, and the agent took it for one.  With
salvage the client gets a call (it answers a schema error or a missing tool and the model goes on); a natural stop that
quotes the format, a call cut inside the reasoning and one already streamed are as before, and so is the default.

    python -m pytest serve/test_tool_call_salvage.py -q
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.frontend import OutputParser  # noqa: E402
from serve.hytk import HyOutputParser  # noqa: E402

TOOLS = [{"name": "write", "parameters": {"properties": {"path": {"type": "string"},
                                                         "content": {"type": "string"},
                                                         "count": {"type": "integer"}}}}]
CUT = ('<tool_call>\n<function=write>\n<parameter=path>\nb.py\n</parameter>\n<parameter=count>\n3\n</parameter>\n'
       '<parameter=content>\nhalf a file')
INVOKE_CUT = ('<function_calls><invoke name="search"><parameter name="query">\nsolar flux</parameter>'
              '<parameter name="deep">\ntr')


def run(text, reason, step, tools=TOOLS, salvage=True, stream_tools=False, recover=True, thinking=False):
    p = OutputParser(thinking=thinking, tools=tools, stream_tools=stream_tools, recover=recover, declared_only=True,
                     deferred=salvage, salvage=salvage)
    evs = []
    for i in range(0, len(text), step):
        evs += p.feed(text[i:i + step])
    evs += p.finish(reason)
    return ([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
            "".join(e.text for e in evs if e.kind == "content"),
            [e for e in evs if e.kind == "tool_start"])


class CutCalls(unittest.TestCase):
    def test_cut_call_becomes_a_call_with_the_closed_parameters_only(self):
        for recover in (False, True):
            for step in (1, 7, 4096):
                for reason in ("length", "cancel", "disconnect"):
                    with self.subTest(recover=recover, step=step, reason=reason):
                        self.assertEqual(run(CUT, reason, step, recover=recover)[:2],
                                         ([("write", {"path": "b.py", "count": 3})], ""))

    def test_every_parser_takes_salvage(self):
        # the server passes it to whichever parser the model's template picks: one that does not take it fails every request
        parsers, todo = [], [OutputParser]
        while todo:
            parsers.append(todo.pop())
            todo += parsers[-1].__subclasses__()
        self.assertIn(HyOutputParser, parsers)
        for cls in parsers:
            with self.subTest(parser=cls.__name__):
                self.assertTrue(cls(thinking=False, tools=TOOLS, salvage=True).salvage)

    def test_cut_right_after_a_closer(self):
        text = CUT[:CUT.index("<parameter=content>")]
        for cut in (text, text.rstrip("\n")):
            with self.subTest(cut=cut[-14:]):
                self.assertEqual(run(cut, "length", 3)[:2], ([("write", {"path": "b.py", "count": 3})], ""))

    def test_cut_undeclared_name_and_no_tools(self):
        text = '<tool_call>\n<function=lookup>\n<parameter=q>\n2+2\n</parameter>\n<parameter=r>\nx'
        for tools in (TOOLS, None):
            with self.subTest(tools=bool(tools)):
                self.assertEqual(run(text, "length", 5, tools=tools)[:2], ([("lookup", {"q": "2+2"})], ""))

    def test_cut_json_form(self):
        text = '<tool_call>\n{"name": "lookup", "arguments": {"q": "2+'
        self.assertEqual(run(text, "length", 4)[:2], ([("lookup", {})], ""))

    def test_cut_invoke_block_becomes_a_call(self):
        for tools in (None, [{"name": "search"}]):
            for step in (1, 5, 4096):
                with self.subTest(tools=bool(tools), step=step):
                    self.assertEqual(run(INVOKE_CUT, "length", step, tools=tools)[:2],
                                     ([("search", {"query": "solar flux"})], ""))

    def test_cut_before_the_name_arrives_stays_text(self):
        for text in ('<function_calls><invoke name="sea', "<tool_call>\n<function=wri", '<tool_call>\n{"na'):
            with self.subTest(text=text):
                self.assertEqual(run(text, "length", 3)[:2], ([], text))

    def test_natural_stop_quoting_the_format_stays_text(self):
        text = "Format: <tool_call>\n<function=write>\n<parameter=path>\na.py\n</parameter>\n</function>\nexplained."
        self.assertEqual(run(text, "stop", 7)[:2], ([], text))
        self.assertEqual(run(CUT, "stop", 7)[:2], ([], CUT))

    def test_default_keeps_the_text(self):
        for text in (CUT, INVOKE_CUT):
            with self.subTest(text=text[:20]):
                calls, content, _ = run(text, "length", 7, salvage=False)
                self.assertEqual(calls, [])
                self.assertIn(text[len("<tool_call>"):] if text.startswith("<tool_call>") else "solar flux", content)

    def test_a_call_cut_in_the_reasoning_stays_reasoning(self):
        self.assertEqual(run("thinking\n" + CUT, "length", 7, thinking=True)[:2], ([], ""))

    def test_an_announced_call_stays_unfinished(self):
        calls, content, starts = run(CUT, "length", 7, stream_tools=True)
        self.assertEqual((calls, content, len(starts)), ([], "", 1))       # #211: streamed, no final tool_call


if __name__ == "__main__":
    unittest.main()
