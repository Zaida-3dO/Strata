"""A parameter value may quote the call format itself, the call's own parameter names included.

Seen in a live incident: a Write whose content documents the call format was cut short - param_end closed the value at
the first literal `</parameter>` followed by `<parameter=path>`, a parameter the call had already written, and the tool
ran with half the file.  A close followed by a parameter this call has already written is part of a string value now
(#4078 did so for the same parameter's name only); the closing sequence is still decided by #4701's rule.

    python -m pytest serve/test_tool_call_value_tags.py -q
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.frontend import OutputParser, param_end  # noqa: E402

TOOLS = [{"name": "write", "parameters": {"properties": {"path": {"type": "string"},
                                                         "content": {"type": "string"}}}}]


def run(text, step, stream_tools=True, recover=False, tools=TOOLS, deferred=False, reason="stop"):
    p = OutputParser(thinking=False, tools=tools, stream_tools=stream_tools, recover=recover, deferred=deferred)
    evs = []
    for i in range(0, len(text), step):               # fed in small pieces, as a stream arrives
        evs += p.feed(text[i:i + step])
    evs += p.finish(reason)
    return ([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
            "".join(e.text for e in evs if e.kind == "content"))


def each_way(test, text, want):
    for stream_tools in (False, True):
        for recover in (False, True):
            for step in (1, 3, 7, 4096):
                with test.subTest(stream_tools=stream_tools, recover=recover, step=step):
                    test.assertEqual(run(text, step, stream_tools, recover), ([("write", want)], ""))


class ValueTags(unittest.TestCase):
    def test_example_reusing_a_used_parameter_name_does_not_close_the_value(self):
        text = ('<tool_call>\n<function=write>\n<parameter=path>\nb.py\n</parameter>\n<parameter=content>\n'
                'sample:\n</parameter>\n<parameter=path>\nx\n</parameter>\nend\n</parameter>\n</function>\n</tool_call>')
        each_way(self, text, {"path": "b.py", "content": "sample:\n</parameter>\n<parameter=path>\nx\n</parameter>\nend"})

    def test_literal_function_closer_inside_the_value_with_more_text_does_not_end_the_call(self):
        text = ('<tool_call>\n<function=write>\n<parameter=path>\nb.py\n</parameter>\n<parameter=content>\n'
                'line1\n</parameter>\n</function>\nline2\n</parameter>\n</function>\n</tool_call>')
        each_way(self, text, {"path": "b.py", "content": "line1\n</parameter>\n</function>\nline2"})

    def test_a_fresh_parameter_still_ends_the_value(self):
        text = ('<tool_call>\n<function=write>\n<parameter=content>\nabc\n</parameter>\n<parameter=path>\nb.py\n'
                '</parameter>\n</function>\n</tool_call>')
        each_way(self, text, {"content": "abc", "path": "b.py"})

    def test_a_declared_non_string_parameter_may_still_be_written_again(self):
        # #5493: the model rewrites an array parameter after another one; the later write counts, the string ends
        tools = [{"name": "fit", "parameters": {"properties": {"path": {"type": "string"},
                                                               "bounds": {"type": "array"}}}}]
        text = ('<tool_call>\n<function=fit>\n<parameter=bounds>\n[1, 2]\n</parameter>\n<parameter=path>\ncurve.dat\n'
                '</parameter>\n<parameter=bounds>\n[10, 20]\n</parameter>\n</function>\n</tool_call>')
        for stream_tools in (False, True):
            for step in (1, 7, 4096):
                with self.subTest(stream_tools=stream_tools, step=step):
                    self.assertEqual(run(text, step, stream_tools, tools=tools),
                                     ([("fit", {"path": "curve.dat", "bounds": [10, 20]})], ""))

    def test_undeclared_tool_in_call_mode(self):
        text = '<tool_call>\n<function=mystery>\n<parameter=x>\nplain text\n</parameter>\n</function>\n</tool_call>'
        for step in (1, 7, 4096):
            with self.subTest(step=step):
                self.assertEqual(run(text, step, deferred=True), ([("mystery", {"x": "plain text"})], ""))

    def test_param_end_used_unit(self):
        used = {"path"}
        # the follower names a parameter this call already wrote: part of a string value
        self.assertEqual(-1, param_end("v\n</parameter>\n<parameter=path>\nrest", name="content", allow_reopen=True,
                                       used=used))
        # ... but not of a value that may not reopen (a non-string one), nor without `used` (as before)
        self.assertEqual(2, param_end("v\n</parameter>\n<parameter=path>\nrest", name="count", used=used))
        self.assertEqual(2, param_end("v\n</parameter>\n<parameter=path>\nrest", name="content", allow_reopen=True))
        # a parameter not written yet ends the value
        self.assertEqual(2, param_end("v\n</parameter>\n<parameter=mode>\nnext", name="content", allow_reopen=True,
                                      used=used))
        # #4701: the function's closer with more closers after it is value text (the later closer is the candidate,
        # its follower not here yet); prose alone waits for the end
        self.assertEqual(-2, param_end("v\n</parameter>\n</function>\nmore\n</parameter>", name="content"))
        self.assertEqual(len("v\n</parameter>\n</function>\nmore\n"), param_end("v\n</parameter>\n</function>\nmore\n</parameter>", final=True, name="content"))
        self.assertEqual(-2, param_end("v\n</parameter>\n</function>\nand prose", name="content"))
        self.assertEqual(2, param_end("v\n</parameter>\n</function>\nand prose", final=True, name="content"))


if __name__ == "__main__":
    unittest.main()
