"""parse_only_tool_names: tools the harness has that this turn did not show the model are known to the parser only.

A harness knows its whole tool surface and may send it with the request; the model's prompt still lists only the
request's own tools, while a call of one of the others is read as a call of a declared tool (in the default
"undeclared_tool_calls": "text" mode too).  The field is additive: absent or malformed, nothing changes.  The two
server routes are covered in test_server.py (ForcedToolChoice.test_parse_only_tool_names_on_both_routes).

    python -m pytest serve/test_parse_only_tool_names.py -q
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.frontend import OutputParser, parse_only_tools, with_parse_only  # noqa: E402


class RequestField(unittest.TestCase):
    def test_names_and_entries_are_parsed(self):
        got = parse_only_tools({"parse_only_tool_names": [
            "help",
            {"name": "stage_settings", "input_schema": {"properties": {"x": {"type": "string"}}}},
            {"name": "  "},
            7,
            "",
        ]})
        self.assertEqual(got, [{"name": "help"},
                               {"name": "stage_settings",
                                "parameters": {"properties": {"x": {"type": "string"}}}}])

    def test_absent_or_malformed_field_adds_nothing(self):
        self.assertEqual(parse_only_tools({}), [])
        self.assertEqual(parse_only_tools({"parse_only_tool_names": "help"}), [])
        self.assertEqual(parse_only_tools({"parse_only_tool_names": None}), [])
        self.assertEqual(parse_only_tools(None), [])

    def test_merge_keeps_declared_tools_winning_the_name_clash(self):
        declared = [{"name": "read", "parameters": {"properties": {"path": {"type": "string"}}}}]
        merged = with_parse_only(declared, {"parse_only_tool_names": ["read", "help", "help"]})
        self.assertEqual(merged, declared + [{"name": "help"}])
        self.assertIsNone(with_parse_only(None, {}))
        self.assertIs(with_parse_only(declared, {}), declared)
        self.assertEqual(with_parse_only(None, {"parse_only_tool_names": ["help"]}), [{"name": "help"}])

    def test_the_declared_list_is_not_changed(self):
        # the merge only feeds the parser; the prompt side keeps the request's own tools
        declared = [{"name": "read"}]
        with_parse_only(declared, {"parse_only_tool_names": ["extra"]})
        self.assertEqual(declared, [{"name": "read"}])


class ParseOnlyInAction(unittest.TestCase):
    def run_parser(self, tools, text):
        p = OutputParser(thinking=False, tools=tools, declared_only=True)    # "text" mode: only known names are calls
        evs = []
        for i in range(0, len(text), 5):
            evs += p.feed(text[i:i + 5])
        evs += p.finish("stop")
        return ([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                "".join(e.text for e in evs if e.kind == "content"))

    def test_parse_only_name_is_accepted_with_its_schema(self):
        # "stage" is not in the advertised tools but arrives with a schema: the "42" stays a STRING, so the parse-only
        # entry reached the parser with its parameter types
        tools = with_parse_only([{"name": "read", "parameters": {"properties": {"path": {"type": "string"}}}}],
                                {"parse_only_tool_names": [{"name": "stage",
                                                            "parameters": {"properties": {
                                                                "value": {"type": "string"}}}}]})
        text = '<tool_call>\n<function=stage>\n<parameter=value>\n42\n</parameter>\n</function>\n</tool_call>'
        self.assertEqual(self.run_parser(tools, text), ([("stage", {"value": "42"})], ""))

    def test_without_the_field_the_call_stays_text(self):
        text = '<tool_call>\n<function=stage>\n<parameter=value>\n42\n</parameter>\n</function>\n</tool_call>'
        self.assertEqual(self.run_parser([{"name": "read"}], text), ([], text))


if __name__ == "__main__":
    unittest.main()
