from backend.agent.lc.output_parsers import parse_json_output


def test_parse_json_output():
    assert parse_json_output('{"ok": true}') == {"ok": True}
