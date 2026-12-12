import pytest

from conftest import FENCE, fence
from llm_output_extract import ExtractionError, extract, extract_all, extract_json, extract_tag, extract_tags


def test_json_fence_in_prose():
    text = "Sure! Here is the JSON:\n\n" + fence('{"name": "Ada", "age": 36}') + "\n\nHope that helps."
    c = extract(text)
    assert c.value == {"name": "Ada", "age": 36}
    assert c.source == "fence" and c.label == "json"
    assert c.repairs == []
    assert text[c.start:c.end] == '{"name": "Ada", "age": 36}'


def test_fence_with_repairs_reports_them():
    text = fence("{\n  name: 'Ada',\n  \"tags\": [\"a\", \"b\",],\n}")
    c = extract(text)
    assert c.value == {"name": "Ada", "tags": ["a", "b"]}
    assert set(c.repairs) == {"unquoted-keys", "single-quotes", "trailing-comma"}
    assert c.repaired


def test_tilde_fence_and_uppercase_language():
    text = "~~~\n{\"a\": 1}\n~~~"
    assert extract(text).value == {"a": 1}
    assert extract(fence('{"b": 2}', "JSON")).value == {"b": 2}


def test_unlabelled_fence_beats_bare_json():
    text = 'Example: {"x": 1}\nFinal answer:\n' + fence('{"x": 2}', "")
    assert extract(text).value == {"x": 2}


def test_later_json_fence_wins_tie():
    text = fence('{"draft": true}') + "\nOn second thought:\n" + fence('{"draft": false}')
    assert extract(text).value == {"draft": False}


def test_exact_json_preferred_over_repaired_in_same_rank():
    text = fence("{'a': 1}") + "\n" + fence('{"a": 2}')
    assert extract(text).value == {"a": 2}


def test_bare_json_in_prose_with_braces_in_strings():
    text = 'The result is {"msg": "use {braces} and \\"quotes\\"", "n": [1, 2]} as requested.'
    c = extract(text)
    assert c.value == {"msg": 'use {braces} and "quotes"', "n": [1, 2]}
    assert c.source == "bare"


def test_python_dict_in_prose():
    c = extract("The result is {'ok': True, 'items': [1, 2]} as requested.")
    assert c.value == {"ok": True, "items": [1, 2]}


def test_top_level_array():
    assert extract(fence('[{"id": 1}, {"id": 2}]')).value == [{"id": 1}, {"id": 2}]


def test_tool_call_tags():
    text = '<tool_call>\n{"name": "get", "arguments": {"id": 3}}\n</tool_call>'
    cands = extract_all(text)
    assert cands[0].value == {"name": "get", "arguments": {"id": 3}}
    assert cands[0].source == "tag" and cands[0].label == "tool_call"
    assert len(cands) == 1  # the bare JSON inside the tag is not reported twice


def test_json_tag_with_cdata():
    c = extract('<json><![CDATA[{"a": 1}]]></json>')
    assert c.value == {"a": 1}


def test_reasoning_block_is_ignored():
    text = '<think>Maybe {"a": 0} or {"a": 5}?</think>\n{"a": 1}'
    cands = extract_all(text)
    assert [c.value for c in cands] == [{"a": 1}]


def test_invoke_parameter_tool_call():
    text = '<invoke name="search"><parameter name="q">cats</parameter><parameter name="limit">5</parameter></invoke>'
    c = extract(text)
    assert c.value == {"name": "search", "arguments": {"q": "cats", "limit": 5}}
    assert c.source == "xml"


def test_xml_answer_to_json():
    text = "<answer>\n<city>Paris</city>\n<population>2102650</population>\n<tags><tag>a</tag><tag>b</tag></tags>\n</answer>"
    cands = extract_all(text)
    assert len(cands) == 1
    assert cands[0].value == {"city": "Paris", "population": 2102650, "tags": {"tag": ["a", "b"]}}


def test_generic_xml_block():
    c = extract("Here you go:\n<user><name>Jo</name><active>true</active><roles><role>admin</role></roles></user>")
    assert c.value == {"name": "Jo", "active": True, "roles": {"role": "admin"}}


def test_no_xml_option():
    text = "<user><name>Jo</name><active>true</active></user>"
    assert extract_all(text, xml=False) == []


def test_json_beats_xml():
    text = "<note><b>hi</b></note>\n" + fence('{"a": 1}')
    assert extract(text).value == {"a": 1}


def test_unclosed_fence_with_truncated_json():
    text = "Here:\n" + FENCE + 'json\n{"items": [{"id": 1, "ok": true}, {"id": 2, "ok": fa'
    c = extract(text)
    assert c.value == {"items": [{"id": 1, "ok": True}, {"id": 2, "ok": False}]}
    assert "truncated" in c.repairs and "unclosed-fence" in c.repairs


def test_unclosed_tool_call_tag():
    c = extract('<tool_call>\n{"name": "x", "arguments": {}}')
    assert c.value == {"name": "x", "arguments": {}}


def test_no_repair_mode():
    text = fence('{"a": 1,}')
    assert extract_all(text)[0].value == {"a": 1}
    assert extract_all(text, lenient=False) == []


def test_schema_selects_matching_candidate():
    text = 'Debug info: {"request_id": "abc"}\nAnswer:\n' + fence('{"name": "Ada", "age": 36}', "")
    schema = {"type": "object", "required": ["name", "age"]}
    # without schema the later unlabelled fence wins anyway; put the answer first to prove the schema decides
    text = fence('{"name": "Ada", "age": 36}', "") + '\nDebug info: ' + fence('{"request_id": "abc"}', "")
    assert extract(text).value == {"name": "Ada", "age": 36}
    text = fence('{"request_id": "abc"}') + "\n" + fence('{"other": 1}') + '\n<answer>{"name": "Bo", "age": 2}</answer>'
    assert extract(text, schema=schema).value == {"name": "Bo", "age": 2}


def test_schema_no_match_raises():
    with pytest.raises(ExtractionError, match="schema"):
        extract(fence('{"a": 1}'), schema={"required": ["b"]})


def test_nothing_found_raises():
    with pytest.raises(ExtractionError, match="no JSON"):
        extract("I cannot help with that.")


def test_extract_json_returns_value():
    text = 'Result: {"name": "Ada", "tags": ["math",],}'
    assert extract_json(text) == {"name": "Ada", "tags": ["math"]}


def test_extract_json_with_schema():
    text = 'Debug {"request_id": "abc"}\nAnswer: ' + fence('{"name": "Ada", "age": 36}', "")
    assert extract_json(text, schema={"type": "object", "required": ["name", "age"]}) == {"name": "Ada", "age": 36}


def test_extract_json_default_when_nothing_found():
    assert extract_json("I cannot help with that.", default=None) is None
    assert extract_json("no data here", default={}) == {}
    assert extract_json("no data here", default=[]) == []


def test_extract_json_raises_without_default():
    with pytest.raises(ExtractionError, match="no JSON"):
        extract_json("I cannot help with that.")


def test_extract_json_schema_no_match_default():
    assert extract_json(fence('{"a": 1}'), schema={"required": ["b"]}, default=None) is None


def test_extract_json_preserves_type():
    assert extract_json(fence('[1, 2, 3,]')) == [1, 2, 3]
    assert extract_json(fence('{"n": 5}')) == {"n": 5}


def test_non_string_input():
    with pytest.raises(TypeError):
        extract_all(None)


def test_extract_tag_helpers():
    text = "<answer>first</answer> mid <answer> second </answer>"
    assert extract_tags(text, "answer") == ["first", "second"]
    assert extract_tag(text, "answer") == "second"
    assert extract_tag(text, "answer", last=False) == "first"
    assert extract_tag(text, "missing") is None
    assert extract_tag("<answer>cut off", "answer") == "cut off"


def test_all_candidates_sorted_best_first():
    text = 'Intro {"a": 0}\n' + fence('{"a": 1}') + '\n<json>{"a": 2}</json>'
    scores = [c.score for c in extract_all(text)]
    assert scores == sorted(scores, reverse=True)
    assert extract_all(text)[0].value == {"a": 1}


def test_crlf_line_endings_windows():
    text = ("Here you go:\r\n" + fence('{"a": 1,}') + "\r\nDone.").replace("\n", "\r\n").replace("\r\r\n", "\r\n")
    c = extract(text)
    assert c.value == {"a": 1}
    assert c.source == "fence"
    assert "unclosed-fence" not in c.repairs
