from __future__ import annotations

import pytest

from sweagent.agent.commands import Command
from sweagent.agent.parsing import (
    ActionParser,
    EditFormat,
    FormatError,
    Identity,
    JsonParser,
    ParseFunction,
    ThoughtActionParser,
    XMLThoughtActionParser,
)


def test_parse_function_registry():
    assert isinstance(ParseFunction.get("ActionParser"), ActionParser)
    assert isinstance(ParseFunction.get("ThoughtActionParser"), ThoughtActionParser)
    assert isinstance(ParseFunction.get("XMLThoughtActionParser"), XMLThoughtActionParser)
    assert isinstance(ParseFunction.get("EditFormat"), EditFormat)
    assert isinstance(ParseFunction.get("Identity"), Identity)
    assert isinstance(ParseFunction.get("JsonParser"), JsonParser)
    with pytest.raises(ValueError):
        ParseFunction.get("InvalidParser")


def test_action_parser():
    parser = ActionParser()
    command = Command(code="ls", name="ls")
    thought, action = parser("ls -l", [command])
    assert thought == "ls -l"
    assert action == "ls -l"
    with pytest.raises(FormatError):
        parser("invalid command", [command])


def test_thought_action_parser():
    parser = ThoughtActionParser()
    model_response = "Let's look at the files in the current directory.\n```\nls -l\n```"
    thought, action = parser(model_response, [])
    assert thought == "Let's look at the files in the current directory.\n"
    assert action == "ls -l\n"
    with pytest.raises(FormatError):
        parser("No code block", [])


def test_xml_thought_action_parser():
    parser = XMLThoughtActionParser()
    model_response = "Let's look at the files in the current directory.\n<command>\nls -l\n</command>"
    thought, action = parser(model_response, [])
    assert thought == "Let's look at the files in the current directory."
    assert action == "ls -l"
    with pytest.raises(FormatError):
        parser("No command tags", [])


def test_edit_format_parser():
    parser = EditFormat()
    model_response = "Let's replace the contents.\n```\nimport os\nos.listdir()\n```"
    thought, action = parser(model_response, [])
    assert thought == "Let's replace the contents.\n"
    assert action == "import os\nos.listdir()\n"
    with pytest.raises(FormatError):
        parser("No code block", [])


def test_identity_parser():
    parser = Identity()
    model_response = "Return as is"
    thought, action = parser(model_response, [])
    assert thought == model_response
    assert action == model_response


def test_json_parser():
    parser = JsonParser()
    model_response = '{"thought": "List files", "command": {"name": "ls", "arguments": {"path": "."}}}'
    thought, action = parser(model_response, [])
    assert thought == "List files"
    assert action == "ls ."

    invalid_json = "Not a JSON"
    with pytest.raises(FormatError):
        parser(invalid_json, [])

    missing_keys = '{"thought": "Missing command key"}'
    with pytest.raises(FormatError):
        parser(missing_keys, [])


def test_agent_rejects_unclosed_multiline_edit_and_guards_with_pre_action():
    from pathlib import Path
    from sweagent.agent.agents import Agent, AgentArguments
    from sweagent.agent.models import ModelArguments

    args = AgentArguments(
        model=ModelArguments("instant_empty_submit"),
        config_file=Path(__file__).parents[1] / "config/jifang-ripgrep.yaml",
    )
    agent = Agent("primary", args)
    assert agent._has_unclosed_multiline_command("edit 3772:3777\n")
    assert not agent._has_unclosed_multiline_command("edit 1:2\nfn a() {}\nend_of_edit\n")
    assert not agent._has_unclosed_multiline_command("grep -n edit src/lib.rs\n")

    guarded = agent._guard_multiline_input("open src/lib.rs\nedit 1:2\nfn a() {}\nend_of_edit\n")
    assert "edit 1:2 << 'end_of_edit'\nfn a() {}\nend_of_edit" in guarded
