"""Public history reads must return copies, including nested message state.

``Agent.get_chat_history()`` and ``Agent.get_session_messages()`` used to hand
out the stored ``Message`` objects. Editing a returned message, even with
``cache_session=False``, changed the in-memory session and the next model
prompt without a save. Database adapters keep the serialized row canonical
and share deserialized run objects across reads, so the public getters have
to isolate callers from that shared state.

A shallow copy is not enough: ``Message.content`` can be a list of blocks,
and images, tool calls, and references are nested mutable objects.
"""

from typing import Any, AsyncIterator, Iterator, List, Optional

import pytest

from agno.agent import Agent
from agno.db.base import SessionType
from agno.db.in_memory import InMemoryDb
from agno.db.sqlite import SqliteDb
from agno.media import Image
from agno.models.base import Model
from agno.models.message import Message, MessageMetrics
from agno.models.response import ModelResponse
from agno.team import Team
from agno.utils.message import copy_messages


class EchoHistory(Model):
    """Offline model that records the prompt and echoes user message text."""

    def __init__(self):
        super().__init__(id="offline", name="offline", provider="test")
        self.seen_messages: List[List[Message]] = []

    def invoke(self, *args, **kwargs) -> ModelResponse:
        messages = kwargs["messages"] if "messages" in kwargs else args[0]
        self.seen_messages.append(list(messages))
        users = [m.get_content_string() for m in messages if m.role == "user"]
        return ModelResponse(role="assistant", content=" | ".join(users), response_usage=MessageMetrics())

    async def ainvoke(self, *args, **kwargs) -> ModelResponse:
        return self.invoke(*args, **kwargs)

    def invoke_stream(self, *args, **kwargs) -> Iterator[ModelResponse]:
        yield self.invoke(*args, **kwargs)

    async def ainvoke_stream(self, *args, **kwargs) -> AsyncIterator[ModelResponse]:
        yield self.invoke(*args, **kwargs)

    def _parse_provider_response(self, response: Any, **kwargs) -> ModelResponse:
        return response

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response


def _user_message(messages: List[Message]) -> Message:
    return next(m for m in messages if m.role == "user")


def _make_agent(db: Optional[Any] = None, session_id: str = "demo", cache_session: bool = False) -> Agent:
    return Agent(
        model=EchoHistory(),
        db=db if db is not None else InMemoryDb(),
        session_id=session_id,
        add_history_to_context=True,
        cache_session=cache_session,
        telemetry=False,
    )


def test_copy_messages_isolates_nested_state():
    original = Message(
        role="user",
        content=[{"type": "text", "text": "Original"}],
        tool_calls=[{"id": "call_1", "function": {"name": "lookup", "arguments": "{}"}}],
        images=[Image(url="https://example.com/a.png")],
    )

    copied = copy_messages([original])[0]

    assert copied is not original
    assert copied.content is not original.content
    assert copied.content[0] is not original.content[0]
    assert copied.tool_calls is not original.tool_calls
    assert copied.tool_calls[0] is not original.tool_calls[0]
    assert copied.images is not original.images
    assert copied.images[0] is not original.images[0]

    copied.content[0]["text"] = "Mutated"
    copied.tool_calls[0]["function"]["arguments"] = '{"x": 1}'
    copied.images[0].url = "https://example.com/mutated.png"

    assert original.content[0]["text"] == "Original"
    assert original.tool_calls[0]["function"]["arguments"] == "{}"
    assert original.images[0].url == "https://example.com/a.png"


def test_editing_chat_history_does_not_change_session_or_next_prompt():
    db = InMemoryDb()
    agent = _make_agent(db=db)
    agent.run("Original")

    history = agent.get_chat_history()
    user = _user_message(history)
    assert user.content == "Original"
    user.content = "Display only"

    raw = db.get_session("demo", session_type=SessionType.AGENT, deserialize=False)
    stored_user = next(m for m in raw["runs"][0]["messages"] if m["role"] == "user")
    session_user = _user_message(agent.get_session().get_messages())

    assert stored_user["content"] == "Original"
    assert session_user.content == "Original"
    assert _user_message(agent.get_chat_history()).content == "Original"
    assert _user_message(agent.get_session_messages()).content == "Original"
    assert agent.run("Next").content == "Original | Next"


def test_editing_session_messages_does_not_change_session_or_next_prompt():
    agent = _make_agent()
    agent.run("Original")

    messages = agent.get_session_messages()
    _user_message(messages).content = "Display only"

    assert _user_message(agent.get_session_messages()).content == "Original"
    assert _user_message(agent.get_session().get_messages()).content == "Original"
    assert agent.run("Next").content == "Original | Next"


def test_nested_history_mutation_does_not_change_session_or_next_prompt():
    agent = _make_agent()
    agent.run(
        Message(
            role="user",
            content=[{"type": "text", "text": "Original"}],
            images=[Image(url="https://example.com/a.png")],
        )
    )

    history = agent.get_chat_history()
    user = _user_message(history)
    user.content[0]["text"] = "Mutated nested"
    user.images[0].url = "https://example.com/mutated.png"

    reread = _user_message(agent.get_chat_history())
    stored = _user_message(agent.get_session().get_messages())
    assert reread.content[0]["text"] == "Original"
    assert reread.images[0].url == "https://example.com/a.png"
    assert stored.content[0]["text"] == "Original"
    assert stored.images[0].url == "https://example.com/a.png"

    agent.run("Next")
    prompt_user = _user_message(agent.model.seen_messages[-1])
    assert prompt_user.content[0]["text"] == "Original"
    assert prompt_user.images[0].url == "https://example.com/a.png"


def test_nested_session_message_mutation_does_not_change_stored_tool_calls():
    db = InMemoryDb()
    agent = _make_agent(db=db)
    agent.run("Original")

    session = db.get_session("demo", session_type=SessionType.AGENT)
    assistant = next(m for m in session.runs[0].messages if m.role == "assistant")
    assistant.tool_calls = [{"id": "call_1", "function": {"name": "lookup", "arguments": "{}"}}]
    db.upsert_session(session)

    messages = agent.get_session_messages()
    returned_assistant = next(m for m in messages if m.role == "assistant")
    returned_assistant.tool_calls[0]["function"]["arguments"] = '{"mutated": true}'

    reread = next(m for m in agent.get_session_messages() if m.role == "assistant")
    stored = next(m for m in agent.get_session().get_messages() if m.role == "assistant")
    assert reread.tool_calls[0]["function"]["arguments"] == "{}"
    assert stored.tool_calls[0]["function"]["arguments"] == "{}"


def test_public_history_reads_are_copies_but_session_get_messages_stays_shared():
    agent = _make_agent()
    agent.run("Original")

    session_messages = agent.get_session().get_messages()
    public_messages = agent.get_session_messages()
    history = agent.get_chat_history()

    assert public_messages[0] is not session_messages[0]
    assert history[0] is not session_messages[0]
    assert agent.get_chat_history()[0] is not history[0]


def test_sqlite_history_edit_does_not_change_next_prompt(tmp_path):
    db = SqliteDb(db_file=str(tmp_path / "history.db"))
    agent = _make_agent(db=db, session_id="sql")
    agent.run("Original")

    _user_message(agent.get_chat_history()).content = "Display only"

    assert _user_message(agent.get_chat_history()).content == "Original"
    assert agent.run("Next").content == "Original | Next"


def test_cached_session_history_edit_does_not_change_next_prompt():
    agent = _make_agent(cache_session=True)
    agent.run("Original")

    _user_message(agent.get_chat_history()).content = "Display only"

    assert _user_message(agent.get_chat_history()).content == "Original"
    assert agent.run("Next").content == "Original | Next"


@pytest.mark.asyncio
async def test_async_history_and_session_message_edits_are_isolated():
    agent = _make_agent()
    await agent.arun("Original")

    history = await agent.aget_chat_history()
    _user_message(history).content = "Display only"
    messages = await agent.aget_session_messages()
    _user_message(messages).content = "Also display only"

    nested = _user_message(await agent.aget_chat_history())
    assert nested.content == "Original"
    assert _user_message(await agent.aget_session_messages()).content == "Original"

    result = await agent.arun("Next")
    assert result.content == "Original | Next"


def test_team_cached_history_edit_does_not_change_next_prompt():
    member = Agent(name="member", model=EchoHistory(), telemetry=False)
    team = Team(
        members=[member],
        model=EchoHistory(),
        db=InMemoryDb(),
        session_id="team",
        add_history_to_context=True,
        cache_session=True,
        telemetry=False,
    )
    team.run(
        Message(
            role="user",
            content=[{"type": "text", "text": "Original"}],
            images=[Image(url="https://example.com/a.png")],
        )
    )

    history_user = _user_message(team.get_chat_history())
    history_user.content[0]["text"] = "Display only"
    history_user.images[0].url = "https://example.com/mutated.png"
    session_user = _user_message(team.get_session_messages())
    session_user.content[0]["text"] = "Also display only"

    reread = _user_message(team.get_chat_history())
    stored = _user_message(team.get_session().get_messages())
    assert reread.content[0]["text"] == "Original"
    assert reread.images[0].url == "https://example.com/a.png"
    assert stored.content[0]["text"] == "Original"
    assert stored.images[0].url == "https://example.com/a.png"
    assert team.run("Next").content == "Original | Next"


@pytest.mark.asyncio
async def test_team_async_history_edit_does_not_change_next_prompt():
    member = Agent(name="member", model=EchoHistory(), telemetry=False)
    team = Team(
        members=[member],
        model=EchoHistory(),
        db=InMemoryDb(),
        session_id="team-async",
        add_history_to_context=True,
        cache_session=True,
        telemetry=False,
    )
    await team.arun("Original")

    history = await team.aget_chat_history()
    _user_message(history).content = "Display only"
    messages = await team.aget_session_messages()
    _user_message(messages).content = "Also display only"

    assert _user_message(await team.aget_chat_history()).content == "Original"
    result = await team.arun("Next")
    assert result.content == "Original | Next"
