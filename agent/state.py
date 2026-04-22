# state.py
# Defines the LangGraph state for our AutoStream agent.
# The state is shared across all nodes in the graph and keeps
# track of the conversation history, the detected intent, and
# whatever lead information we've collected so far.

from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    # Full message history - using add_messages so new messages
    # are appended instead of overwriting previous ones
    messages: Annotated[list, add_messages]

    # The most recently detected intent
    # Can be: "greeting", "product_inquiry", "high_intent", "unknown"
    intent: str

    # Lead details collected so far (built up over multiple turns)
    lead_info: dict

    # Becomes True once mock_lead_capture has been successfully called
    lead_captured: bool
