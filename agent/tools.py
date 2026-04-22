# tools.py
# Defines the two main tools used by our agent:
#   1. retrieve_knowledge - searches our local knowledge base using RAG
#   2. mock_lead_capture  - simulates saving a lead to a CRM

import re
from langchain_core.tools import tool
from agent.rag_pipeline import retrieve


@tool
def retrieve_knowledge(query: str) -> str:
    """
    Search the AutoStream knowledge base and return relevant information.
    Use this whenever the user asks about pricing, features, or company policies.

    Args:
        query: the user's question

    Returns:
        matching text from the knowledge base
    """
    return retrieve(query)


@tool
def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Capture a qualified lead once we have collected all three required details.
    IMPORTANT: Only call this after getting name, email, AND platform from the user.
    Do not call with placeholder or missing values.

    Args:
        name: user's full name
        email: user's email address
        platform: the creator platform they use (e.g. YouTube, Instagram, TikTok)

    Returns:
        confirmation string
    """
    # basic email check before saving
    if not re.match(r"[^@]+@[^@]+\.[^@]+", email):
        return f"Invalid email: '{email}'. Please ask the user to provide a valid email address."

    # This is the required mock function from the assignment spec
    print(f"Lead captured successfully: {name}, {email}, {platform}")

    return f"Lead captured successfully: {name}, {email}, {platform}"


# list of all tools to pass to the agent
TOOLS = [retrieve_knowledge, mock_lead_capture]
