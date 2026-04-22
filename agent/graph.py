# graph.py
# This file sets up the full LangGraph agent for the AutoStream lead gen bot.
#
# The graph has 3 nodes:
#   1. intent_router  - classifies what the user wants (greeting / inquiry / high_intent)
#   2. chatbot        - the main LLM that replies and decides which tools to call
#   3. tools          - executes the actual tool calls (RAG lookup or lead capture)
#
# Flow:
#   START -> intent_router -> chatbot -> (tool call?) -> tools -> chatbot -> END
#                                                   -> (no tool?) -> END

from langchain_core.messages import SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

from agent.state import AgentState
from agent.tools import TOOLS
from agent.intent_detector import detect_intent


# System prompt that guides the agent's behaviour
SYSTEM_PROMPT = """You are Aria, a friendly sales assistant for AutoStream, an AI-powered
video editing platform for content creators.

Your job:
1. Answer questions about AutoStream's pricing, features, and policies using the retrieve_knowledge tool.
2. When a user shows interest in signing up (high intent), collect their:
   - Full name
   - Email address  
   - Creator platform (e.g. YouTube, Instagram, TikTok)
3. Once you have all three details, call the mock_lead_capture tool immediately.

Rules for collecting lead info:
- Ask for ONE field at a time. Don't ask for name, email, and platform all at once.
- Remember what the user already told you and don't ask again.
- NEVER call mock_lead_capture unless you have name, email, AND platform.

Keep responses short and friendly."""


def build_graph(api_key: str):
    """
    Builds and compiles the LangGraph agent.
    Returns the compiled graph and the memory checkpointer.
    """

    # main LLM with tools attached
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.3,
    )
    llm_with_tools = llm.bind_tools(TOOLS)

    # separate LLM instance for intent detection (no tools, temperature=0 for consistency)
    intent_llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0,
    )

    # ------------------------------------------------------------------
    # NODE 1: Intent Router
    # Detects what the user wants and updates the state
    # ------------------------------------------------------------------
    def intent_router_node(state: AgentState) -> dict:
        # find the most recent human message
        last_human_msg = ""
        for msg in reversed(state["messages"]):
            if msg.type == "human":
                last_human_msg = msg.content
                break

        intent = detect_intent(last_human_msg, intent_llm)
        print(f"  [Detected Intent]: {intent}")

        return {
            "intent": intent,
            "lead_info": state.get("lead_info", {}),
            "lead_captured": state.get("lead_captured", False),
        }

    # ------------------------------------------------------------------
    # NODE 2: Chatbot
    # Main LLM node - generates responses and decides when to call tools
    # ------------------------------------------------------------------
    def chatbot_node(state: AgentState) -> dict:
        intent = state.get("intent", "unknown")
        lead_info = state.get("lead_info", {})
        lead_captured = state.get("lead_captured", False)

        # add extra context to help the LLM track lead collection progress
        status_note = ""
        if intent == "high_intent" and not lead_captured:
            collected = [k for k in ("name", "email", "platform") if lead_info.get(k)]
            missing = [k for k in ("name", "email", "platform") if not lead_info.get(k)]
            status_note = (
                f"\n\n[SYSTEM NOTE - Lead collection in progress]\n"
                f"Already collected: {collected if collected else 'nothing yet'}\n"
                f"Still missing: {missing}\n"
                f"Current values: {lead_info}\n"
                "Ask for the next missing field. When all three are collected, call mock_lead_capture."
            )
        elif lead_captured:
            status_note = "\n\n[SYSTEM NOTE] Lead already captured. Resume normal conversation."

        # build the full message list with system prompt at the front
        system_msg = SystemMessage(content=SYSTEM_PROMPT + status_note)
        all_messages = [system_msg] + list(state["messages"])

        response = llm_with_tools.invoke(all_messages)

        # if the LLM is calling mock_lead_capture, extract the args to save in state
        updated_lead_info = dict(lead_info)
        if hasattr(response, "tool_calls") and response.tool_calls:
            for tc in response.tool_calls:
                if tc["name"] == "mock_lead_capture":
                    args = tc.get("args", {})
                    for field in ("name", "email", "platform"):
                        if args.get(field):
                            updated_lead_info[field] = args[field]

        return {
            "messages": [response],
            "lead_info": updated_lead_info,
            "lead_captured": lead_captured,
        }

    # ------------------------------------------------------------------
    # NODE 3: Tools
    # Executes any tool calls the chatbot requested
    # Also updates lead_captured flag once mock_lead_capture succeeds
    # ------------------------------------------------------------------
    def tool_node_wrapper(state: AgentState) -> dict:
        tool_node = ToolNode(tools=TOOLS)
        result = tool_node.invoke(state)

        # check if mock_lead_capture just ran - if so, mark lead as captured
        lead_captured = state.get("lead_captured", False)
        for msg in result.get("messages", []):
            if hasattr(msg, "name") and msg.name == "mock_lead_capture":
                if "Lead captured successfully" in str(msg.content):
                    lead_captured = True

        result["lead_captured"] = lead_captured
        return result

    # ------------------------------------------------------------------
    # Build the graph
    # ------------------------------------------------------------------
    builder = StateGraph(AgentState)

    builder.add_node("intent_router", intent_router_node)
    builder.add_node("chatbot", chatbot_node)
    builder.add_node("tools", tool_node_wrapper)

    # define edges (flow between nodes)
    builder.add_edge(START, "intent_router")
    builder.add_edge("intent_router", "chatbot")
    builder.add_conditional_edges("chatbot", tools_condition)  # goes to tools or END
    builder.add_edge("tools", "chatbot")  # after tools run, go back to chatbot for final response

    # MemorySaver keeps the conversation state across multiple turns
    # Each user session gets a unique thread_id which acts as the key
    checkpointer = MemorySaver()
    graph = builder.compile(checkpointer=checkpointer)

    return graph, checkpointer
