# main.py
# Entry point for the AutoStream Social-to-Lead Agent.
#
# Run this file to start a conversation with the agent in your terminal.
# Make sure you've set GOOGLE_API_KEY in a .env file first.

import sys
import os
import uuid

# fix encoding on Windows so special characters don't crash the terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from agent.graph import build_graph


# load the .env file
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    print("\nERROR: GOOGLE_API_KEY not found.")
    print("Please create a .env file and add your Gemini API key:")
    print("  GOOGLE_API_KEY=your_key_here")
    print("\nGet a free key at: https://aistudio.google.com/app/apikey\n")
    sys.exit(1)


def run():
    """Main chat loop."""
    print("\n" + "=" * 60)
    print("  AutoStream - Social-to-Lead Conversational Agent")
    print("  Powered by LangGraph + Gemini 1.5 Flash")
    print("=" * 60)
    print("\nHi! I'm Aria, your AutoStream assistant.")
    print("Ask me about pricing, features, or say you're ready to sign up!")
    print("(type 'quit' to exit)\n")

    # build the agent graph
    graph, _ = build_graph(GOOGLE_API_KEY)

    # each session gets a unique thread_id so LangGraph can track memory
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    intent_labels = {
        "greeting": "[Greeting]",
        "product_inquiry": "[Product Inquiry]",
        "high_intent": "[HIGH INTENT - Lead detected!]",
        "unknown": "[Unknown]",
    }

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "bye"):
            print("Aria: Thanks for chatting! Have a great day!")
            break

        # stream the graph execution so we can show intent and response
        aria_response = ""
        intent_shown = False

        try:
            for event in graph.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=config,
                stream_mode="values",
            ):
                # show the detected intent once per turn
                if not intent_shown and event.get("intent"):
                    label = intent_labels.get(event["intent"], "")
                    if label:
                        print(f"  {label}")
                    intent_shown = True

                # grab the latest AI reply (skip tool call messages)
                for msg in reversed(event.get("messages", [])):
                    if msg.type == "ai" and not getattr(msg, "tool_calls", None):
                        # Gemeni 2.5 returns content as a list of dicts, parse it if needed
                        if isinstance(msg.content, list):
                            aria_response = "".join(
                                [chunk.get("text", "") for chunk in msg.content if isinstance(chunk, dict)]
                            )
                        else:
                            aria_response = str(msg.content)
                        break

            print("-" * 60)
            if aria_response:
                print(f"Aria: {aria_response}")
            print("-" * 60 + "\n")

        except Exception as e:
            print(f"\nSomething went wrong: {e}")
            print("Check your API key and try again.\n")


if __name__ == "__main__":
    run()
