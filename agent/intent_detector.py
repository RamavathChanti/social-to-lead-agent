# intent_detector.py
# A simple intent classifier that uses Gemini to figure out
# what the user is trying to do.
#
# Intent labels:
#   - greeting        : user is just saying hi / small talk
#   - product_inquiry : user is asking about features, pricing, policies
#   - high_intent     : user wants to sign up or try the product
#   - unknown         : anything else

import json
from langchain_core.messages import HumanMessage, SystemMessage


CLASSIFIER_PROMPT = """
You are an intent classifier for AutoStream, a video editing SaaS for content creators.

Look at the user's latest message and classify it into ONE of these categories:
  - greeting        : hello, hi, how are you, small talk
  - product_inquiry : questions about features, pricing, plans, refund policy, support
  - high_intent     : user is ready to sign up, subscribe, or try the product
                      (phrases like "I want to try", "sign me up", "let's do it",
                       "I'll take the Pro plan", "how do I get started", "I'm ready")
  - unknown         : anything that doesn't fit the above

Reply with ONLY a JSON object like this (no extra text):
{"intent": "high_intent"}
"""


def detect_intent(user_message: str, llm) -> str:
    """
    Classifies the user's message and returns one of:
    'greeting', 'product_inquiry', 'high_intent', 'unknown'
    """
    messages = [
        SystemMessage(content=CLASSIFIER_PROMPT),
        HumanMessage(content=user_message),
    ]

    try:
        response = llm.invoke(messages)
        raw = response.content.strip()

        # Gemini sometimes wraps JSON in markdown code blocks, strip that first
        if raw.startswith("```"):
            parts = raw.split("```")
            raw = parts[1] if len(parts) > 1 else raw
            if raw.startswith("json"):
                raw = raw[4:].strip()

        data = json.loads(raw)
        intent = data.get("intent", "unknown")

        # make sure we only return valid labels
        valid = ["greeting", "product_inquiry", "high_intent", "unknown"]
        if intent not in valid:
            intent = "unknown"

        return intent

    except Exception as e:
        # if something goes wrong just return unknown and keep going
        print(f"[Intent] Warning: could not parse intent response - {e}")
        return "unknown"
