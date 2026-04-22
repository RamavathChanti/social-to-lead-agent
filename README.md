# AutoStream – Social-to-Lead Agentic Workflow

A conversational AI agent built for the ServiceHive ML Intern assignment. The agent acts as a sales assistant for **AutoStream**, a fictional SaaS platform for video creators. It can answer product questions using RAG, detect when a user is ready to sign up, collect their details, and trigger a lead capture function.

---

## How to Run Locally

### Requirements
- Python 3.9+
- A free Gemini API key — get one at [https://aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)

### Setup

**1. Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/autostream-agent.git
cd autostream-agent
```

**2. Create a virtual environment**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```
> Note: The first run will download the `all-MiniLM-L6-v2` embedding model (~80 MB). This only happens once.

**4. Add your API key**

Copy `.env.example` to `.env`:
```bash
copy .env.example .env
```
Then open `.env` and paste your Gemini API key:
```
GOOGLE_API_KEY=your_key_here
```

**5. Run the agent**
```bash
python main.py
```

### Option B: Run with Docker (Recommended for production)

If you have Docker installed, you can easily containerize and run the agent:

**1. Build the Docker image**
```bash
docker build -t autostream-agent .
```

**2. Run the container**
```bash
docker run -it --env-file .env autostream-agent
```

### Example interaction
```
You: Hi, what are your pricing plans?
  [Product Inquiry]
Aria: We have two plans...
      - Basic: $29/month — 10 videos, 720p
      - Pro: $79/month — Unlimited videos, 4K, AI captions

You: That sounds great, I want to try the Pro plan for my YouTube channel
  [HIGH INTENT - Lead detected!]
Aria: Awesome! Could I get your full name to get you started?

You: John Smith
Aria: Thanks John! What's your email address?

You: john@example.com
Aria: And I see you're on YouTube — let me set that up for you!

Lead captured successfully: John Smith, john@example.com, YouTube
```

---

## Project Structure

```
autostream-agent/
├── agent/
│   ├── state.py           # LangGraph state definition
│   ├── intent_detector.py # Classifies user intent using Gemini
│   ├── rag_pipeline.py    # RAG pipeline using FAISS + sentence-transformers
│   ├── tools.py           # Tool definitions (RAG search + lead capture)
│   └── graph.py           # Full LangGraph agent graph
├── knowledge_base/
│   └── autostream_kb.md   # Local knowledge base (pricing, policies, FAQs)
├── main.py                # Run this to start the agent
├── requirements.txt
├── .env.example
└── README.md
```

---

## Architecture Explanation (~200 words)

I chose **LangGraph** over vanilla LangChain because this workflow isn't a simple linear chain — it needs to branch based on intent, loop back after tool calls, and maintain state across multiple conversation turns. LangGraph lets me model the agent as a proper stateful graph where each node has a specific job.

The graph has three nodes: `intent_router`, `chatbot`, and `tools`. Every user message first goes through `intent_router`, which uses Gemini to classify intent into one of four categories (greeting, product inquiry, high intent, or unknown). This classification is stored in the shared state. Then the `chatbot` node handles the actual response — it uses the intent and any collected lead info to decide what to say next and whether to call a tool. If the LLM requests a tool call, the `tools` node executes it and the result is fed back to the chatbot.

State is managed using LangGraph's `AgentState` TypedDict with a `MemorySaver` checkpointer. The `messages` field uses the `add_messages` reducer, which appends new messages instead of overwriting history. A unique `thread_id` per session lets the checkpointer restore the full conversation state on every turn, giving the agent memory across 5–6+ turns without any manual history management.

---

## WhatsApp Deployment via Webhooks

To deploy this agent on WhatsApp, I would use the **WhatsApp Business API (Meta Cloud API)** with a webhook-based server.

### How it would work

When a user messages the WhatsApp number, Meta sends a POST request to a webhook URL I control. My server parses the sender's phone number and message, runs it through the LangGraph agent, and sends the response back via the WhatsApp API.

Here's the basic architecture:

```
User sends WhatsApp message
       |
       v
Meta Cloud API
       |  (POST webhook event)
       v
FastAPI / Flask Server  (deployed on Railway / Render / AWS)
       |
       |- Extract phone number (used as thread_id for per-user memory)
       |- Extract message text
       v
LangGraph Agent (same code as this project)
       |
       v
FastAPI sends response back via WhatsApp API
       |
       v
User receives reply on WhatsApp
```

### Key implementation steps

**1. Register a WhatsApp Business App** on the Meta Developer Portal and get an access token.

**2. Set up a webhook endpoint** (FastAPI example):

```python
from fastapi import FastAPI, Request
import httpx, os

app = FastAPI()
WA_TOKEN = os.getenv("WA_ACCESS_TOKEN")
WA_PHONE_ID = os.getenv("WA_PHONE_NUMBER_ID")
VERIFY_TOKEN = os.getenv("WA_VERIFY_TOKEN")

@app.get("/webhook")
async def verify(hub_mode: str, hub_challenge: str, hub_verify_token: str):
    # Meta calls this to confirm the webhook URL is valid
    if hub_verify_token == VERIFY_TOKEN:
        return int(hub_challenge)
    return {"error": "Invalid token"}, 403

@app.post("/webhook")
async def receive_message(request: Request):
    data = await request.json()
    change = data["entry"][0]["changes"][0]["value"]

    phone = change["contacts"][0]["wa_id"]         # sender's phone number
    text = change["messages"][0]["text"]["body"]   # message content

    # phone number = unique thread_id so each user has their own memory
    config = {"configurable": {"thread_id": phone}}
    agent_reply = run_agent(text, config)          # run through our LangGraph agent

    # send the reply back via WhatsApp
    async with httpx.AsyncClient() as client:
        await client.post(
            f"https://graph.facebook.com/v19.0/{WA_PHONE_ID}/messages",
            headers={"Authorization": f"Bearer {WA_TOKEN}"},
            json={
                "messaging_product": "whatsapp",
                "to": phone,
                "type": "text",
                "text": {"body": agent_reply}
            }
        )
    return {"status": "ok"}
```

**3. Register the webhook URL** in the Meta Developer Portal under WhatsApp > Configuration.

**4. Subscribe to the `messages` field** in webhook fields.

**5. Deploy** to any HTTPS-enabled server (Railway, Render, or AWS Lambda + API Gateway all work fine).

The key design decision here is using the **phone number as the `thread_id`** — this way each WhatsApp user automatically gets their own isolated conversation memory through LangGraph's `MemorySaver`.

---

## Tech Stack

| Component | Choice | Reason |
|---|---|---|
| Framework | LangGraph | Stateful graph-based agent, handles branching and looping |
| LLM | Gemini 1.5 Flash | Fast, free tier available, strong instruction following |
| Embeddings | all-MiniLM-L6-v2 | Local model, no API needed, good quality |
| Vector Store | FAISS | Lightweight, no server needed, works great locally |
| Memory | MemorySaver (LangGraph) | Built-in, thread-scoped, zero extra setup |
| Language | Python 3.9+ | As per assignment requirements |

---

## Assignment Checklist

| Requirement | Status |
|---|---|
| Intent classification (greeting / inquiry / high_intent) | Done |
| RAG from local knowledge base file | Done |
| Pricing + policies in knowledge base | Done |
| Lead capture - asks name, email, platform one at a time | Done |
| mock_lead_capture called only after all 3 fields collected | Done |
| LangGraph framework | Done |
| Gemini 1.5 Flash LLM | Done |
| State retained across 5-6 turns (MemorySaver) | Done |
| requirements.txt | Done |
| README with run instructions + architecture + WhatsApp | Done |
