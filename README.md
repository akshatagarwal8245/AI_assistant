# Aria: Voice-Controlled AI Assistant

Speak a request; Aria replies by voice and can work with Gmail, Notion and the web.

## Architecture
Voice -> Speech-to-text -> Orchestrator agent -> Notion / Gmail / Research agents -> Text-to-speech

## Tech stack
Python, FastAPI, LangChain, OpenAI, MCP, Tavily

## Run locally
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and add your keys
3. Sign in to the Notion and Gmail MCP servers
4. `python -m uvicorn webapp.server:app`
