import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY=os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY=os.getenv("TAVILY_API_KEY")
CHAT_MODEL=os.getenv("CHAT_MODEL","gpt-5.4-nano")
STT_MODEL=os.getenv("STT_MODEL","gpt-audio-1.5")
TTS_MODEL=os.getenv("TTS_MODEL","gpt-audio-1.5")
TTS_VOICE=os.getenv("TTS_VOICE","alloy")

def validate() -> None:
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is not set in the environment variables.")

    if not TAVILY_API_KEY:
        raise ValueError("TAVIL_API_KEY is not set in the environment variables.")
