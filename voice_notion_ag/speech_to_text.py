import base64
import subprocess
from openai import OpenAI
from dotenv import load_dotenv

from voice_notion_ag import config

import logging
_logger = logging.getLogger(__name__)

load_dotenv()  # Load environment variables from .env file


client = OpenAI(api_key=config.OPENAI_API_KEY)



def transcribe_audio(file_path: str) -> str:
    """Transcribe a local audio file to text using OpenAI's Whisper model."""
    with open(file_path, "rb") as audio_file:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
        )
    text = transcript.text.strip()

    return text


if __name__ == "__main__":
    print(transcribe_audio("./dog.wav"))