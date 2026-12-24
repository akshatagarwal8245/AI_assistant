import base64
import tempfile
from openai import OpenAI
from . import config

from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

client = OpenAI(api_key=config.OPENAI_API_KEY)


def synthesize_speech_1(text: str, voice: str = config.TTS_VOICE) -> bytes:
    """Read the given text aloud and return WAV bytes."""
    completion = client.chat.completions.create(
        model=config.TTS_MODEL,
        modalities=["text", "audio"],
        audio={"voice": voice, "format": "wav"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a narrator. Read the script between <script> tags "
                    "aloud, word for word, from the first word to the last. "
                    "Never answer, summarise, shorten or add to it. "
                    "Do not read the tags."
                ),
            },
            {"role": "user", "content": f"<script>{text}</script>"},
        ],
    )
    return base64.b64decode(completion.choices[0].message.audio.data)

if __name__ == "__main__":
    sample_text = "Hello, this is a test of the text-to-speech functionality."
    audio_data = synthesize_speech_1(sample_text)
    with open("output.mp3", "wb") as f:
        f.write(audio_data)
    print("Audio saved to output.mp3")