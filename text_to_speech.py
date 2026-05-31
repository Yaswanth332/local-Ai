import asyncio
import edge_tts
import pygame
import os
import time
import tempfile
from pathlib import Path
from uuid import uuid4

VOICE = "en-US-GuyNeural"

async def generate(text, filename):
    await edge_tts.Communicate(text, VOICE).save(filename)


def speak(text):
    temp_dir = Path(tempfile.gettempdir())
    temp_file = temp_dir / f"voice_{uuid4().hex}.mp3"

    try:
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            loop.run_until_complete(generate(text, str(temp_file)))
        finally:
            loop.close()

        pygame.mixer.init()
        pygame.mixer.music.load(str(temp_file))
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy():
            time.sleep(0.1)

        pygame.mixer.quit()
    except Exception as e:
        print(f"TTS speak failed: {e}")
    finally:
        if temp_file.exists():
            try:
                temp_file.unlink()
            except Exception:
                pass