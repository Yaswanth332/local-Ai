import asyncio
import edge_tts
import pygame
import os
import time

VOICE = "en-US-GuyNeural"

async def generate(text):
    await edge_tts.Communicate(
        text,
        VOICE
    ).save("voice.mp3")

def speak(text):
    asyncio.run(generate(text))

    pygame.mixer.init()
    pygame.mixer.music.load("voice.mp3")
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        time.sleep(0.1)

    pygame.mixer.quit()
    os.remove("voice.mp3")