import os
import whisper
import shutil

# Add ffmpeg path explicitly
os.environ["PATH"] += os.pathsep + r"C:\ffmpeg\bin"

print("FFmpeg found:", shutil.which("ffmpeg"))

model = whisper.load_model("small")

def transcribe_audio(audio_file):
    result = model.transcribe(
        audio_file,
        language="en",
        fp16=False,
        temperature=0
    )
    return result["text"]