import os
import shutil

# Add ffmpeg path explicitly
os.environ["PATH"] += os.pathsep + r"C:\ffmpeg\bin"

print("FFmpeg found:", shutil.which("ffmpeg"))

_model = None

def get_model():
    global _model
    if _model is None:
        import whisper
        _model = whisper.load_model("small")
    return _model


def transcribe_audio(audio_file):
    result = get_model().transcribe(
        audio_file, language="en", fp16=False, temperature=0
    )
    return result["text"]
