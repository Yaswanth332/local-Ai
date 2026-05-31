import os

os.environ["PATH"] += os.pathsep + r"C:\ffmpeg\bin"
import sounddevice as sd
import soundfile as sf
import shutil

print("FFmpeg:", shutil.which("ffmpeg"))
import whisper

duration = 5
sample_rate = 16000

print("Speak now...")

audio = sd.rec(
    int(duration * sample_rate),
    samplerate=sample_rate,
    channels=1
)

sd.wait()

sf.write(
    "recording.wav",
    audio,
    sample_rate
)

print("Audio saved.")

model = whisper.load_model("base")

result = model.transcribe("recording.wav")

print("\nYou said:")
print(result["text"])