from voice_input import record_audio
from speech_to_text import transcribe_audio

audio = record_audio()

text = transcribe_audio(audio)

print(text)
