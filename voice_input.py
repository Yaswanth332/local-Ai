import sounddevice as sd
import soundfile as sf

def record_audio(filename="recording.wav", duration=7):

    print("🎤 Listening...")

    audio = sd.rec(
        int(duration * 16000),
        samplerate=16000,
        channels=1
    )

    sd.wait()

    sf.write(
        filename,
        audio,
        16000
    )

    print("Audio saved.")

    return filename
