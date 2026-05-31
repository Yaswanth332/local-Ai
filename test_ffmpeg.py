import subprocess

result = subprocess.run(
    [r"C:\ffmpeg\bin\ffmpeg.exe", "-version"],
    capture_output=True,
    text=True
)

print(result.stdout[:300])