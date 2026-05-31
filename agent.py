import subprocess
import os

while True:

    command = input("Command: ").lower()

    if command == "exit":
        break

    elif "chrome" in command:
        subprocess.Popen(
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"
        )
        print("Chrome opened")

    elif "edge" in command:
        subprocess.Popen("msedge")
        print("Edge opened")

    elif "vscode" in command or "vs code" in command:
        subprocess.Popen("code")
        print("VS Code opened")

    elif "notepad" in command:
        subprocess.Popen("notepad")
        print("Notepad opened")

    elif "downloads" in command:
        os.startfile(
            os.path.join(
                os.environ["USERPROFILE"],
                "Downloads"
            )
        )
        print("Downloads opened")

    elif "documents" in command:
        os.startfile(
            os.path.join(
                os.environ["USERPROFILE"],
                "Documents"
            )
        )
        print("Documents opened")

    else:
        print("Unknown command")