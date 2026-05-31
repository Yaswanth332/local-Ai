import os
import webbrowser


def execute_command(text):

    text = text.lower()

    if "chrome" in text:
        os.system("start chrome")
        return "Opening Chrome"

    elif "vscode" in text or "visual studio code" in text:
        os.system("code")
        return "Opening VS Code"

    elif "downloads" in text:
        os.startfile(r"C:\Users\HP\Downloads")
        return "Opening Downloads"

    elif "documents" in text:
        os.startfile(r"C:\Users\HP\Documents")
        return "Opening Documents"

    elif "youtube" in text:

        query = text.replace("search youtube for", "").strip()

        url = (
            "https://www.youtube.com/results?search_query="
            + query.replace(" ", "+")
        )

        webbrowser.open(url)

        return f"Searching YouTube for {query}"

    return None
