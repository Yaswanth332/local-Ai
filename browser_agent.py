import threading
from urllib.parse import quote_plus
from playwright.sync_api import sync_playwright

# Single persistent browser instance
_browser = None
_playwright = None
_lock = threading.Lock()


def get_browser():
    """Get or create a persistent browser instance."""
    global _browser, _playwright

    with _lock:
        if _browser is None or not _browser.is_connected():
            if _playwright is None:
                _playwright = sync_playwright().start()
            _browser = _playwright.chromium.launch(
                headless=False,
                args=["--start-maximized"]
            )
        return _browser


def open_url(url: str):
    """Open a URL in a new browser tab."""
    browser = get_browser()
    page = browser.new_page()
    page.goto(url)
    return page


def close_browser():
    """Cleanly shut down the browser."""
    global _browser, _playwright
    with _lock:
        if _browser:
            _browser.close()
            _browser = None
        if _playwright:
            _playwright.stop()
            _playwright = None


# ------------------------------------------------------------------
# Intent parser — maps natural language to a browser action
# ------------------------------------------------------------------

SITE_MAP = {
    "gmail":      "https://mail.google.com",
    "youtube":    "https://youtube.com",
    "linkedin":   "https://linkedin.com",
    "github":     "https://github.com",
    "twitter":    "https://twitter.com",
    "x":          "https://x.com",
    "instagram":  "https://instagram.com",
    "whatsapp":   "https://web.whatsapp.com",
    "maps":       "https://maps.google.com",
    "google":     "https://google.com",
    "reddit":     "https://reddit.com",
    "stackoverflow": "https://stackoverflow.com",
    "chatgpt":    "https://chat.openai.com",
    "claude":     "https://claude.ai",
    "notion":     "https://notion.so",
    "figma":      "https://figma.com",
}


def handle_browser_command(text: str) -> str | None:
    """
    Parse a natural-language command and execute the right browser action.
    Returns a human-readable result string, or None if not a browser command.
    """
    lower = text.lower().strip()

    # --- Search YouTube ---
    if "search youtube" in lower or "youtube search" in lower or ("youtube" in lower and "search" in lower):
        query = _extract_query(lower, ["search youtube for", "youtube search for", "search on youtube for",
                                       "search youtube", "on youtube for", "on youtube"])
        if query:
            url = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
            open_url(url)
            return f"Searching YouTube for: {query}"

    # --- Search Google ---
    if "search google" in lower or "google search" in lower or ("search" in lower and "google" in lower):
        query = _extract_query(lower, ["search google for", "google search for", "search on google for",
                                       "search google", "google for"])
        if query:
            url = f"https://www.google.com/search?q={quote_plus(query)}"
            open_url(url)
            return f"Searching Google for: {query}"

    # --- Generic web search ---
    if lower.startswith("search for ") or lower.startswith("search "):
        query = _extract_query(lower, ["search for", "search"])
        if query:
            url = f"https://www.google.com/search?q={quote_plus(query)}"
            open_url(url)
            return f"Searching Google for: {query}"

    # --- Open a named site ---
    for keyword, url in SITE_MAP.items():
        if f"open {keyword}" in lower or f"go to {keyword}" in lower or lower.strip() == keyword:
            open_url(url)
            return f"Opening {keyword.capitalize()}"

    # --- Open a raw URL ---
    if "open https://" in lower or "open http://" in lower:
        for word in lower.split():
            if word.startswith("http"):
                open_url(word)
                return f"Opening {word}"

    # --- close browser ---
    if "close browser" in lower or "close chrome" in lower:
        close_browser()
        return "Browser closed"

    return None  # not a browser command


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _extract_query(text: str, prefixes: list[str]) -> str:
    """Strip the longest matching prefix and return the remainder as the query."""
    for prefix in sorted(prefixes, key=len, reverse=True):
        if prefix in text:
            query = text.split(prefix, 1)[-1].strip(" .,?!")
            if query:
                return query
    return ""
