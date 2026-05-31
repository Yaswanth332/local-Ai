import json
import os
from uuid import uuid4

MEMORY_DIR = "memory"
PROFILE_FILE = os.path.join(MEMORY_DIR, "profile.json")
HISTORY_FILE = os.path.join(MEMORY_DIR, "history.json")
FACTS_FILE = os.path.join(MEMORY_DIR, "facts.json")
CHROMA_DIR = os.path.join(MEMORY_DIR, "chroma_memory")
MEMORY_FILE = os.path.join(MEMORY_DIR, "memory.json")

IMPORTANT_PATTERNS = [
    "my name is",
    "i study",
    "i work as",
    "my goal is",
    "i want to",
    "i like",
    "i prefer",
    "remember that"
]

_embedding_model = None
_semantic_store = None


def ensure_memory_dir():
    os.makedirs(MEMORY_DIR, exist_ok=True)
    os.makedirs(CHROMA_DIR, exist_ok=True)


def load_json(path, default):
    ensure_memory_dir()
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return default


def save_json(path, data):
    ensure_memory_dir()
    with open(path, "w") as f:
        json.dump(data, f, indent=4)


def load_memory():
    default_memory = {
        "user_profile": {},
        "preferences": {},
        "important_facts": [],
        "tasks": {}
    }
    return load_json(MEMORY_FILE, default_memory)


def save_memory(memory):
    save_json(MEMORY_FILE, memory)


def load_profile():
    return load_json(PROFILE_FILE, {})


def save_profile(profile):
    save_json(PROFILE_FILE, profile)


def load_history():
    return load_json(HISTORY_FILE, [])


def save_history(history):
    save_json(HISTORY_FILE, history)


def add_history(user, assistant):
    history = load_history()
    history.append({"user": user, "assistant": assistant})
    save_history(history)


def load_facts():
    return load_json(FACTS_FILE, [])


def save_facts(facts):
    save_json(FACTS_FILE, facts)


def fact_is_important(text):
    lower_text = text.lower()
    return any(pattern in lower_text for pattern in IMPORTANT_PATTERNS)


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        _embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return _embedding_model


def get_semantic_store():
    global _semantic_store
    if _semantic_store is not None:
        return _semantic_store

    from langchain_community.vectorstores import Chroma

    ensure_memory_dir()
    _semantic_store = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=get_embedding_model()
    )
    return _semantic_store


def add_semantic_fact(fact):
    try:
        store = get_semantic_store()
        if store is None:
            return

        store.add_texts(
            [fact],
            metadatas=[{"source": "memory_fact"}],
            ids=[str(uuid4())]
        )
        if hasattr(store, "persist"):
            store.persist()
    except Exception:
        pass


def add_fact(fact):
    if not fact_is_important(fact):
        return False

    facts = load_facts()
    if fact in facts:
        return False

    facts.append(fact)
    save_facts(facts)
    add_semantic_fact(fact)
    return True


def search_memory(query):
    results = []
    profile = load_profile()
    for key, value in profile.items():
        if query.lower() in str(value).lower():
            results.append(f"{key}: {value}")

    for fact in load_facts():
        if query.lower() in fact.lower():
            results.append(fact)

    return results


def semantic_search(query, k=5):
    try:
        store = get_semantic_store()
        if not load_facts():
            return []
        return store.similarity_search(query, k=k)
    except Exception:
        return []


def memory_stats():
    profile = load_profile()
    facts = load_facts()
    history = load_history()
    return {
        "profile_entries": len(profile),
        "facts": len(facts),
        "history_messages": len(history)
    }
