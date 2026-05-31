import time

from voice_input import record_audio
from speech_to_text import transcribe_audio
from text_to_speech import speak
from actions import execute_command
from langchain_ollama import ChatOllama
from memory import (
    load_profile,
    save_profile,
    add_history,
    add_fact,
    search_memory,
    semantic_search,
    memory_stats
)

profile = load_profile()

llm = ChatOllama(
    model="qwen3:8b"
)

while True:

    audio = record_audio()

    text = transcribe_audio(audio).strip()

    if len(text) < 3:
        print("No speech detected.")
        continue

    print("You:", text)

    text_lower = text.lower()

    if "my name is" in text_lower:
        name = text.split("is", 1)[-1].strip()
        profile["name"] = name
        save_profile(profile)
        add_fact(f"User name is {name}")
        response = f"Nice to meet you {name}. I will remember your name."
        add_history(text, response)
        print("AI:", response)
        speak(response)
        continue

    if "my college is" in text_lower:
        college = text.split("is", 1)[-1].strip()
        profile["college"] = college
        save_profile(profile)
        add_fact(f"User college is {college}")
        response = f"Got it. I will remember that your college is {college}."
        add_history(text, response)
        print("AI:", response)
        speak(response)
        continue

    if "my goal is" in text_lower:
        goal = text.split("is", 1)[-1].strip()
        profile["goal"] = goal
        save_profile(profile)
        add_fact(f"User goal is {goal}")
        response = f"I will remember that your goal is to become {goal}."
        add_history(text, response)
        print("AI:", response)
        speak(response)
        continue

    if "my favorite language is" in text_lower or "i like" in text_lower:
        favorite_language = text.split("is", 1)[-1].strip() if "my favorite language is" in text_lower else text.split("like", 1)[-1].strip()
        profile["favorite_language"] = favorite_language
        save_profile(profile)
        add_fact(f"User likes {favorite_language}")
        response = f"Nice. I will remember that your favorite language is {favorite_language}."
        add_history(text, response)
        print("AI:", response)
        speak(response)
        continue

    if "how much do you remember" in text_lower:
        stats = memory_stats()
        response = (
            f"I remember {stats['profile_entries']} profile entries, "
            f"{stats['facts']} facts, and {stats['history_messages']} history messages."
        )
        add_history(text, response)
        print("AI:", response)
        speak(response)
        continue

    if "what is my name" in text_lower:
        if "name" in profile:
            response = f"Your name is {profile['name']}"
        else:
            response = "I don't know your name yet."
        add_history(text, response)
        print("AI:", response)
        speak(response)
        continue

    if "what is my college" in text_lower or "where do i go to college" in text_lower:
        if "college" in profile:
            response = f"Your college is {profile['college']}"
        else:
            response = "I don't know your college yet."
        add_history(text, response)
        print("AI:", response)
        speak(response)
        continue

    if "what is my goal" in text_lower or "what is my career goal" in text_lower:
        if "goal" in profile:
            response = f"Your goal is {profile['goal']}"
        else:
            response = "I don't know your goal yet."
        add_history(text, response)
        print("AI:", response)
        speak(response)
        continue

    if "what is my favorite language" in text_lower or "what is my favorite programming language" in text_lower:
        if "favorite_language" in profile:
            response = f"Your favorite language is {profile['favorite_language']}"
        else:
            response = "I don't know your favorite language yet."
        add_history(text, response)
        print("AI:", response)
        speak(response)
        continue

    action_result = execute_command(text)

    if action_result:
        print(action_result)
        speak(action_result)
        continue

    if "exit" in text_lower:
        break

    profile_text = "\n".join(
        [f"{key}: {value}" for key, value in profile.items()]
    ) or "None"

    relevant_memories = search_memory(text)
    semantic_docs = semantic_search(text, k=5)
    semantic_context = "\n".join([doc.page_content for doc in semantic_docs])

    combined_memories = "\n".join(relevant_memories + ([semantic_context] if semantic_context else [])) or "None"

    response = llm.invoke(
        f"""
You are a helpful voice assistant.

User Profile:
{profile_text}

Relevant Memories:
{combined_memories}

Document Context:
None

Question:
{text}
"""
    ).content

    print("AI:", response)

    short_response = response.split("\n")[0]
    print("TTS:", short_response)
    speak(short_response)
    add_history(text, response)
    time.sleep(1)
