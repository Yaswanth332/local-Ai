# test_semantic_memory.py
# Run: python test_semantic_memory.py

from semantic_memory import add_memory, search_memories, memory_count

print("Adding memories...")
add_memory("I want to build an AI startup", tags=["goal"])
add_memory("I am learning Python and machine learning", tags=["learning"])
add_memory("My name is Yaswanth", tags=["profile"])
add_memory("I study computer science", tags=["education"])

print(f"Total memories: {memory_count()}")

print("\nSearching for 'entrepreneur'...")
results = search_memories("how do I become an entrepreneur", k=3)
for r in results:
    print(f"  [{r['score']:.2f}] {r['text']}")

print("\nSearching for 'coding skills'...")
results = search_memories("what programming skills do I have", k=3)
for r in results:
    print(f"  [{r['score']:.2f}] {r['text']}")

print("\nDone.")
