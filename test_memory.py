from memory import load_memory, save_memory

memory = load_memory()

memory["name"] = "Yaswanth"

save_memory(memory)

print(load_memory())
