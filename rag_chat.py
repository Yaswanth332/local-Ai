from pypdf import PdfReader
from ollama import chat

pdf = PdfReader("data/documents/sample.pdf")

context = ""

for page in pdf.pages:
    context += page.extract_text()

while True:
    question = input("Question: ")

    if question.lower() == "exit":
        break

    prompt = f"""
    Use the following document:

    {context[:10000]}

    Question:
    {question}
    """

    response = chat(
        model="qwen3:8b",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    print("\nAnswer:")
    print(response["message"]["content"])