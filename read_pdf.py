from pypdf import PdfReader

pdf = PdfReader("data/documents/sample.pdf")

text = ""

for page in pdf.pages:
    text += page.extract_text()

print(text[:2000])