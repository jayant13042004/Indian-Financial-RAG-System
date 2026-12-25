import sys
from google import genai

client = genai.Client()
# print("Models your key can use:")
# for m in client.models.list():
#     if "generateContent" in (getattr(m, "supported_actions", None) or ["generateContent"]):
#         print(" ", m.name)

model = sys.argv[1] if len(sys.argv) > 1 else "gemini-3.6-flash"
print("\nTesting:", model)
print(client.models.generate_content(model=model, contents="Say hi to me in coder way").text)