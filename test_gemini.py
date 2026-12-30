
import os
from dotenv import load_dotenv
from google import genai

def main():
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

    client = genai.Client(api_key=api_key)

    print("Sending test request to Gemini...")

    response = client.models.generate_content(
        model=model,
        contents="Say hello in one sentence."
    )

    print("Gemini response:")
    print(response.text)


if __name__ == "__main__":
    main()
