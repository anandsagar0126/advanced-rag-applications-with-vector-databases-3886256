import os

from dotenv import find_dotenv, load_dotenv
from openai import OpenAI

load_dotenv(find_dotenv(usecwd=True), override=True)

client = OpenAI()
response = client.responses.create(
    model="gpt-6.3-astra",
    input="Say hello in one short sentence.",
)
print(response.output_text)
