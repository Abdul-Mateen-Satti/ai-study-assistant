import os
from dotenv import load_dotenv

# This automatically finds the .env file and loads the variables into os.environ
load_dotenv()

# Fetch the variables
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")

# Fail fast if keys are missing (great for debugging)
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing from the .env file.")
if not HF_TOKEN:
    raise ValueError("HF_TOKEN is missing from the .env file.")