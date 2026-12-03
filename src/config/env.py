import os                                              # Allows program to interact with the Operating System

from dotenv import load_dotenv                        # Imports load_dotenv


def load_environment() -> None:                         # Returns nothing
    load_dotenv()                                       # Reads .env file and loads into system variables in OS as key-value pairs

    # .getenv reads from those system variables
    hf_token = os.getenv("HF_TOKEN")                            
    hub_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    gemini_token = os.getenv("GEMINI_API_KEY")
    google_token = os.getenv("GOOGLE_API_KEY")

    if hf_token and not hub_token:
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token
    elif hub_token and not hf_token:
        os.environ["HF_TOKEN"] = hub_token

    if gemini_token and not google_token:
        os.environ["GOOGLE_API_KEY"] = gemini_token
    elif google_token and not gemini_token:
        os.environ["GEMINI_API_KEY"] = google_token
