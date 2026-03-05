from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
import os

OLLAMA_HOST = "http://localhost:11434"
QUEN_CHAT_MODEL = "qwen3.5:9b"
BGE_EMBEDDING_MODEL = "bge-m3"
SEED = 0
DEFAULT_THINK = True
GEMINI_CHAT_MODEL = "gemini-2.0-flash"

def get_chat_model(temperature = 0,think = DEFAULT_THINK,num_ctx = 4096):
    return ChatOllama(model=QUEN_CHAT_MODEL, temperature=temperature, base_url=OLLAMA_HOST, seed=SEED, extra_body={"think": think}, num_ctx=num_ctx)
    # return ChatGoogleGenerativeAI(
    #     model=GEMINI_CHAT_MODEL,
    #     temperature=temperature,
    #     google_api_key=os.getenv("GEMINI_API_KEY"),
    # )

def get_embedding_model():
    return OllamaEmbeddings(model=BGE_EMBEDDING_MODEL, base_url=OLLAMA_HOST)