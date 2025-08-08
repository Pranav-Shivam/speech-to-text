import ollama
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from loguru import logger
import sys
MODEL_NAME = "phi3:instruct"
# Configure Loguru logger
logger.remove()  # Remove default handler
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    level="INFO",
    colorize=True
)
logger.add(
    "logs/app.log",
    rotation="10 MB",
    retention="7 days",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
    level="DEBUG"
)

class OllamaConnector:
    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self.client = ollama.Client()
        logger.info(f"Initialized OllamaConnector with model: {model_name}")

    def make_ollama_call(self, prompt: str, temperature: float = 0.3, max_tokens: int = 512) -> str:
        logger.info(f"Making Ollama call with model: {self.model_name}, temperature: {temperature}, max_tokens: {max_tokens}")
        logger.debug(f"Prompt: {prompt}")
        
        try:
            response = self.client.chat(
                model=self.model_name,
                messages=[{'role': 'system', 'content': prompt}],
                options={
                    'temperature': temperature,
                    'max_tokens': max_tokens
                }
            )
            cleaned_text = response['message']['content'].strip()
            logger.info(f"Successfully received response from Ollama, length: {len(cleaned_text)}")
            logger.debug(f"Response: {cleaned_text}")
            return cleaned_text
        except Exception as e:
            logger.error(f"Error making Ollama call: {str(e)}")
            raise


app = FastAPI()


# Allow frontend to talk to backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all origins in dev
    allow_methods=["*"],
    allow_headers=["*"],
)

logger.info("FastAPI application initialized with CORS middleware")

# Initialize Ollama client
ollama_client = OllamaConnector(model_name=MODEL_NAME)

@app.post("/clean-text")
async def clean_text(request: Request):
    logger.info("Received clean-text request")
    
    try:
        data = await request.json()
        user_text = data.get("text", "")
        model = data.get("model", MODEL_NAME)
        temperature = data.get("temperature", 0.3)
        max_tokens = data.get("max_tokens", 512)
        user_prompt = data.get("prompt", "").strip()
        
        logger.info(f"Processing text with model: {model}, temperature: {temperature}, max_tokens: {max_tokens}, user_prompt: {user_prompt}")
        logger.debug(f"Input text: {user_text}")
        
        if not user_text.strip():
            logger.warning("Empty text received, returning empty response")
            return {"cleaned_text": ""}

        # Update the model if different from current
        if model != ollama_client.model_name:
            logger.info(f"Switching model from {ollama_client.model_name} to {model}")
            ollama_client.model_name = model

        if user_prompt:
            prompt = user_prompt.replace('{text}', user_text)
        else:
            prompt = f"""You are a proofreader. 
                Correct grammar, punctuation, and formatting in the text below.
                Do not change wording, meaning, or technical terms. 
                Only fix errors — no rephrasing, summarizing, or adding content.

                TEXT:
                {user_text}
            """

        cleaned = ollama_client.make_ollama_call(prompt, temperature, max_tokens)
        logger.info("Text cleaning completed successfully")
        
        return {"cleaned_text": cleaned}
        
    except Exception as e:
        logger.error(f"Error processing clean-text request: {str(e)}")
        raise

@app.get("/health")
async def health_check():
    logger.debug("Health check endpoint called")
    return {"status": "healthy"}

if __name__ == "__main__":
    logger.info("Starting FastAPI server on host: 0.0.0.0, port: 7005")
    uvicorn.run("main:app", host="0.0.0.0", port=7005, reload=True)