import json
import time
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from .agent import OllamaAgent, AgentRouter

app = FastAPI()
llm = OllamaAgent()
router = AgentRouter(llm)

@app.get("/")
def root():
    return {"message": "Agent API with Ollama Routing"}

class UserInput(BaseModel):
    prompt: str

# def event_stream(user_prompt:str):
#     messages = [
#         "Processing your request...\n",
#         "Thinking...\n",
#         "Almost done...\n",
#     ]
#     for msg in messages:
#         yield msg
#         time.sleep(4)
#
#     final_result = router.route(user_prompt)
#     yield f"{final_result}\n"

def event_stream(user_prompt: str):
    yield "Processing your request...\n"
    yield "Thinking...\n"

    try:
        for chunk in llm.call_llm(user_prompt):
            yield chunk
    except Exception as e:
        yield f"Error during streaming: {e}\n"

    yield "\nDone.\n"


@app.post("/agent")
async def run_agent(user_input: UserInput):
    return StreamingResponse(event_stream(user_input.prompt), media_type="text/plain")
