import json
import re
import requests
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_community.llms import Ollama
from langchain.schema import Document
from langchain.chains.qa_with_sources import load_qa_with_sources_chain


class OllamaAgent:
    def __init__(self, model="mistral"):
        self.model = model
        self.api_url = "http://localhost:11434/api/generate"

    def call_llm(self, prompt: str):
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": True
        }
        try:
            response = requests.post(self.api_url, json=payload, stream=True)
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    data = json.loads(line.decode("utf-8"))
                    yield data.get("response", "")
        except Exception as e:
            yield f"Error contacting Ollama: {e}"


class MathAgent:
    def handle(self, query: str) -> str:
        try:
            expression = re.findall(r"[0-9\+\-\*\/\.\(\) ]+", query)
            expression = "".join(expression).strip()

            if not expression:
                return "No valid math expression found."

            result = eval(expression, {"__builtins__": {}})
            return f"The result of {expression} is {result}"
        except Exception as e:
            return f"Could not calculate. Error: {e}"


class WeatherAgent:
    def handle(self, query: str) -> str:
        words = query.split()
        city = words[-1] if words else "your city"
        return f"The weather in {city} is sunny, 28°C."


class RagAgent:
    def __init__(self, model="mistral"):
        raw_texts = [
            "The Eiffel Tower is located in Paris, France. It was constructed in 1889 and is one of the most famous monuments in the world.",
            "Python is a high-level programming language that emphasizes readability and simplicity. It is widely used in AI, data science, and web development.",
            "FastAPI is a modern, fast web framework for building APIs with Python 3.7+ based on standard Python type hints.",
            "FAISS is a library developed by Facebook AI Research for efficient similarity search and clustering of dense vectors."
        ]

        #curl -X POST http://localhost:8000/agent -H "Content-Type: application/json" -d "{\"prompt\": \"What is FastAPI used for?\"}"


        docs = [Document(page_content=text) for text in raw_texts]
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(docs)
        embeddings = OllamaEmbeddings(model=model)
        index = FAISS.from_documents(chunks, embeddings)
        retriever = index.as_retriever(search_type="similarity", search_kwargs={"k": 3})

        template = """You are an expert assistant. Use ONLY the Context passages below to answer.

Context:
{context}

Question: {question}

- If no relevant info, reply: "No answer in source."
- Keep answer <= 100 words.
"""
        prompt = PromptTemplate(input_variables=["context", "question"], template=template) # type: ignore

        llm = Ollama(model=model)
        self.qa = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt}
        )

    def handle(self, query: str) -> str:
        result = self.qa({"query": query})
        answer = result["result"]
        sources = "\n".join(
            f"- {d.page_content[:120]}..."
            for d in result["source_documents"]
        )
        return f"Answer: {answer}\n\nSources:\n{sources}"


class AgentRouter:
    def __init__(self, llm: OllamaAgent):
        self.llm = llm
        self.math_agent = MathAgent()
        self.weather_agent = WeatherAgent()
        self.rag_agent = RagAgent(model="mistral")

    def route(self, user_prompt: str) -> str:
        """Very simple routing logic"""
        if "calculate" in user_prompt or any(op in user_prompt for op in ["+", "-", "*", "/"]):
            return self.math_agent.handle(user_prompt)
        elif "weather" in user_prompt.lower():
            return self.weather_agent.handle(user_prompt)
        elif "paper" in user_prompt.lower() or "document" in user_prompt.lower() or "eiffel" in user_prompt.lower() or "python" in user_prompt.lower():
            return self.rag_agent.handle(user_prompt)
        else:
            decision_raw = self.llm.call_llm(user_prompt).strip() # type: ignore
            return f"Final LLM Response: {decision_raw}"
