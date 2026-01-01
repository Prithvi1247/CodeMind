from fastapi import FastAPI # type: ignore
from pydantic import BaseModel # type: ignore
import uvicorn # type: ignore
from tools.retrieval import chunks_to_content, retrieve_chunks, attach_class_headers, llm_response, context_structure

app = FastAPI()

class Query(BaseModel):
    question: str

@app.post("/ask")
def ask_code_assistant(req: Query):
    results = retrieve_chunks(req.question, k=6)
    context = context_structure(results)
    
    
    answer = llm_response(req.question, context)

    return {
        "answer": answer,
        "context": context
    }

if __name__ == "__main__":
    uvicorn.run(app,  port=8000)
