import os
from langchain_huggingface import HuggingFaceEmbeddings # type: ignore
from qdrant_client import QdrantClient  # type: ignore
from qdrant_client.models import Distance, VectorParams # type: ignore

from langchain_qdrant import QdrantVectorStore # type: ignore
from langchain_core.documents import Document # type: ignore
from openai import OpenAI # type: ignore
from dotenv import load_dotenv # type: ignore
load_dotenv()

def retrieve_chunks(query:str, k:int) -> list[Document]:
    search_Results= vector_db.similarity_search(query=query, k = k)
    return search_Results

# returns a combined version of a split function
def symbol_chunks(chunks:list[Document], symbol:str)-> list[Document]:

    func = []
    for chunk in chunks:
        if chunk.metadata['symbol'] == symbol:
            func.append(chunk)
    # sort func by split id
    if func[0].metadata['is_split']:
        func = sorted(func, key=lambda part: part.metadata['split_id'])

    return func
# returns a document list to a final string
def documentlist_to_codestr(chunks:list[Document])->str:
    content = []
    for chunk in chunks:
        content.append(chunk.page_content+"\n")
    
    return "".join(content)

def build_object(chunk: Document, parts: list[Document] | None = None) -> dict:
    if parts:
        return{
            'filename' : chunk.metadata['filename'],
            'chunk_type' : chunk.metadata['chunk_type'],
            'filepath' : chunk.metadata['filepath'],
            "symbol" : chunk.metadata['symbol'],
            'start_line' : chunk.metadata['start_line'],
            'end_line' : chunk.metadata['end_line'],
            'language' : chunk.metadata['language'],
            'code' : documentlist_to_codestr(parts)
        }
    else:
        return{
            'chunk_type' : chunk.metadata['chunk_type'],
            'filename' : chunk.metadata['filename'],
            'filepath' : chunk.metadata['filepath'],
            "symbol" : chunk.metadata['symbol'],
            'start_line' : chunk.metadata['start_line'],
            'end_line' : chunk.metadata['end_line'],
            'language' : chunk.metadata['language'],
            'code' : chunk.page_content
        }

def chunks_to_content(code_chunks: list[Document]) -> list[dict]:
    net_content=[]
    processed = set()
    
    for chunk in code_chunks:
        if chunk.metadata.get("is_split", False) and (chunk.metadata['symbol'] not in processed):
            parts = symbol_chunks(code_chunks, chunk.metadata["symbol"])
            object_ = build_object(chunk, parts)
            net_content.append(object_) 
            processed.add(chunk.metadata['symbol'])

        elif not chunk.metadata.get("is_split", False):
            object_= build_object(chunk)
            net_content.append(object_)
            processed.add(chunk.metadata['symbol'])

    return net_content

def attach_class_headers(code_objs: list[dict])-> list[dict]:
        
    class_headers = []
    
    for obj in code_objs:
        if obj['chunk_type'] == 'class_header':
            class_headers.append(obj)
    
    
    for method in code_objs:
        if method['chunk_type'] == 'class_method':
            class_name = method['symbol'].split('.')[0]
            # check in class headers for symbol
            got_header = False
            for class_obj in class_headers:
                if class_obj['symbol'] == class_name : 
                    method_content= method['code']
                    method['code'] = class_obj['code']+ '\n\n' +method_content
                    got_header = True
                    break
                        
                # force retrieve headers from db
            if not got_header:
                
                results = retrieve_chunks(class_name, k=3)
                results = chunks_to_content(results)
                for class_obj in results : 
                    if class_obj['symbol']== class_name:
                        method_content= method['code']
                        method['code'] = class_obj['code']+ '\n\n' +method_content
                        break
    
    return code_objs


def score(chunk:dict):
    return PRIORITY.get(chunk['chunk_type'], 10)

def fit_budget(objs: list[dict], max_tokens:int = 2500) -> list[dict]:
    final = [] 
    used = 0
    
    for c in objs:
        t = len(c['code'].split())
        if used + t > max_tokens:
            break
        final.append(c)
        used += t
    
    return final

# return{
#             'chunk_type' : chunk.metadata['chunk_type'],
#             'filename' : chunk.metadata['filename'],
#             'filepath' : chunk.metadata['filepath'],
#             "symbol" : chunk.metadata['symbol'],
#             'start_line' : chunk.metadata['start_line'],
#             'end_line' : chunk.metadata['end_line'],
#             'language' : chunk.metadata['language'],
#             'code' : documentlist_to_codestr(parts)
#         }

def format_content(objs:list[dict]) ->str:
    final = []

    for obj in objs : 
        final.append(
            f'''
                filename : {obj['filename']}\n
                filepath : {obj['filepath']}\n
                symbol : {obj['symbol']}\n
                start_line: {obj['start_line']}\t end_line: {obj['end_line']}\n
                language : {obj['language']}\n\n
                {obj['code']}
            '''
        )
    return '\n\n -------- \n\n'.join(final)

def llm_response(user_query:str, context:str)->str:
    
    SYSTEM_PROMPT = f"""
        You are a highly reliable codebase assistant.

        Here are the most relevant code chunks from the repository:

        {context}

        When answering:
        - USE the code above
        - Be precise and grounded in this code
        - If code is missing, say so
        - If you improve code, return COMPLETE updated snippet
        """
        
    response = client_llm.chat.completions.create(
        model="gemini-2.5-flash",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query}
        ],
        temperature = 0.2
    )

    return f"{response.choices[0].message.content}"

def context_structure(results:list[Document])->str:

    content = chunks_to_content(results)
    print("Converted payload to string ✅")

    final_content = attach_class_headers(content)
    print("Attached headers to class methods ✅")

    final_content = sorted(final_content, key= score, reverse=True)
    print("Sorted the content ✅")

    final_content = fit_budget(final_content)
    print("Content in right size ✅")

    final_string = format_content(final_content)
    print("Content Formated ✅")
    return final_string


google_api_key = os.getenv("GOOGLE_API_KEY")
client_llm = OpenAI(
        api_key=google_api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )

QDRANT_URL= "http://localhost:6333"
COLLECTION_NAME = "codebase_chunks"

embed_model = HuggingFaceEmbeddings(
    model_name="nomic-ai/nomic-embed-text-v1.5",
    model_kwargs={"trust_remote_code": True}
)
client = QdrantClient("http://localhost:6333")


vector_db = QdrantVectorStore.from_existing_collection(
    collection_name=COLLECTION_NAME,
    url='http://localhost:6333',
    embedding=embed_model
    )

continue_loop = True

PRIORITY = {
 "class_method": 100,
 "function": 90,
 "class_header": 80,
 "async_function": 80,
 "module": 50
}
print("client.count(COLLECTION_NAME)\t "+str(client.count(COLLECTION_NAME)))
# while(continue_loop):
#     user_query = input("👉🏼")
#     if user_query.lower() == 'end':
#         break
#     results = retrieve_chunks(user_query, k=5)
#     print("Payload retrieval done ✅ ")
    


#     content = chunks_to_content(results)
#     print("Converted payload to string ✅")

#     final_content = attach_class_headers(content)
#     print("Attached headers to class methods ✅")

#     final_content = sorted(final_content, key= score, reverse=True)
#     print("Sorted the content ✅")

#     final_content = fit_budget(final_content)
#     print("Content in right size ✅")

#     final_string = format_content(final_content)
#     print("Content Formated ✅")
#     response = llm_response(user_query=user_query, context=final_string)
#     print(response)







