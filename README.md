__User Interaction Layer (API/CLI/UI)__ — Interface for input/output.
__Codebase Loader__ — Loads and normalizes user code files.
__Code Chunker__ — Splits code into meaningful semantic chunks.
__Indexer__ — Processes chunks and prepares them for efficient retrieval.
__Retriever__ — Retrieves relevant code chunks based on a query.
__Agent Reasoner__ — Interprets queries, creates a plan, chooses retrieval or reasoning steps.
__Refactoring Engine__ — Generates refactoring suggestions or improved versions of the code.
__Output Structurer__ — Formats the results into a structured response.

__Final Agent Loop (Realistic)__

PLAN

    Interpret the user query to understand intent and the type of refactoring required.
    Decide whether retrieval is needed and select the appropriate tool(s) with justification.
    Generate a step-by-step plan describing how to achieve the user’s goal, including the code transformations that need to be applied.

ACT

    Execute the selected tool calls (retriever, refactoring engine) in the order specified by the plan.
    Collect and return results (retrieved code chunks, refactoring suggestions) back to the agent.
    Handle iterative tool use if the plan demands multiple retrieval or refinement cycles.

ANSWER

    Synthesize retrieved context + reasoning to produce a refined final answer with actionable refactoring suggestions.
    Convert the synthesis into the required structured output format (Pydantic schema).
    Include references to relevant code chunks and justify each suggestion.


Pydantic Schema

class CodeLocation:
    file: str
    function: str | None
    start_line: int
    end_line: int
Description: describes the location of the modified code on the codebase

class RefactoringSuggestion:
    transformation_type: str 
    explanation: str  
    original_code: str 
    improved_code: str 
    location: CodeLocation 

Description: represents one refactoring action performed with orginal and improved version along with their locations and explanations

class FinalOutput:
    suggestions: list[RefactoringSuggestion]
    summary: str 
Description: final structured output containing all computed refactoring suggestions

Chunking strategy:

1. Chunking by function/class with comments/docstrings preserve decorators and type annotations
2. Token-based splitting for large chunks, use a sliding window or overlap of ~20–30%” to maintain semantic continuity.
3. Storing metadata (including call relationships, import dependencies)
4. Global context chunk (global constants, environment config, import structure, shared variables)
5. optional directory-level chunk summarizing the folder structure

RAG Pipeline
1. Load all source code files and filter by allowed extensions.
2. Parse each file’s AST to extract functions, classes, and global blocks.
3. Convert each block into a semantic chunk with metadata (file, function/class name, lines, calls, etc.).
4. Normalize and embed each chunk into vector representation.
5. Store embeddings + raw chunk text + metadata into the vector DB.
6. On agent request, retrieve top-k relevant chunks based on semantic similarity.
7. Deduplicate, sort by relevance, and send the cleaned chunk set to the refactoring engine.
This is professional-grade.

Chunk Splitting Rules

If a function/class chunk exceeds 512 tokens, split it.
Splitting uses fixed token windows with ~20–30% overlap.
All smaller chunks remain intact.
Each sub-chunk:
inherits the original symbol
sets is_split = True
sets split_id = 1, 2, 3…
All chunks (split or not) preserve original line numbers.
Metadata stays attached so retrieval still works coherently.

Pseudocodes:

function ast_parse(file):
    parse tree
    create empty list

    collect all semantic nodes (functions, async functions, classes)

    for each function, async function:
        extract chunk
        split if needed
        add CodeChunk

    for each class:
        create class header chunk
        include only header, docstrings, and method declerations
        for each method:
            extract method chunk
            split if needed
            add CodeChunk

    compute module-level chunk
    split if needed
    add CodeChunk

    return list

SUPPORTED FILES : allowed_extensions = ['.py','.yaml','.md','.txt','.yml','.json','.csv']

todo : normalise chunks (done kinda)


indexing pipeline
CodeFile → ast_parse() → list[CodeChunk]
        → for each chunk:
              embedding = embed(chunk.chunk_text)
              store(embedding, metadata)


Retrieval Pipeline
query
 ↓
retrieve_chunks()
 ↓
chunks_to_content()
 ↓
attach_class_headers()
 ↓
rank + dedupe + budget limit
 ↓
format_for_llm()
 ↓
send to LLM 🔥
