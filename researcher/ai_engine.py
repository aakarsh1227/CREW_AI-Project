import os
import cohere
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- 1. CONFIGURATION ---
load_dotenv() # This looks for the .env file and loads the variables

# Now read them from the environment instead of hardcoding
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")

os.environ["HUGGINGFACEHUB_API_TOKEN"] = HF_TOKEN
CHROMA_PATH = "chroma_db"

co = cohere.Client(COHERE_API_KEY)
embed_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# LLM Setup: Using Llama-3.2 which is natively recognized as a 'chat' model by the router
custom_llm = LLM(
    model="huggingface/meta-llama/Llama-3.2-1B-Instruct",
    api_key=HF_TOKEN,
    temperature=0.1,
    max_tokens=512,
    # Crucial: Use the v1 suffix which tells LiteLLM to use Chat-compatible mode
    base_url="https://router.huggingface.co/v1" 
)

# --- 2. DOCUMENT INGESTION ---
def ingest_document(file_path):
    if not os.path.exists(file_path):
        return "Error: File not found."
    try:
        loader = PyPDFLoader(file_path)
        pages = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = text_splitter.split_documents(pages)
        
        # Fresh initialization
        Chroma.from_documents(
            documents=chunks, 
            embedding=embed_model, 
            persist_directory=CHROMA_PATH
        )
        return "Success: Document Indexed!"
    except Exception as e:
        return f"Error: {str(e)}"

# --- 3. RETRIEVAL & RERANKING ---
def get_relevant_context(query):
    if not os.path.exists(CHROMA_PATH):
        return ["No database found. Upload first."]

    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embed_model)
    docs = db.similarity_search(query, k=10)
    
    if not docs:
        return ["No results."]
    
    doc_texts = [d.page_content for d in docs]
    
    rerank_results = co.rerank(
        model="rerank-english-v3.0",
        query=query,
        documents=doc_texts,
        top_n=3
    )
    return [doc_texts[result.index] for result in rerank_results.results]

# --- 4. AGENTIC EXECUTION ---
def run_ai_crew(user_query, context_chunks):
    context_text = "\n\n".join(context_chunks)

    # Simple, high-performance agent
    researcher = Agent(
        role='Expert Researcher',
        goal=f'Summarize: {user_query}',
        backstory='You provide facts based ONLY on the provided text.',
        llm=custom_llm,
        verbose=True
    )

    task1 = Task(
        description=f"Context: {context_text}\n\nUser Question: {user_query}",
        agent=researcher,
        expected_output="A bulleted list of facts from the text."
    )

    my_crew = Crew(agents=[researcher], tasks=[task1])
    response = my_crew.kickoff()
    return str(response)