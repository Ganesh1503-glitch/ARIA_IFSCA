import os
import shutil
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# --- CONFIGURATION ---
# Using your specific source path
SOURCE_DIR = "C:\\ifsca-clone\\IFSCA_clone\\www.ifsca.gov.in\\Document"
# Using your persist directory
PERSIST_DIR = "./ifsca_vector_db"

def build_enhanced_vector_store():
    # 1. CLEAN START (Safety First)
    # If you change the embedding model, old data MUST be deleted or search will fail.
    if os.path.exists(PERSIST_DIR):
        print(f"--- Cleaning up old database at {PERSIST_DIR} ---")
        shutil.rmtree(PERSIST_DIR)

    # 2. VERIFY SOURCE
    if not os.path.exists(SOURCE_DIR):
        print(f"ERROR: The path {SOURCE_DIR} does not exist.")
        return

    # 3. LOAD PDFs
    print(f"--- Step 1: Loading PDFs from {SOURCE_DIR} ---")
    loader = PyPDFDirectoryLoader(SOURCE_DIR)
    documents = loader.load()
    
    if not documents:
        print("No documents found in the folder.")
        return
    print(f"Successfully loaded {len(documents)} pages.")

    # 4. SMART RECURSIVE CHUNKING
    # 800/150 is the "sweet spot" for legal/financial documents
    print("--- Step 2: Splitting text into context-aware chunks ---")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, 
        chunk_overlap=150,
        add_start_index=True # Helps trace exactly where text came from
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} text segments.")

    # 5. HIGH-FIDELITY EMBEDDINGS (BGE-Large)
    # This is significantly more accurate than MiniLM for technical terms
    print("--- Step 3: Generating BGE-Large Embeddings (Enterprise Grade) ---")
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-large-en-v1.5",
        model_kwargs={'device': 'cpu'} # Change to 'cuda' if you have an NVIDIA GPU
    )
    
    # 6. INITIALIZE CHROMA
    print(f"--- Step 4: Building Vector Store in '{PERSIST_DIR}' ---")
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR
    )
    
    print(f"--- SUCCESS: Vector Database is Ready! ---")

    # 7. ENHANCED VERIFICATION
    print("\n--- Verifying Database (Precision Test) ---")
    test_query = "What is the capital requirement?"
    docs = vector_db.similarity_search(test_query, k=2)
    
    if docs:
        for i, doc in enumerate(docs):
            source = doc.metadata.get('source', 'Unknown')
            print(f"Match {i+1} found in: {os.path.basename(source)}")
            print(f"Snippet: {doc.page_content[:150]}...")
    else:
        print("Search returned no results. Check PDF text extraction.")

if __name__ == "__main__":
    build_enhanced_vector_store()