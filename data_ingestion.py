import os
import shutil
from langchain_community.document_loaders import PyPDFLoader, UnstructuredWordDocumentLoader, UnstructuredExcelLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

# --- CONFIGURATION ---
# The specific path you provided
SOURCE_DIR = r"C:\Users\ganes\Downloads\ifsca-clone\IFSCA_clone\www.ifsca.gov.in\Document"
# Where the "Brain" will be stored
DB_DIR = r"C:\ifsca-clone\ifsca_vector_db"

def build_knowledge_base():
    # 1. CLEANUP: Delete old database to prevent dimension mismatch errors
    if os.path.exists(DB_DIR):
        shutil.rmtree(DB_DIR)
        print(f"--- Deleted old database at {DB_DIR} ---")

    print(f"--- Scanning for files in: {SOURCE_DIR} ---")
    if not os.path.exists(SOURCE_DIR):
        print(f"ERROR: The folder path does not exist. Please check: {SOURCE_DIR}")
        return

    # 2. FILE TYPE MAPPING
    loaders = {
        ".pdf": PyPDFLoader,
        ".docx": UnstructuredWordDocumentLoader,
        ".xlsx": UnstructuredExcelLoader,
    }

    all_docs = []

    # 3. RECURSIVE LOADING (Finds files in all subfolders)
    for root, dirs, files in os.walk(SOURCE_DIR):
        for file in files:
            file_path = os.path.join(root, file)
            ext = os.path.splitext(file)[1].lower()
            
            if ext in loaders:
                try:
                    print(f"Loading: {file}")
                    loader = loaders[ext](file_path)
                    all_docs.extend(loader.load())
                except Exception as e:
                    print(f"Skipping {file} due to error: {e}")

    if not all_docs:
        print("❌ NO DOCUMENTS FOUND! Check if the PDFs/XLSX/DOCX are in that folder.")
        return

    print(f"✅ Successfully loaded {len(all_docs)} total pages/sheets.")

    # 4. CHUNKING
    print("--- Splitting text into chunks ---")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, 
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(all_docs)
    print(f"Created {len(chunks)} text chunks.")

    # 5. VECTORIZATION (Using Ollama)
    print("--- Generating Vectors (Ollama: nomic-embed-text) ---")
    # Ensure Ollama is running before starting this
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    
    # Note: Modern Chroma persists automatically, but we keep this for safety
    print(f"--- 🚀 SUCCESS: Multi-Format Database Saved to {DB_DIR} ---")

if __name__ == "__main__":
    build_knowledge_base()