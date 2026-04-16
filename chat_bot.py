import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

class IFSCABot:
    def __init__(self, db_dir):
        # 1. Initialize the EXACT same model used in data_ingestion.py (1024 dimensions)
        print("Initializing Embeddings Model: BGE-Large (1024-dim)...")
        self.embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-large-en-v1.5")
        
        # 2. Check if the directory exists before connecting
        if not os.path.exists(db_dir):
            raise FileNotFoundError(f"Vector database not found at {db_dir}. Run data_ingestion.py first.")

        # 3. Load the Vector Database
        self.vector_db = Chroma(
            persist_directory=db_dir, 
            embedding_function=self.embeddings
        )
        
        # 4. Initialize Ollama
        self.llm = OllamaLLM(model="llama3.1:8b")
        
        # 5. Define the Professional Prompt
        self.prompt_template = ChatPromptTemplate.from_template("""
You are the Official Digital Assistant for the International Financial Services Centres Authority (IFSCA).

STRICT OPERATING PROCEDURES:
1. INTENT CLASSIFICATION: Respond warmly to greetings. Decline off-topic questions politely.
2. CONVERSATIONAL MEMORY: Use 'CHAT HISTORY' to understand context.
3. DOCUMENT ACCURACY: Answer ONLY based on 'DOCUMENT CONTEXT'. If not found, say: "I apologize, but that specific detail is not available in official documents."
4. NO HALLUCINATION: Do not invent facts, dates, or names. Keep answers concise.

CHAT HISTORY: {history}
DOCUMENT CONTEXT: {context}
USER QUESTION: {question}

OFFICIAL RESPONSE:""")

    def get_answer(self, question, history_text):
        try:
            # Search the database
            docs = self.vector_db.similarity_search(question, k=3)
            context = "\n\n".join([d.page_content for d in docs])
            
            # Combine everything and ask the LLM
            chain = self.prompt_template | self.llm
            response = chain.invoke({
                "history": history_text, 
                "context": context, 
                "question": question
            })
            return response
        except Exception as e:
            # This will catch and print the specific dimension error to your terminal
            print(f"CRITICAL ERROR IN BOT: {e}")
            return "Error: I am experiencing a technical mismatch between my brain and database."