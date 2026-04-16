import os
import csv
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS

from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

app = Flask(__name__)
CORS(app)

# --- CONFIGURATION ---
DB_DIR = r"C:\ifsca-clone\ifsca_vector_db"
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
llm = OllamaLLM(model="llama3.2")

# --- CORE IFSCA IDENTITY (Hardcoded Basics) ---
IFSCA_BASICS = """
- Full Form: International Financial Services Centres Authority.
- Established: April 27, 2020, under the IFSC Authority Act, 2019.
- Headquarters: GIFT City, Gandhinagar, Gujarat, India.
- Role: Unified statutory regulator for financial products, services, and institutions in Indian IFSCs.
- Powers: It combines the powers of RBI, SEBI, IRDAI, and PFRDA for the IFSC zones.
"""

# --- ENHANCED SYSTEM PROMPT ---
template = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are the official IFSCA AI Assistant. 

CORE IDENTITY (Use these facts if asked about yourself):
{basics}

STRICT RULES:
1. GREETINGS: Reciprocate politely (e.g., "Hello! I am the IFSCA Assistant...").
2. MEMORY: Use the CHAT HISTORY to understand references like "it" or "that".
3. CONTEXT: For all other questions, use ONLY the PROVIDED CONTEXT below.
4. ANTI-HALLUCINATION: If the answer isn't in the identity facts or the context, say: "I am sorry, I do not have that specific information in the indexed documents."

PROVIDED CONTEXT:
{context}

CHAT HISTORY:
{history}
<|eot_id|><|start_header_id|>user<|end_header_id|>
User Question: {question}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
Answer:"""

prompt_template = ChatPromptTemplate.from_template(template)

@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.json
        user_input = data.get("message", "")
        chat_history_list = data.get("history", []) 

        # --- DIRECT INTERCEPTOR (For absolute accuracy on basics) ---
        low_input = user_input.lower()
        if any(x in low_input for x in ["full form", "who are you", "what is ifsca", "basics"]):
            return jsonify({"answer": f"IFSCA stands for the International Financial Services Centres Authority. It is the unified statutory regulator for GIFT City, established in 2020. {IFSCA_BASICS}"})

        # 1. Format Memory
        formatted_history = ""
        for msg in chat_history_list[-4:]: 
            role = "User" if msg['role'] == 'user' else "Assistant"
            formatted_history += f"{role}: {msg['text']}\n"

        # 2. Retrieve Context (Increased k for better comparison)
        docs = vector_db.similarity_search(user_input, k=5)
        context_text = "\n\n".join([doc.page_content for doc in docs])

        # 3. Generate Answer
        formatted_prompt = prompt_template.format(
            basics=IFSCA_BASICS,
            context=context_text, 
            history=formatted_history, 
            question=user_input
        )
        response = llm.invoke(formatted_prompt)
        
        return jsonify({"answer": response.strip()})
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"answer": "Backend error."}), 500

@app.route('/feedback', methods=['POST'])
def save_feedback():
    data = request.json
    with open('feedback_log.csv', mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([datetime.now(), data.get("query"), data.get("response"), data.get("feedback")])
    return jsonify({"status": "success"})

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=8000, debug=False)