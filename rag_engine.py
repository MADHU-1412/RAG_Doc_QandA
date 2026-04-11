"""
RAG Engine - Core document processing and retrieval logic
Data Science Upgraded Version
"""

import os
import re
import time
import hashlib
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import pandas as pd

# LangChain imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain_community.llms import Ollama
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.prompts import PromptTemplate

# ──────────────────────────────────────────────
# Data Science Core - SQLite Logging
# ──────────────────────────────────────────────
class ExperimentLogger:
    def __init__(self, db_path="experiments.db"):
        self.db_path = db_path
        self._init_db()
        
    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''
            CREATE TABLE IF NOT EXISTS queries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                query TEXT,
                latency REAL,
                chunk_size INTEGER,
                retrieval_k INTEGER,
                embedding_model TEXT,
                llm_model TEXT,
                success BOOLEAN,
                feedback INTEGER
            )
        ''')
        c.execute('''
            CREATE TABLE IF NOT EXISTS document_eda (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT,
                pages INTEGER,
                chunks INTEGER,
                avg_chunk_len REAL
            )
        ''')
        conn.commit()
        conn.close()
        
    def log_query(self, query, latency, chunk_size, retrieval_k, embedding_model, llm_model, success=True, feedback=0):
        # feedback: 1 (positive), -1 (negative), 0 (neutral)
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''
            INSERT INTO queries (timestamp, query, latency, chunk_size, retrieval_k, embedding_model, llm_model, success, feedback)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (datetime.now().isoformat(), query, latency, chunk_size, retrieval_k, embedding_model, llm_model, success, feedback))
        query_id = c.lastrowid
        conn.commit()
        conn.close()
        return query_id
        
    def update_feedback(self, query_id, feedback):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('UPDATE queries SET feedback = ? WHERE id = ?', (feedback, query_id))
        conn.commit()
        conn.close()
        
    def log_document(self, filename, pages, chunks, avg_chunk_len):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''
            INSERT INTO document_eda (filename, pages, chunks, avg_chunk_len)
            VALUES (?, ?, ?, ?)
        ''', (filename, pages, chunks, avg_chunk_len))
        conn.commit()
        conn.close()

    def get_query_logs(self):
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query('SELECT * FROM queries', conn)
        conn.close()
        return df

    def get_document_logs(self):
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query('SELECT * FROM document_eda', conn)
        conn.close()
        return df

# ──────────────────────────────────────────────
# Prompt Template
# ──────────────────────────────────────────────
QA_PROMPT_TEMPLATE = """You are an intelligent document analysis system. Answer the user's question using ONLY the provided context from the documents.

Rules:
- Be precise and cite relevant details from the context.
- If the answer to the question is not directly available in the provided context, explicitly state that you cannot find the answer.
- Do NOT make up information or hallucinate facts outside the provided text.
- Structure your answer clearly with bullet points where appropriate.
- Ensure the response is comprehensive and insightful.

Context from documents:
{context}

Chat History:
{chat_history}

Question: {question}

Detailed Analysis:"""

QA_PROMPT = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template=QA_PROMPT_TEMPLATE
)


class RAGEngine:
    def __init__(self):
        self.embeddings     = None
        self.vectorstore    = None
        self.retriever      = None
        self.qa_chain       = None
        self.documents_meta = {}   # filename -> {pages, chunks, hash}
        self.chat_history   = []
        self._raw_documents = []   # keep raw docs for hyperparameter rebuilding
        
        # 🧪 Dynamically tunable hyperparams for Experimentation
        self.chunk_size = 800
        self.chunk_overlap = 150
        self.retrieval_k = 5
        self.embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
        self.logger = ExperimentLogger()
        self.faiss_index_dir = "./faiss_indices"
        
        self._init_embeddings()

    def _init_embeddings(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        # Rebuild vectorstore if parameters changed and we have docs
        if self._raw_documents:
            chunks = self.chunk_documents(self._raw_documents)
            self.build_index(chunks)

    def set_hyperparameters(self, chunk_size=800, chunk_overlap=150, retrieval_k=5, embedding_model="sentence-transformers/all-MiniLM-L6-v2"):
        """Experimentation hook: change params on the fly and rebuild index if needed."""
        needs_rebuild = False
        if self.chunk_size != chunk_size or self.chunk_overlap != chunk_overlap or self.embedding_model != embedding_model:
            needs_rebuild = True
            
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.retrieval_k = retrieval_k
        
        if self.embedding_model != embedding_model:
            self.embedding_model = embedding_model
            self._init_embeddings()
            
        if needs_rebuild and self._raw_documents:
            chunks = self.chunk_documents(self._raw_documents)
            self.build_index(chunks)
            
            # Recalculate stats after rechunking
            total_chunks = len(chunks)
            avg_len = sum(len(c.page_content) for c in chunks) / total_chunks if total_chunks else 0
            for metadata in self.documents_meta.values():
                # rough approximation for display purposes
                metadata['chunks'] = total_chunks // max(1, len(self.documents_meta))
                metadata['avg_chunk_len'] = round(avg_len, 2)
            
        elif self.vectorstore:
            self.retriever = self.vectorstore.as_retriever(
                search_type="mmr", search_kwargs={"k": self.retrieval_k, "fetch_k": 20}
            )

    def load_pdf(self, file_path: str) -> List[Document]:
        loader = PyPDFLoader(file_path)
        pages  = loader.load()
        for page in pages:
            page.page_content = re.sub(r"\s+", " ", page.page_content).strip()
        return pages

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        # 🧠 Better chunking strategy (semantic / overlap) config
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_documents(documents)

    def build_index(self, chunks: List[Document]) -> None:
        if not chunks: 
            return
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        self.retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": self.retrieval_k, "fetch_k": 20},
        )

    def load_index(self, name: str = "default") -> bool:
        path = f"{self.faiss_index_dir}/{name}"
        if os.path.exists(path):
            self.vectorstore = FAISS.load_local(
                path, self.embeddings, allow_dangerous_deserialization=True
            )
            self.retriever = self.vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={"k": self.retrieval_k, "fetch_k": 20},
            )
            return True
        return False

    def _get_llm(self, model_name: str = "llama3.2"):
        try:
            llm = Ollama(
                model=model_name,
                temperature=0.1,
                callbacks=[StreamingStdOutCallbackHandler()],
            )
            return llm
        except Exception:
            return None

    def process_pdf(self, file_path: str, filename: str) -> Dict:
        t0     = time.time()
        pages  = self.load_pdf(file_path)
        
        self._raw_documents.extend(pages)
        
        chunks = self.chunk_documents(pages)
        for chunk in chunks:
            chunk.metadata["source_file"] = filename
            
        # Rebuild full index from all raw docs including the new one
        all_chunks = self.chunk_documents(self._raw_documents)
        self.build_index(all_chunks)

        file_hash = hashlib.md5(open(file_path, "rb").read()).hexdigest()[:8]
        
        # Basic Document EDA
        avg_len = sum(len(c.page_content) for c in chunks) / len(chunks) if chunks else 0
        self.logger.log_document(filename, len(pages), len(chunks), avg_len)
        
        self.documents_meta[filename] = {
            "pages":  len(pages),
            "chunks": len(chunks),
            "hash":   file_hash,
            "time":   round(time.time() - t0, 2),
            "avg_chunk_len": round(avg_len, 2)
        }
        return self.documents_meta[filename]

    def retrieve_context(self, query: str) -> List[Document]:
        # 🔍 Query preprocessing logic could go here (cleaning, rewriting)
        cleaned_query = query.strip()
        if self.retriever is None:
            return []
        # 🧠 Model Algorithm Thinking: Add reranking step logic here later
        return self.retriever.get_relevant_documents(cleaned_query)

    def answer(
        self,
        query: str,
        llm_model: str = "llama3.2",
        use_ollama: bool = True,
    ) -> Dict:
        t0      = time.time()
        sources = self.retrieve_context(query)

        if not sources:
            latency = round(time.time() - t0, 2)
            # Log Failure case (no retrieval)
            qid = self.logger.log_query(query, latency, self.chunk_size, self.retrieval_k, self.embedding_model, llm_model, False, 0)
            return {
                "answer":  "No documents have been indexed yet. Please upload a PDF first.",
                "sources": [],
                "method":  "none",
                "latency": latency,
                "query_id": qid
            }

        context_text = "\n\n---\n\n".join(
            f"[{doc.metadata.get('source_file','?')} | p.{doc.metadata.get('page','')+1}]\n{doc.page_content}"
            for doc in sources
        )

        success = True
        if use_ollama:
            llm = self._get_llm(llm_model)
            if llm:
                try:
                    history_str = "\n".join(
                        f"{'User' if i%2==0 else 'Assistant'}: {m}"
                        for i, m in enumerate(self.chat_history[-6:])
                    )
                    prompt_text = QA_PROMPT_TEMPLATE.format(
                        context=context_text,
                        chat_history=history_str,
                        question=query,
                    )
                    answer_text = llm(prompt_text)
                    method = "ollama"
                except Exception as e:
                    answer_text = self._fallback_answer(query, sources)
                    method = "retrieval_only"
            else:
                answer_text = self._fallback_answer(query, sources)
                method = "retrieval_only"
        else:
            answer_text = self._fallback_answer(query, sources)
            method = "retrieval_only"

        self.chat_history.extend([query, answer_text])
        if len(self.chat_history) > 20:
            self.chat_history = self.chat_history[-20:]

        latency = round(time.time() - t0, 2)
        
        # 📈 Log query for Insights
        qid = self.logger.log_query(query, latency, self.chunk_size, self.retrieval_k, self.embedding_model, llm_model, success, 0)

        return {
            "answer":  answer_text,
            "sources": sources,
            "method":  method,
            "latency": latency,
            "query_id": qid
        }

    def _fallback_answer(self, query: str, sources: List[Document]) -> str:
        best = sources[0]
        src  = best.metadata.get("source_file", "document")
        page = best.metadata.get("page", 0) + 1
        return (
            f"**Extracted from '{src}' (page {page}):**\n\n"
            f"{best.page_content}\n\n"
            f"---\n*Retrieval-only mode — connect Ollama for full LLM answers.*"
        )

    def get_stats(self) -> Dict:
        total_chunks = sum(v["chunks"] for v in self.documents_meta.values())
        return {
            "documents": len(self.documents_meta),
            "total_chunks": total_chunks,
            "index_ready": self.vectorstore is not None,
            "docs_meta": self.documents_meta,
        }

    def clear(self) -> None:
        self.vectorstore    = None
        self.retriever      = None
        self.qa_chain       = None
        self.documents_meta = {}
        self.chat_history   = []
        self._raw_documents = []
