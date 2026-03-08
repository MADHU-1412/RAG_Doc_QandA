"""
RAG Engine - Core document processing and retrieval logic
Uses 100% open-source models: HuggingFace embeddings + FAISS vector store
"""

import os
import re
import time
import hashlib
from pathlib import Path
from typing import List, Dict, Tuple, Optional

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.schema import Document
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain_community.llms import Ollama
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.prompts import PromptTemplate


# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # Fast, lightweight
CHUNK_SIZE      = 800
CHUNK_OVERLAP   = 150
RETRIEVAL_K     = 5
FAISS_INDEX_DIR = "./faiss_indices"


# ──────────────────────────────────────────────
# Prompt Template
# ──────────────────────────────────────────────
QA_PROMPT_TEMPLATE = """You are an expert document analyst. Answer the user's question using ONLY the provided context from the documents.

Rules:
- Be precise and cite relevant details from the context
- If the answer is not in the context, say "I couldn't find this information in the uploaded documents."
- Do NOT make up information
- Structure your answer clearly

Context from documents:
{context}

Chat History:
{chat_history}

Question: {question}

Detailed Answer:"""

QA_PROMPT = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template=QA_PROMPT_TEMPLATE
)


class RAGEngine:
    """
    Core RAG pipeline:
    1. Load & parse PDFs
    2. Chunk text with overlap
    3. Embed with HuggingFace sentence-transformers
    4. Store in FAISS vector index
    5. Retrieve relevant chunks for queries
    6. Generate answers via local LLM (Ollama) or fallback
    """

    def __init__(self):
        self.embeddings     = None
        self.vectorstore    = None
        self.retriever      = None
        self.qa_chain       = None
        self.documents_meta = {}   # filename -> {pages, chunks, hash}
        self.chat_history   = []
        self._init_embeddings()

    # ── 1. Embeddings ─────────────────────────
    def _init_embeddings(self):
        """Load the embedding model once."""
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    # ── 2. PDF Loading ────────────────────────
    def load_pdf(self, file_path: str) -> List[Document]:
        """Parse a PDF into LangChain Documents (one per page)."""
        loader = PyPDFLoader(file_path)
        pages  = loader.load()
        # Clean whitespace artefacts
        for page in pages:
            page.page_content = re.sub(r"\s+", " ", page.page_content).strip()
        return pages

    # ── 3. Chunking ───────────────────────────
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into overlapping chunks."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_documents(documents)

    # ── 4. Index Building ─────────────────────
    def build_index(self, chunks: List[Document]) -> None:
        """Embed chunks and upsert into FAISS index."""
        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vectorstore.add_documents(chunks)

        self.retriever = self.vectorstore.as_retriever(
            search_type="mmr",           # Maximal Marginal Relevance – diversity
            search_kwargs={"k": RETRIEVAL_K, "fetch_k": 20},
        )

    # ── 5. Save / Load Index ──────────────────
    def save_index(self, name: str = "default") -> None:
        os.makedirs(FAISS_INDEX_DIR, exist_ok=True)
        self.vectorstore.save_local(f"{FAISS_INDEX_DIR}/{name}")

    def load_index(self, name: str = "default") -> bool:
        path = f"{FAISS_INDEX_DIR}/{name}"
        if os.path.exists(path):
            self.vectorstore = FAISS.load_local(
                path, self.embeddings, allow_dangerous_deserialization=True
            )
            self.retriever = self.vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={"k": RETRIEVAL_K, "fetch_k": 20},
            )
            return True
        return False

    # ── 6. LLM Setup ──────────────────────────
    def _get_llm(self, model_name: str = "llama3.2"):
        """Return Ollama LLM; gracefully falls back to a stub if unavailable."""
        try:
            llm = Ollama(
                model=model_name,
                temperature=0.1,
                callbacks=[StreamingStdOutCallbackHandler()],
            )
            return llm
        except Exception:
            return None

    # ── 7. Process a new PDF ──────────────────
    def process_pdf(self, file_path: str, filename: str) -> Dict:
        """Full pipeline: load → chunk → embed → index."""
        t0     = time.time()
        pages  = self.load_pdf(file_path)
        chunks = self.chunk_documents(pages)
        # Tag every chunk with its source filename
        for chunk in chunks:
            chunk.metadata["source_file"] = filename
        self.build_index(chunks)

        # Record metadata
        file_hash = hashlib.md5(open(file_path, "rb").read()).hexdigest()[:8]
        self.documents_meta[filename] = {
            "pages":  len(pages),
            "chunks": len(chunks),
            "hash":   file_hash,
            "time":   round(time.time() - t0, 2),
        }
        return self.documents_meta[filename]

    # ── 8. Retrieve context ───────────────────
    def retrieve_context(self, query: str) -> List[Document]:
        """Return top-k relevant chunks for a query."""
        if self.retriever is None:
            return []
        return self.retriever.get_relevant_documents(query)

    # ── 9. Answer Generation ──────────────────
    def answer(
        self,
        query: str,
        llm_model: str = "llama3.2",
        use_ollama: bool = True,
    ) -> Dict:
        """
        Generate an answer.
        Returns:
            {
              "answer":   str,
              "sources":  List[Document],
              "method":   "ollama" | "retrieval_only",
              "latency":  float
            }
        """
        t0      = time.time()
        sources = self.retrieve_context(query)

        if not sources:
            return {
                "answer":  "No documents have been indexed yet. Please upload a PDF first.",
                "sources": [],
                "method":  "none",
                "latency": 0,
            }

        # Build context string
        context_text = "\n\n---\n\n".join(
            f"[{doc.metadata.get('source_file','?')} | p.{doc.metadata.get('page','')+1}]\n{doc.page_content}"
            for doc in sources
        )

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

        # Update chat history
        self.chat_history.extend([query, answer_text])
        if len(self.chat_history) > 20:
            self.chat_history = self.chat_history[-20:]

        return {
            "answer":  answer_text,
            "sources": sources,
            "method":  method,
            "latency": round(time.time() - t0, 2),
        }

    def _fallback_answer(self, query: str, sources: List[Document]) -> str:
        """
        When no LLM is available: return the most relevant chunk verbatim,
        framed as an extracted passage.
        """
        best = sources[0]
        src  = best.metadata.get("source_file", "document")
        page = best.metadata.get("page", 0) + 1
        return (
            f"**Extracted from '{src}' (page {page}):**\n\n"
            f"{best.page_content}\n\n"
            f"---\n*Retrieval-only mode — connect Ollama for full LLM answers.*"
        )

    # ── 10. Stats ─────────────────────────────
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
