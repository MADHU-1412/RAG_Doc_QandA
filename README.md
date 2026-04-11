# 🧠 Adaptive AI System — Smart Document Q&A

> *"An adaptive, offline Document Intelligence Engine that answers queries, visualizes insights, and optimizes its own retrieval architecture through continuous experimentation."*

## ✨ What This Does

Upload any PDF → ask natural-language questions → provide feedback → view experimentation metrics.

This is a comprehensive, local **Retrieval-Augmented Generation (RAG)** platform designed from a **Data Science perspective**. It not only retrieves accurate contextual answers but actively logs performance, allowing you to seamlessly experiment with vector chunking metrics, track model latencies, and analyze user feedback to optimize response precision over time. 

No OpenAI API key required. Runs entirely on your machine avoiding data privacy leaks.

---

## 🎨 Core Data Science Features

- **📊 Fully-Featured Analytics Dashboard:** Tracks current average request latency, system success rates, and user-feedback response accuracy natively.
- **🧪 Hyperparameter Experiment Platform:** Change algorithm properties on the fly. Tune `Chunk Size`, `Chunk Overlap`, and `Retrieval Top-K` thresholds live via sliders. The Vector DB seamlessly rebuilds to let you instantly compare results.
- **🔄 Human-in-the-Loop Feedback:** Every generated response triggers a feedback metric (👍/👎) to quantify precision over time. 
- **📈 Plotly Visualizations & EDA:** Interactive graphs representing document length (EDA), Failure-Case Analysis matrices (identifying hallucinations), and Boxplots tracking Latency vs. Retrieval Top-K tradeoffs.
- **🧠 Local LLM & Embeddings:** Embeds local vector spaces using HuggingFace's lightweight CPU models (e.g. `all-MiniLM-L6-v2`) and powers responses via offline Ollama models (Llama 3.2, Mistral).

---

## 🏗️ Architecture Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| **UI & Dashboards** | Streamlit + Plotly | Reactive interface, dynamic parameter tuning, data visualizations |
| **PDF Parsing** | PyPDF | Reliable page-by-page extraction |
| **Chunking** | LangChain RecursiveSplitter | Preserves semantic sentence context |
| **Embeddings** | HuggingFace Sentence Transformers | Fast, dense vector mappings on CPU |
| **Vector Index** | FAISS | Ultra-fast similarity search |
| **Data Logging** | SQLite + Pandas | Persistent query, latency, and feedback tracking for DS evaluation |
| **Language Model** | Ollama (Local) | Secure, offline generative answers |

---

## 🚀 Quick Start (Local Deployment)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Install & Run Ollama (for generation)
You need Ollama running in the background to handle the local LLM generation. 
```bash
# On Mac/Linux/Windows WSL
ollama run llama3.2
```

### 3. Launch the Dashboard
```bash
streamlit run app.py
```

### 4. Experiment!
- Navigate to the **💬 Chat & Review** tab to upload PDFs and ask questions. Ensure you click the 👍/👎 buttons to feed the validation metrics.
- Navigate to the **🧪 Experiments** tab to rebuild the FAISS index with larger chunks or different Embedding models.
- Navigate to the **📊 Analytics Dashboard** to observe how testing hyperparameters impacts query latencies and answer relevance overall.

---

## ☁️ Cloud Deployment Note (Streamlit Cloud)

The code is prepared for deployment to Streamlit Community Cloud out-of-the-box.
* **Important Note:** Streamlit Cloud containers do not run background LLM services like Ollama. If deployed directly to the web, the app dynamically degrades into a **"Retrieval-Only"** mode. It will accurately search your documents, parse exact quotes, and provide citations, but will skip generative syntheses. 

---

## 💡 Engine Mechanics

- **Chunk Overlapping:** Mitigates the risk of severing critical context across token boundaries. tunable from 0-500 tokens in the app.
- **MMR Retrieval:** Maximal Marginal Relevance ensures the model doesn't return 5 identical sentences, balancing mathematical similarity with semantic diversity.
- **SQLite Performance Tracking:** A local `experiments.db` maps every single query alongside the algorithmic hyperparameters used at that specific execution instance stringing together end-to-end DS observability. 
