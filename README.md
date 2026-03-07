# Ollama RAG 系統：bank-architect + Microservices Patterns

使用本地 Ollama 的 `bank-architect` 模型，搭配《Microservices Patterns》(微服務設計模式) PDF 建立 RAG (Retrieval-Augmented Generation) 知識庫，實現基於書籍內容的智慧問答。

## 分支說明

本專案提供**兩種實作方式**，分別在不同分支：

| 分支 | 實作方式 | 說明 |
|------|---------|------|
| **`main`** | 手工打造 | 直接使用 chromadb + rank_bm25 + ollama，完全自己控制每個環節 |
| **`langchain-rag`** ← 目前分支 | LangChain 框架 | 使用 LangChain 的 Loader、Splitter、Retriever、Chain 等抽象層 |

### 兩種做法的對比

| 面向 | `main` (手工打造) | `langchain-rag` (LangChain) |
|------|-----------------|---------------------------|
| **程式碼量** | ~600 行（4 個檔案） | ~300 行（3 個檔案） |
| **切塊** | 手寫固定長度切塊 | `RecursiveCharacterTextSplitter`（依句號、換行智慧切割） |
| **混合檢索** | 手寫 RRF 融合 | `EnsembleRetriever`（內建 RRF） |
| **Query Expansion** | 手寫中英術語表 | 未內建（需自行擴充或用 `MultiQueryRetriever`） |
| **BM25** | `rank_bm25` + `jieba` 斷詞 | `BM25Retriever`（內建，預設英文 tokenizer） |
| **RAG Chain** | 手寫 HTTP API 呼叫 | LCEL: `retriever | prompt | llm | parser` |
| **串流輸出** | 手寫 HTTP streaming | `chain.stream()` 一行搞定 |

### 效能對比（12 題 Golden QA Set）

| 指標 | `main` (手工 + 術語擴展) | `langchain-rag` |
|------|----------------------|-----------------|
| **Hit Rate** | **100%** (12/12) | 91.7% (11/12) |
| **MRR** | **0.917** | 0.693 |
| **Precision** | **0.925** | 0.404 |

> `main` 分支效能較佳，主要因為：
> 1. **Query Expansion** — 手寫的中英術語表對雙語 PDF 有針對性的改善
> 2. **jieba 斷詞** — BM25 使用中文斷詞器，LangChain 預設使用英文 tokenizer
> 3. **RRF 可調參** — 手寫版的 RRF_K 和權重完全可控並已經過自動調參

### 如何選擇

- **選 `main`**：追求最佳效能、想深入理解 RAG 原理、需要精確控制每個環節
- **選 `langchain-rag`**：快速原型、想切換不同 LLM/向量資料庫後端、偏好框架抽象

---

## 架構總覽（LangChain 版）

```
┌─────────────┐     ┌──────────────────────┐     ┌──────────────────┐
│  使用者提問   │────▶│  EnsembleRetriever   │────▶│  Chroma (向量)    │
│             │     │  (Vector + BM25)     │     │  BM25Retriever   │
└─────────────┘     └──────────┬───────────┘     └──────────────────┘
                               │ RRF 融合排序
                               ▼
┌─────────────┐     ┌──────────────────────┐     ┌──────────────────┐
│   回答輸出   │◀────│  ChatOllama (LLM)    │◀────│  ChatPromptTemplate│
│  (串流輸出)  │     │  bank-architect      │     │  LCEL Chain       │
└─────────────┘     └──────────────────────┘     └──────────────────┘
```

### LCEL Chain 結構

```python
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | ChatPromptTemplate          # System + Context + Question
    | ChatOllama                  # bank-architect LLM
    | StrOutputParser()           # 輸出為純文字
)
```

## 檔案結構

```
ollama/
├── README.md                                    # 本文件
├── lc_ingest.py                                 # LangChain 版 PDF 向量化入庫
├── lc_rag_query.py                              # LangChain 版 RAG 查詢介面
├── lc_rag_eval.py                               # LangChain 版 評估腳本
├── Microservices_Patterns_dual_Kimi+Qwen.pdf    # 來源 PDF (522 頁，英中雙語)
├── lc_chroma_db/                                # ChromaDB 向量資料庫 (自動產生)
├── lc_bm25_retriever.pkl                        # BM25 文件快取 (自動產生)
│
│  # ── 以下為 main 分支的手工版（共存供參考對比）──
├── rag_config.py                                # 手工版：共用設定、術語表
├── ingest.py                                    # 手工版：PDF 向量化 + BM25
├── rag_query.py                                 # 手工版：混合檢索查詢
├── rag_eval.py                                  # 手工版：評估腳本
└── rag_tuner.py                                 # 手工版：自動調參工具
```

| 腳本 | 用途 | 對應手工版 |
|------|------|----------|
| `lc_ingest.py` | PDF → 向量化 + BM25 | `ingest.py` |
| `lc_rag_query.py` | 互動 / 命令列查詢 | `rag_query.py` |
| `lc_rag_eval.py` | 品質評估 | `rag_eval.py` |

## 前置需求

| 項目 | 版本/規格 | 說明 |
|------|-----------|------|
| **Ollama** | >= 0.17 | 本地 LLM 推論引擎 |
| **Python** | >= 3.10 | 執行 RAG 腳本 |
| **RAM** | >= 64 GB (建議) | bank-architect 模型約 65 GB |

## 安裝步驟

### Step 1：安裝 Ollama 與模型

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull nomic-embed-text
ollama pull bank-architect
```

### Step 2：安裝 Python 套件

```bash
pip3 install --break-system-packages \
    pymupdf chromadb ollama rank_bm25 jieba \
    langchain langchain-community langchain-ollama langchain-text-splitters
```

### Step 3：建立向量資料庫

```bash
python3 lc_ingest.py
```

### Step 4：開始查詢

```bash
# 互動模式
python3 lc_rag_query.py

# 單次查詢
python3 lc_rag_query.py "什麼是 Saga 模式？"
```

## LangChain 版 vs 手工版：程式碼對比

### Ingest（PDF → 向量資料庫）

**手工版** (`ingest.py`)：
```python
doc = fitz.open(pdf_path)
pages = [{"page": i+1, "text": page.get_text()} for i, page in enumerate(doc)]
# 手動切塊、手動呼叫 ollama.embed()、手動寫入 chromadb...
```

**LangChain 版** (`lc_ingest.py`)：
```python
loader = PyMuPDFLoader(PDF_PATH)
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
chunks = splitter.split_documents(docs)
vectorstore = Chroma.from_documents(chunks, OllamaEmbeddings(model="nomic-embed-text"))
```

### 混合檢索

**手工版** (`rag_config.py`)：
```python
# 50+ 行：向量檢索 + BM25 + RRF 融合 + Query Expansion
def hybrid_search(question, collection, top_k):
    expanded = expand_query(question)
    vec_results = collection.query(...)
    bm25_scores = bm25.get_scores(tokenize(expanded))
    # RRF 融合排序...
```

**LangChain 版** (`lc_rag_query.py`)：
```python
ensemble = EnsembleRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    weights=[0.4, 0.6],
)
docs = ensemble.invoke(question)
```

### RAG Chain

**手工版** (`rag_query.py`)：
```python
# 手動組 prompt、手動呼叫 HTTP API、手動處理串流...
payload = json.dumps({"model": LLM_MODEL, "messages": [...], "stream": True})
req = urllib.request.Request(url, data=payload)
with urlopen(req) as resp:
    for line in resp: ...
```

**LangChain 版** (`lc_rag_query.py`)：
```python
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | PROMPT_TEMPLATE | ChatOllama(model=LLM_MODEL) | StrOutputParser()
)
for chunk in chain.stream(question):
    print(chunk, end="")
```

## 評估 RAG 品質

```bash
python3 lc_rag_eval.py
```

## 參數設定

所有參數在各 `lc_*.py` 檔案頂部：

| 參數 | 值 | 說明 |
|------|-----|------|
| `CHUNK_SIZE` | 800 | RecursiveCharacterTextSplitter 的切塊大小 |
| `CHUNK_OVERLAP` | 200 | 重疊字元數 |
| `TOP_K` | 10 | 每次檢索的文字塊數量 |
| `VECTOR_WEIGHT` | 0.4 | EnsembleRetriever 中向量的權重 |
| `BM25_WEIGHT` | 0.6 | EnsembleRetriever 中 BM25 的權重 |

## LangChain 使用到的元件

| LangChain 元件 | 用途 | 對應套件 |
|---------------|------|---------|
| `PyMuPDFLoader` | PDF 文字載入 | `langchain-community` |
| `RecursiveCharacterTextSplitter` | 智慧切塊 | `langchain-text-splitters` |
| `OllamaEmbeddings` | 文字向量化 | `langchain-ollama` |
| `ChatOllama` | LLM 對話 | `langchain-ollama` |
| `Chroma` | 向量資料庫 | `langchain-community` |
| `BM25Retriever` | BM25 關鍵字搜尋 | `langchain-community` |
| `EnsembleRetriever` | 混合檢索 (RRF) | `langchain-classic` |
| `ChatPromptTemplate` | Prompt 模板 | `langchain-core` |
| `RunnablePassthrough` | LCEL 串接 | `langchain-core` |
| `StrOutputParser` | 輸出解析 | `langchain-core` |

## 疑難排解

### EnsembleRetriever 找不到

LangChain v1.2+ 將 `EnsembleRetriever` 移到 `langchain-classic`：

```python
from langchain_classic.retrievers.ensemble import EnsembleRetriever
```

### 記憶體不足 (OOM)

修改 `lc_rag_query.py` 中的 `LLM_MODEL`：

```python
LLM_MODEL = "qwen3:8b"  # 約 5 GB，替代 bank-architect 的 65 GB
```
