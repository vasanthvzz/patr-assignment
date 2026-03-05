import os
import re
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from flashrank import Ranker
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.documents import Document
from unstructured.partition.pdf import partition_pdf
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from unstructured.cleaners.core import clean, group_broken_paragraphs
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_core.prompts import PromptTemplate

from models import get_chat_model, get_embedding_model

DB_DIR = "./chroma_db"
SEED = 0
PDF_PATH = "State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf"
SCORE_THRESHOLD = 0.25
rerank_top_n = 15

MAX_CHUNK_SIZE = 600       
FALLBACK_OVERLAP = 100   

FlashrankRerank.model_rebuild()
embeddings = get_embedding_model()


def clean_text(text: str) -> str:
    text = group_broken_paragraphs(text)
    text = clean(text, bullets=True, dashes=True, trailing_punctuation=True)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)
    return text.strip()


def table_to_markdown(html: str) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    rows = soup.find_all("tr")
    markdown_rows = []
    for i, row in enumerate(rows):
        cells = [cell.get_text(strip=True) for cell in row.find_all(["td", "th"])]

        if not any(c.strip() for c in cells):
            continue

        row_text = " | ".join(cells)

        is_total = any(
            keyword in row_text.lower()
            for keyword in ["total", "sum", "overall"]
        )
        if is_total:
            row_text = f"**TOTAL ROW** {row_text}"

        markdown_rows.append(row_text)
        if i == 0:
            markdown_rows.append(" | ".join(["---"] * len(cells)))

    return "\n".join(markdown_rows)


def is_noise(el) -> bool:
    if not el.text or len(el.text.strip()) < 20:
        return True
    if el.category in ("Footer", "Header", "PageBreak"):
        return True
    if re.match(r'^\d+$', el.text.strip()):
        return True
    return False


def merge_small_chunks(documents: list[Document], min_chars=200) -> list[Document]:
    merged = []
    buffer = None
    for doc in documents:
        if doc.metadata["element_type"] == "Table":
            if buffer:
                merged.append(buffer)
                buffer = None
            merged.append(doc)
            continue
        if buffer is None:
            buffer = doc
        elif len(buffer.page_content) < min_chars and buffer.metadata["page_number"] == doc.metadata["page_number"]:
            buffer = Document(
                page_content=buffer.page_content + " " + doc.page_content,
                metadata=buffer.metadata,
            )
        else:
            merged.append(buffer)
            buffer = doc
    if buffer:
        merged.append(buffer)
    return merged


def split_semantically(documents: list[Document]) -> list[Document]:         # NEW
    semantic_splitter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="gradient",
    )

    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=MAX_CHUNK_SIZE,
        chunk_overlap=FALLBACK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    result = []
    for doc in documents:
        if doc.metadata.get("element_type") == "Table":
            result.append(doc)
            continue

        semantic_chunks = semantic_splitter.split_documents([doc])

        for chunk in semantic_chunks:
            if len(chunk.page_content) > MAX_CHUNK_SIZE:
                sub_chunks = recursive_splitter.split_documents([chunk])
                print(
                    f"[Fallback] Chunk of {len(chunk.page_content)} chars "
                    f"→ {len(sub_chunks)} sub-chunks"
                )
                result.extend(sub_chunks)
            else:
                result.append(chunk)

    return result


def get_vector_db():
    if os.path.exists(DB_DIR) and os.listdir(DB_DIR):
        print("Loading existing vector database...")
        return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    print("Creating new vector database...")
    elements = partition_pdf(
        filename=PDF_PATH,
        strategy="hi_res",
        infer_table_structure=True,
        languages=["en"],
        # chunking_strategy="by_title",
    )

    documents = []
    current_section = "Unknown"

    for el in elements:
        if el.category == "Title":
            current_section = el.text.strip()
        if is_noise(el):
            continue
        if el.category == "Table":
            content = table_to_markdown(el.metadata.text_as_html)
            content = f"[TABLE — {current_section}]\n{content}"
        else:
            content = clean_text(el.text)

        page_num = el.metadata.page_number or "N/A"
        doc = Document(
            page_content=content,
            metadata={
                "page_number": page_num,
                "element_type": el.category,
                "section": current_section,
                "source": PDF_PATH,
                "char_count": len(content),
            }
        )
        documents.append(doc)

    documents = merge_small_chunks(documents, min_chars=200)
    documents = split_semantically(documents)                                 # NEW
    print(f"Total chunks after processing: {len(documents)}")

    vector_db = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=DB_DIR,
    )
    return vector_db


def get_documents_from_db(db, element_type=None):
    data = db.get(include=["documents", "metadatas"])
    docs = [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(data["documents"], data["metadatas"])
    ]

    if element_type:
        docs = [doc for doc in docs if doc.metadata.get("element_type") == element_type]
    return docs


def filter_by_score(docs_and_scores, threshold=SCORE_THRESHOLD):
    filtered = [doc for doc, score in docs_and_scores if score >= threshold]
    print(f"[Score Filter] {len(filtered)}/{len(docs_and_scores)} chunks passed threshold {threshold}")
    return filtered


def get_hybrid_retriever(
    db,
    k: int = 40,
    rerank_top_n: int = rerank_top_n,
    *,
    use_multi_query: bool = True,
    use_rerank: bool = True,
    llm_temperature: float = 0.3,
    llm_think: bool = True,
):
    documents = get_documents_from_db(db)
    llm = get_chat_model(
        temperature=llm_temperature,
        think=llm_think,
    )

    # raw_vector_retriever = db.as_retriever(
    #     search_type="similarity",
    #     search_kwargs={"k": k},
    # )
    
    raw_vector_retriever = db.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": max(2 * k, 50),
            "lambda_mult": 0.5,
        },
    )
    
    MULTI_QUERY_PROMPT = PromptTemplate(
    input_variables=["question"],
    template="""You are helping retrieve information from a report.
    Generate 3 alternative search queries for the following question.
    Queries must stay focused on the report's content — statistics, tables, figures, and findings.
    Do NOT generate general web search queries.

    Original question: {question}
    Output 3 queries, one per line, no numbering:"""
    )

    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=raw_vector_retriever,
        llm=llm,
        prompt=MULTI_QUERY_PROMPT,
    )

    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = k

    if use_multi_query:
        retrievers = [multi_query_retriever, bm25_retriever]
    else:
        # Faster: skip LLM-generated query expansion
        retrievers = [raw_vector_retriever, bm25_retriever]

    ensemble = EnsembleRetriever(retrievers=retrievers, weights=[0.5, 0.5])

    if not use_rerank:
        # Faster: skip Flashrank reranking
        return ensemble

    reranker = FlashrankRerank(top_n=rerank_top_n)
    return ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=ensemble,
    )