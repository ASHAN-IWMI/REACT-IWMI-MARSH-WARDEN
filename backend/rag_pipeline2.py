import os
import fitz
import re
import pickle
import threading
import time
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from sentence_transformers import SentenceTransformer, CrossEncoder
import google.generativeai as genai
import logging
import requests
import json
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken
import streamlit as st

@st.cache_resource(show_spinner=False)
def get_cached_embedding_model():
    print("[CACHE MISS] Loading SentenceTransformer embedding model into memory...")
    model = SentenceTransformer("BAAI/bge-base-en-v1.5")
    model.eval()
    print("[CACHE SET] Embedding model loaded successfully.")
    return model

@st.cache_resource(show_spinner=False)
def get_cached_cross_encoder():
    print("[CACHE MISS] Loading cross-encoder model into memory...")
    encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    print("[CACHE SET] Cross-encoder loaded successfully.")
    return encoder

@st.cache_resource(show_spinner=False)
def get_cached_retrievers(index_files_tuple, k=30):
    print(f"[CACHE MISS] Loading and stacking FAISS and BM25 databases from {len(index_files_tuple)} files...")
    all_documents = []
    all_embeddings = []
    loaded_files = []
    
    for index_file in index_files_tuple:
        if os.path.exists(index_file):
            try:
                with open(index_file, "rb") as f:
                    data = pickle.load(f)
                all_documents.extend(data["documents"])
                all_embeddings.append(data["embeddings"])
                loaded_files.append(index_file)
            except Exception as e:
                logging.getLogger(__name__).error(f"Failed to load index file '{index_file}': {e}")
                
    if not loaded_files:
        return None, None, None, None
        
    documents = all_documents
    if len(all_embeddings) > 1:
        embeddings = np.vstack(all_embeddings)
    else:
        embeddings = all_embeddings[0]
        
    texts = [doc.page_content for doc in documents]
    emb_model = get_cached_embedding_model()
    
    faiss_index = FAISS.from_embeddings(
        text_embeddings=list(zip(texts, embeddings)),
        embedding=lambda x: emb_model.encode(x, normalize_embeddings=True),
        metadatas=[doc.metadata for doc in documents]
    )
    faiss_retriever = faiss_index.as_retriever(search_kwargs={"k": k})
    
    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = k
    
    print(f"[CACHE SET] Vector databases stacked and loaded into memory. Total chunks: {len(documents)}")
    return documents, embeddings, faiss_retriever, bm25_retriever

# Import agentic tools
from gemini_tools import ToolExecutor, get_tool_schemas_for_gemini, format_tool_result_for_prompt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SemanticChunker:
    """
    Very simple semantic-ish chunker:
    1) First split into small fixed chunks.
    2) Then merge adjacent chunks whose embeddings are very similar.
    """

    def __init__(
        self,
        embedding_model: SentenceTransformer,
        base_chunk_size: int = 512,
        base_overlap: int = 50,
        sim_threshold: float = 0.85,
    ):
        from langchain_text_splitters import CharacterTextSplitter

        self.embedding_model = embedding_model
        self.base_splitter = CharacterTextSplitter(
            chunk_size=base_chunk_size,
            chunk_overlap=base_overlap,
            separator="\n\n",
        )
        self.sim_threshold = sim_threshold

    def split_text(self, text: str) -> list[str]:
        # 1) base split
        mini_chunks = self.base_splitter.split_text(text)
        if len(mini_chunks) <= 1:
            return mini_chunks

        # 2) embed all mini-chunks
        embs = self.embedding_model.encode(
            mini_chunks, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True
        )

        # 3) merge adjacent chunks with high cosine similarity
        merged_chunks: list[str] = []
        current = mini_chunks[0]
        current_emb = embs[0]

        for i in range(1, len(mini_chunks)):
            # Round similarity to 6 decimal places to prevent floating-point drift across CPUs
            sim = round(float(np.dot(current_emb, embs[i])), 6)
            if sim >= self.sim_threshold:
                # same topic: merge
                current = current + " " + mini_chunks[i]
                # update embedding as average of both (approx)
                current_emb = (current_emb + embs[i]) / 2.0
            else:
                merged_chunks.append(current)
                current = mini_chunks[i]
                current_emb = embs[i]

        merged_chunks.append(current)
        return merged_chunks

class EnsembleRetriever(BaseRetriever):
    """Ensemble retriever that combines multiple retrievers."""
    
    retrievers: List[BaseRetriever]
    weights: List[float]
    
    def __init__(self, retrievers: List[BaseRetriever], weights: List[float] = None):
        # Calculate weights if not provided
        if weights is None:
            weights = [1.0 / len(retrievers)] * len(retrievers)
        
        # Call parent __init__ with the fields as keyword arguments
        super().__init__(retrievers=retrievers, weights=weights)
    
    def _get_relevant_documents(self, query: str) -> List[Document]:
        """Get relevant documents from all retrievers."""
        all_docs = []
        doc_scores = {}
        
        for retriever, weight in zip(self.retrievers, self.weights):
            # FIXED: Try both invoke() and get_relevant_documents() for compatibility
            try:
                docs = retriever.invoke(query)  # New LangChain method
            except AttributeError:
                try:
                    docs = retriever.get_relevant_documents(query)  # Old method
                except AttributeError:
                    logger.warning(f"Retriever {type(retriever)} has no compatible method")
                    continue
            
            for i, doc in enumerate(docs):
                doc_id = doc.page_content
                score = weight * (1.0 / (i + 1))  # Reciprocal rank fusion
                
                if doc_id in doc_scores:
                    doc_scores[doc_id]['score'] += score
                else:
                    doc_scores[doc_id] = {'doc': doc, 'score': score}
        
        # Sort by score and return documents
        sorted_docs = sorted(doc_scores.values(), key=lambda x: x['score'], reverse=True)
        return [item['doc'] for item in sorted_docs]
    
    async def _aget_relevant_documents(self, query: str) -> List[Document]:
        """Async version - for now just call sync version."""
        return self._get_relevant_documents(query)
    
    def invoke(self, query: str) -> List[Document]:
        """Public invoke method for new LangChain compatibility."""
        return self._get_relevant_documents(query)

class RelevanceChecker:
    """
    RelevanceChecker: rerank, threshold, optional contextual compression.
    """

    def __init__(
        self,
        embedding_model: SentenceTransformer,
        cross_encoder_name: Optional[str] = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        threshold: float = 0.70,
        min_docs: int = 2,
        max_docs: int = 6,
        enable_compression: bool = True,
        compression_top_sentences: int = 3,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        fallback_to_cosine: bool = True
    ):
        self.embedding_model = embedding_model
        self.cross_encoder = None
        self.cross_encoder_name = cross_encoder_name

        if cross_encoder_name:
            try:
                self.cross_encoder = get_cached_cross_encoder()
                logger.info(f"Loaded CrossEncoder from cache: {cross_encoder_name}")
            except Exception as e:
                logger.warning(f"Failed to load cross-encoder '{cross_encoder_name}': {e}")
                self.cross_encoder = None

        self.threshold = threshold
        self.min_docs = min_docs
        self.max_docs = max_docs
        self.enable_compression = enable_compression
        self.compression_top_sentences = compression_top_sentences
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.fallback_to_cosine = fallback_to_cosine

    # -------------------------
    # Public API
    # -------------------------
    def filter_documents(
        self,
        question: str,
        docs: List,
        doc_embeddings: Optional[np.ndarray] = None
    ) -> List[Tuple[object, float]]:

        logger.info(f"Filtering {len(docs)} retrieved chunks for question: {question}")

        if not docs:
            logger.warning("No documents retrieved.")
            return []

        # 1) Scoring
        if self.cross_encoder is not None:
            scored = self._score_with_crossencoder(question, docs)
        else:
            scored = self._score_with_cosine(question, docs, doc_embeddings)

        # Log all scored chunks
        for i, (doc, score) in enumerate(scored):
            logger.info(f"[Score] Rank={i+1} Score={score:.4f} Content={doc.page_content[:150]}...")

        # 2) Thresholding
        filtered = [(d, s) for d, s in scored if s >= self.threshold]
        logger.info(f"Chunks above threshold {self.threshold}: {len(filtered)}")

        if len(filtered) < self.min_docs:
            logger.info(f"Below min_docs={self.min_docs}, selecting top {self.min_docs} anyway.")
            filtered = scored[: self.min_docs]

        filtered = filtered[: self.max_docs]

        # Log filtered results
        for doc, score in filtered:
            logger.info(f"[Selected] Score={score:.4f} Content={doc.page_content[:150]}...")

        # 3) Compression
        if self.enable_compression:
            compressed = []
            for doc, score in filtered:
                logger.info(f"Compressing chunk (score={score:.4f}): {doc.page_content[:150]}...")
                compressed_doc = self._compress_document(question, doc, top_k=self.compression_top_sentences)
                logger.info(f"[Compressed Result] {compressed_doc.page_content[:200]}...")
                compressed.append((compressed_doc, score))
            filtered = compressed

        return filtered

    # -------------------------
    # Internal scoring helpers
    # -------------------------
    def _score_with_crossencoder(self, question: str, docs: List) -> List[Tuple[object, float]]:
        # Format as tuples (query, passage)
        cross_input = [(question, doc.page_content) for doc in docs]
        try:
            scores = self.cross_encoder.predict(cross_input, batch_size=self.batch_size)
            logger.info("Cross-encoder scoring successful.")
        except Exception as e:
            logger.warning(f"Cross-encoder failed: {e}, falling back to cosine.")
            return self._score_with_cosine(question, docs)

        scores = self._minmax_normalize(np.array(scores))
        return sorted(list(zip(docs, scores.tolist())), key=lambda x: x[1], reverse=True)


    def _score_with_cosine(self, question: str, docs: List, doc_embeddings: Optional[np.ndarray] = None):
        logger.info("Using cosine similarity scoring...")

        q_emb = self.embedding_model.encode([question], show_progress_bar=False, convert_to_numpy=True)
        if self.normalize_embeddings:
            q_emb = self._l2_normalize(q_emb)

        if doc_embeddings is None:
            texts = [d.page_content for d in docs]
            doc_embeddings = self.embedding_model.encode(texts, batch_size=self.batch_size,
                                                         show_progress_bar=False, convert_to_numpy=True)
        if self.normalize_embeddings:
            doc_embeddings = self._l2_normalize(doc_embeddings)

        sims = np.dot(doc_embeddings, q_emb.T).reshape(-1)
        sims = (sims + 1.0) / 2.0  # normalize to 0–1
        # Round to 6 decimal places for deterministic thresholding across CPUs
        sims = np.round(sims, 6)

        return sorted(list(zip(docs, sims.tolist())), key=lambda x: x[1], reverse=True)

    # -------------------------
    # Contextual compression
    # -------------------------
    def _compress_document(self, question: str, doc, top_k: int = 3):
        text = doc.page_content
        sentences = self._split_sentences(text)

        logger.info(f"Splitting into {len(sentences)} sentences for compression.")

        if not sentences:
            return doc

        q_emb = self.embedding_model.encode([question], show_progress_bar=False, convert_to_numpy=True)
        sent_embs = self.embedding_model.encode(sentences, batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True)

        if self.normalize_embeddings:
            q_emb = self._l2_normalize(q_emb)
            sent_embs = self._l2_normalize(sent_embs)

        sims = np.dot(sent_embs, q_emb.T).reshape(-1)

        # Log top sentences
        idx_scores = list(enumerate(sims))
        idx_scores_sorted = sorted(idx_scores, key=lambda x: x[1], reverse=True)
        for i, (idx, score) in enumerate(idx_scores_sorted[:top_k]):
            logger.info(f"[Compression Sentence #{i+1}] Score={score:.4f} Sentence={sentences[idx][:200]}")

        top_idx = [i for i, _ in idx_scores_sorted[:top_k]]
        top_idx.sort()

        compressed_text = " ".join([sentences[i] for i in top_idx]).strip()

        compressed_doc = type(doc)(
            page_content=compressed_text,
            metadata={**getattr(doc, "metadata", {})}
        )
        return compressed_doc

    # -------------------------
    # Utilities
    # -------------------------
    @staticmethod
    def _minmax_normalize(arr):
        mn, mx = arr.min(), arr.max()
        return (arr - mn) / (mx - mn + 1e-12)

    @staticmethod
    def _l2_normalize(x):
        denom = np.linalg.norm(x, axis=1, keepdims=True)
        denom[denom == 0] = 1e-12
        return x / denom

    @staticmethod
    def _split_sentences(text: str):
        parts = re.split(r'(?<=[\.\?\!])\s+', text)
        return [p.strip() for p in parts if p.strip()]

    @staticmethod
    def _normalize_text(text: str) -> str:
        return re.sub(r"\s+", " ", (text or "").lower()).strip()

    @staticmethod
    def _keyword_tokens(text: str) -> List[str]:
        return [
            token for token in re.findall(r"[a-zA-Z0-9]+", (text or "").lower())
            if len(token) >= 3
        ]

    def exact_match_score(self, query: str, content: str) -> float:
        normalized_query = self._normalize_text(query)
        normalized_content = self._normalize_text(content)
        if not normalized_query or not normalized_content:
            return 0.0

        score = 0.0
        if normalized_query in normalized_content:
            score += 3.0

        query_tokens = self._keyword_tokens(query)
        if query_tokens:
            unique_tokens = list(dict.fromkeys(query_tokens))
            matched = sum(1 for token in unique_tokens if token in normalized_content)
            score += matched / len(unique_tokens)

            long_tokens = [token for token in unique_tokens if len(token) >= 6]
            if long_tokens:
                matched_long = sum(1 for token in long_tokens if token in normalized_content)
                score += matched_long / len(long_tokens)

        return round(score, 4)
class ConversationManager:
    """Manages conversation history with model-aware token limits"""
    
    MODEL_LIMITS = {
        "gemini": 32768,      # Gemini 1.5 Flash (Gemma 4B)
    }
    
    # 
    #     Args:
    #         llm_type: "gemini" for Gemma 4B via Gemini API
    #         reserve_tokens: Tokens to reserve for system prompt + retrieved docs + response
    #     
    def __init__(self, llm_type: str = "gemini", reserve_tokens: int = 8000):
        if llm_type not in self.MODEL_LIMITS:
            logger.warning(f"Unknown llm_type: {llm_type}. Defaulting to 'gemini'.")
            llm_type = "gemini"
        
        self.llm_type = llm_type
        self.max_context = self.MODEL_LIMITS[llm_type]
        self.reserve_tokens = reserve_tokens
        
        # Available tokens for conversation history
        self.available_for_history = self.max_context - reserve_tokens
        
        self.history: List[Dict[str, str]] = []
        
        # Initialize tokenizer
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except Exception as e:
            logger.warning(f"Could not load tiktoken: {e}. Using character-based fallback.")
            self.tokenizer = None
        
        
        logger.info(f"ConversationManager initialized: {self.llm_type}, "
                   f"max={self.max_context}, available_for_history={self.available_for_history}")
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        if self.tokenizer:
            return len(self.tokenizer.encode(text))
        else:
            # Fallback: rough estimation (1 token ≈ 4 characters)
            return len(text) // 4
    
    def count_messages_tokens(self, messages: List[Dict[str, str]]) -> int:
        """Count tokens in message list"""
        total = 0
        for msg in messages:
            # Count content tokens
            total += self.count_tokens(msg["content"])
            # Add overhead for message formatting (~4 tokens per message)
            total += 4
        return total
    
    def add_exchange(self, user_message: str, assistant_message: str):
        """Add a Q&A pair to history with automatic truncation"""
        # Add new messages
        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": assistant_message})
        
        # Truncate if needed
        self._truncate_to_fit()
    
    def _truncate_to_fit(self):
        """Remove oldest messages until history fits in available token budget"""
        current_tokens = self.count_messages_tokens(self.history)
        
        # Keep removing oldest Q&A pairs until we fit
        while current_tokens > self.available_for_history and len(self.history) > 2:
            # Remove oldest Q&A pair (first 2 messages)
            removed = self.history[:2]
            self.history = self.history[2:]
            
            removed_tokens = self.count_messages_tokens(removed)
            current_tokens -= removed_tokens
            
            logger.info(f"Truncated conversation: removed {removed_tokens} tokens, "
                       f"remaining={current_tokens}/{self.available_for_history}")
        
        # Log if we're getting close to limit
        if current_tokens > self.available_for_history * 0.8:
            pairs = len(self.history) // 2
            logger.warning(f"Conversation history at 80% capacity: {current_tokens} tokens, {pairs} pairs")
    
    def get_history(self) -> List[Dict[str, str]]:
        """Get current conversation history"""
        return self.history.copy()

    def set_history(self, messages: List[Dict[str, str]]):
        """Set history from external message list, ensuring token limits are respected"""
        self.history = []
        for msg in messages:
            if msg.get("role") in ["user", "assistant"]:
                self.history.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })
        self._truncate_to_fit()
    
    def get_history_tokens(self) -> int:
        """Get current token count of history"""
        return self.count_messages_tokens(self.history)
    
    def clear(self):
        """Clear conversation history"""
        self.history = []
        logger.info("Conversation history cleared")
    
    def get_stats(self) -> Dict:
        """Get conversation statistics"""
        pairs = len(self.history) // 2
        tokens = self.count_messages_tokens(self.history)
        
        return {
            "total_exchanges": pairs,
            "history_tokens": tokens,
            "available_tokens": self.available_for_history,
            "utilization_percent": round((tokens / self.available_for_history) * 100, 1),
            "model": self.llm_type,
            "max_context": self.max_context
        }
#sentence-transformers/all-mpnet-base-v2
class PDFExtractor:
    """Handles PDF extraction with layout preservation"""
    
    def __init__(self):
        self.header_footer_margin = 50
        self.min_text_length = 50
        self.heading_font_threshold = 13
    
    def extract_pdf(self, pdf_path: str) -> List[Dict]:
        """
        Extract content from PDF with structure preservation
        Returns: List of content blocks with metadata
        """
        try:
            content_blocks = self._extract_with_layout(pdf_path)
            
            if not content_blocks:
                logger.warning(f"Layout extraction failed, using fallback for {pdf_path}")
                content_blocks = self._fallback_extraction(pdf_path)
            
            # Merge small adjacent blocks
            content_blocks = self._merge_blocks(content_blocks)
            
            return content_blocks
        
        except Exception as e:
            logger.error(f"PDF extraction failed for {pdf_path}: {e}")
            return []
    
    def _extract_with_layout(self, pdf_path: str) -> List[Dict]:
        """Extract text with layout and structure preservation"""
        doc = fitz.open(pdf_path)
        all_content = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_height = page.rect.height
            
            # Get text blocks with layout info
            blocks = page.get_text("dict")["blocks"]
            
            for block in blocks:
                if "lines" not in block:
                    continue
                
                bbox = block["bbox"]
                
                # Skip headers and footers
                if (bbox[1] < self.header_footer_margin or 
                    bbox[3] > page_height - self.header_footer_margin):
                    continue
                
                # Extract text and font information
                text_lines = []
                font_sizes = []
                
                for line in block["lines"]:
                    line_text = ""
                    for span in line["spans"]:
                        line_text += span["text"]
                        font_sizes.append(span["size"])
                    
                    if line_text.strip():
                        text_lines.append(line_text.strip())
                
                if not text_lines:
                    continue
                
                text = " ".join(text_lines)
                
                if len(text.strip()) < self.min_text_length:
                    continue
                
                # Detect headings by font size
                avg_font_size = np.mean(font_sizes) if font_sizes else 11
                content_type = "heading" if avg_font_size > self.heading_font_threshold else "paragraph"
                
                all_content.append({
                    "text": text,
                    "page": page_num + 1,
                    "type": content_type,
                    "bbox": bbox
                })
            
            # Extract tables separately
            tables = self._extract_tables(page, page_num + 1)
            all_content.extend(tables)
        
        doc.close()
        return all_content
    
    def _extract_tables(self, page, page_num: int) -> List[Dict]:
        """Extract tables from page using PyMuPDF"""
        tables = []
        
        try:
            tabs = page.find_tables()
            
            for i, table in enumerate(tabs):
                df = table.to_pandas()
                
                if df.empty:
                    continue
                
                table_text = f"Table {i+1}:\n{df.to_string(index=False)}"
                
                tables.append({
                    "text": table_text,
                    "page": page_num,
                    "type": "table",
                    "bbox": table.bbox
                })
        
        except Exception as e:
            logger.debug(f"Table extraction failed on page {page_num}: {e}")
        
        return tables
    
    def _fallback_extraction(self, pdf_path: str) -> List[Dict]:
        """Simple fallback if advanced extraction fails"""
        doc = fitz.open(pdf_path)
        content = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            
            if text.strip():
                content.append({
                    "text": text.strip(),
                    "page": page_num + 1,
                    "type": "text"
                })
        
        doc.close()
        return content
    
    def _merge_blocks(self, content_blocks: List[Dict]) -> List[Dict]:
        """Merge small adjacent blocks on same page"""
        if not content_blocks:
            return []
        
        merged = []
        current_block = None
        
        for block in content_blocks:
            # Always keep tables separate
            if block["type"] == "table":
                if current_block:
                    merged.append(current_block)
                    current_block = None
                merged.append(block)
                continue
            
            if current_block is None:
                current_block = block.copy()
                continue
            
            # Merge if same page and combined text not too long
            if (block["page"] == current_block["page"] and 
                len(current_block["text"]) + len(block["text"]) < 800):
                current_block["text"] += " " + block["text"]
            else:
                merged.append(current_block)
                current_block = block.copy()
        
        if current_block:
            merged.append(current_block)
        
        return merged
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalize extracted text"""
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\b\d{1,3}\s*$', '', text)
        text = re.sub(r'[^\w\s\.\,\:\;\-\(\)\[\]\"\'\%\$\#\@\!\?\/\&\+\=\*]', '', text)
        text = re.sub(r'\s+([.,;:!?)])', r'\1', text)
        text = re.sub(r'([(])\s+', r'\1', text)
        return text.strip()


class RAGPipeline2:
    """Main RAG pipeline for PDF question answering with Gemini API (Gemma 3 4B by default)."""
    def __init__(
        self,
        pdf_folder: str,
        index_file: str,
        model_params: dict,
        reserve_tokens: int = 8000,
    ):
        # Paths
        self.pdf_folder = pdf_folder
        self.index_file = index_file
        
        key = (
            model_params.get("google_api_key")
            or model_params.get("gemini_api_key")
            or (model_params.get("gemini_api_keys") or [None])[0]
        )
        if not key:
            raise ValueError("model_params['google_api_key'] is required")
        self.google_api_key = key
        masked_key = f"{key[:4]}...{key[-4:]}" if len(key) > 8 else "****"
        print(f"[Marsh Thinking] Initialized with Google Gemini API Key ({masked_key})")
        
        # Initialize Gemini model routing. Fast uses the base model; Thinking can use a larger model.
        self.model_name = model_params.get("gemini_model") or model_params.get("model_name", "models/gemma-3-4b-it")
        self.fast_model_name = model_params.get("fast_gemini_model", self.model_name)
        self.thinking_model_name = model_params.get("thinking_gemini_model", "gemma-3-12b-it")
        self._request_context = threading.local()
        
        # Create generative model - NOT using tools parameter for Gemma manual loop
        # Enforce determinism with temperature 0.0
        # Added safety settings to prevent false positives when analyzing environmental policy/penalties
        self.safety_settings = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ]
        
        self.llm_client = genai.GenerativeModel(
            model_name=self.fast_model_name,
            generation_config={
                # ── DETERMINISM LOCK ──────────────────────────────────────────
                # temperature=0.0 + top_k=1 + top_p=1.0 → pure greedy decoding.
                # The model ALWAYS picks the single highest-probability token.
                # This guarantees byte-for-byte identical answers across any
                # device, browser, OS, or session for the same conversation state.
                "temperature": 0.0,
                "top_p": 1.0,           # disable nucleus sampling
                "top_k": 1,             # greedy: always pick #1 token
                "max_output_tokens": 4500,  # allow detailed, comprehensive answers
            },
            safety_settings=self.safety_settings
        )
        self.generation_config = {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "max_output_tokens": 4500,
        }
        
        self.last_retrieved_docs = []
        self._state_lock = threading.Lock()
        
        logger.info(
            f"Initialized Deterministic Gemini model routing: fast={self.fast_model_name}, "
            f"thinking={self.thinking_model_name}"
        )
        
        # Initialize conversation manager for Gemini
        self.conversation_manager = ConversationManager(
            llm_type="gemini",
            reserve_tokens=reserve_tokens
        )
        
        # Initialize tool executor (will be set after retrievers are built)
        self.tool_executor = None
        
        # Models
        self.embedding_model = get_cached_embedding_model()
        # create relevance checker
        self.relevance_checker = RelevanceChecker(
            embedding_model=self.embedding_model,
            cross_encoder_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
            threshold=0.68,
            min_docs=2,
            max_docs=8,
            # LOCKED False: sentence-level compression uses cosine similarity
            # comparisons that can reorder in floating-point edge cases → non-deterministic.
            enable_compression=False,
            compression_top_sentences=3
        )
        
        self.pdf_extractor = PDFExtractor()
        
        # Text splitter
        # self.text_splitter = RecursiveCharacterTextSplitter(
        #     chunk_size=700,
        #     chunk_overlap=150,
        #     length_function=len,
        #     separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
        #     is_separator_regex=False,
        # )

        #Simple sliding window chunker.
        # from langchain_text_splitters import CharacterTextSplitter

        # self.text_splitter = CharacterTextSplitter(
        #     chunk_size=512,
        #     chunk_overlap=50,
        #     separator="\n\n",   
        # )

        #Simple fixed length chunker.
        # from langchain_text_splitters import CharacterTextSplitter

        # self.text_splitter = CharacterTextSplitter(
        #     chunk_size=512,
        #     chunk_overlap=0,
        #     separator="\n\n",   
        # )

        #Semantic-ish chunker.
        self.text_splitter = SemanticChunker(
            embedding_model=self.embedding_model,
            base_chunk_size=512,
            base_overlap=50,
            sim_threshold=0.85,
        )
        """The Semantica actually worked better than the sliding window chunker."""
        """Fixed length is shape. But it migth not be good to pick up on context."""
        """Sliding window chunker actually made it better. I'll have to tweak more with the chunk_size and chunk_overlap."""
        """When I checked the chunks found in recursive splitter it did have the required texts, but the recursive splitter
           seems to split them at random points leading to a losss of context."""
        
        # Storage
        self.documents = []
        self.embeddings = None
        self.faiss_retriever = None
        self.bm25_retriever = None
        self.hybrid_retriever = None
    
    def build_index(self, progress_callback=None, status_callback=None):
        """Build index from PDFs in folder"""
        # Deterministic: sort file names to ensure identical indexing on all machines
        pdf_files = sorted([f for f in os.listdir(self.pdf_folder) if f.lower().endswith(".pdf")])
        
        if not pdf_files:
            raise ValueError("No PDF files found in folder")
        
        all_documents = []
        
        for i, pdf_file in enumerate(pdf_files):
            if status_callback:
                status_callback(f"Processing: {pdf_file} ({i+1}/{len(pdf_files)})")
            
            pdf_path = os.path.join(self.pdf_folder, pdf_file)
            
            try:
                # Extract content blocks
                content_blocks = self.pdf_extractor.extract_pdf(pdf_path)
                
                # Create smart chunks
                documents = self._create_chunks(content_blocks, pdf_file)
                all_documents.extend(documents)
                
                logger.info(f"Extracted {len(documents)} chunks from {pdf_file}")
            
            except Exception as e:
                logger.error(f"Failed to process {pdf_file}: {e}")
                continue
            
            if progress_callback:
                progress_callback((i + 1) / len(pdf_files))
        
        if not all_documents:
            raise ValueError("No content extracted from PDFs")
        
        if status_callback:
            status_callback(f"Encoding {len(all_documents)} chunks...")
        
        # Encode documents
        texts = [doc.page_content for doc in all_documents]
        embeddings = self.embedding_model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        
        # Build retrievers
        self._build_retrievers(all_documents, texts, embeddings)
        
        # Save index
        self.documents = all_documents
        self.embeddings = embeddings
        self._save_index()
        
        if status_callback:
            status_callback(f"✅ Indexed {len(all_documents)} chunks from {len(pdf_files)} PDFs")
        
        return len(all_documents)
    
    def _create_chunks(self, content_blocks: List[Dict], pdf_name: str) -> List[Document]:
        """Create smart chunks from content blocks"""
        documents = []
        
        for block in content_blocks:
            text = self.pdf_extractor.clean_text(block["text"])
            
            if len(text) < 50:
                continue
            
            # Keep tables and short content as single chunks
            if block["type"] == "table" or len(text) < 600:
                documents.append(Document(
                    page_content=text,
                    metadata={
                        "source": pdf_name,
                        "page": block["page"],
                        "type": block["type"]
                    }
                ))
            else:
                # Split long content
                chunks = self.text_splitter.split_text(text)
                
                for i, chunk in enumerate(chunks):
                    documents.append(Document(
                        page_content=chunk,
                        metadata={
                            "source": pdf_name,
                            "page": block["page"],
                            "type": block["type"],
                            "chunk_index": i,
                            "total_chunks": len(chunks)
                        }
                    ))
        
        return documents
    
    def _build_retrievers(self, documents: List[Document], texts: List[str], embeddings: np.ndarray):
        """Build FAISS and BM25 retrievers"""
        # FAISS retriever
        faiss_index = FAISS.from_embeddings(
            text_embeddings=list(zip(texts, embeddings)),
            embedding=lambda x: self.embedding_model.encode(x, normalize_embeddings=True),
            metadatas=[doc.metadata for doc in documents]
        )
        self.faiss_retriever = faiss_index.as_retriever(search_kwargs={"k": 30})
        
        # BM25 retriever
        self.bm25_retriever = BM25Retriever.from_documents(documents)
        self.bm25_retriever.k = 30
        
        # Hybrid retriever
        self.hybrid_retriever = EnsembleRetriever(
            retrievers=[self.faiss_retriever, self.bm25_retriever],
            weights=[0.85, 0.15]
        )
        
        # Initialize tool executor
        from gemini_tools import ToolExecutor
        self.tool_executor = ToolExecutor(self)
        logger.info("ToolExecutor initialized for RAGPipeline2")
    
    def _save_index(self):
        """Save index to disk"""
        with open(self.index_file, "wb") as f:
            pickle.dump({
                "documents": self.documents,
                "embeddings": self.embeddings,
                "model": "sentence-transformers/all-mpnet-base-v2"
            }, f)
    
    def load_index(self):
        """Load existing index from disk (supports single file or list of files) using cache"""
        index_files = self.index_file if isinstance(self.index_file, list) else [self.index_file]
        
        docs_and_rets = get_cached_retrievers(tuple(index_files), k=30)
        
        if docs_and_rets[0] is None:
            logger.error("No index files were loaded successfully")
            return False
            
        self.documents, self.embeddings, self.faiss_retriever, self.bm25_retriever = docs_and_rets
        
        # Hybrid retriever
        self.hybrid_retriever = EnsembleRetriever(
            retrievers=[self.faiss_retriever, self.bm25_retriever],
            weights=[0.85, 0.15]
        )
        
        # Initialize tool executor
        from gemini_tools import ToolExecutor
        self.tool_executor = ToolExecutor(self)
        logger.info("ToolExecutor initialized directly from cache for RAGPipeline2")
        
        logger.info(f"Loaded merged index with {len(self.documents)} chunks from {len(index_files)} files (Cached)")
        return True
    
    def _normalize_query(self, question: str) -> str:
        """
        Canonical query preprocessing: strips filler words so that semantically
        identical questions from different typings are normalized before retrieval.
        Only used for retrieval; the original question is still fed to the LLM.
        """
        q = question.strip()
        # Remove common filler prefixes that add no retrieval signal
        filler_patterns = [
            r'^(?:please|kindly)\s+',
            r'^(?:can you|could you|would you|will you)\s+',
            r'^(?:tell me|explain|describe|show me|give me|provide)\s+(?:about\s+|me\s+)?',
            r'^(?:what is|what are|what were|what was)\s+',
            r'^(?:how does|how do|how can|how to)\s+',
            r'^(?:i want to know|i need to know|i would like to know)\s+',
        ]
        q_lower = q.lower()
        for pattern in filler_patterns:
            q_lower = re.sub(pattern, '', q_lower, flags=re.IGNORECASE).strip()
        # Return the cleaned lowercase version for retrieval queries
        return q_lower if q_lower else q.lower()

    def _expand_queries(self, question: str) -> List[str]:
        """
        Generate multiple canonical phrasings of the same question.
        This guarantees that semantically identical questions asked in different
        ways from different users always surface the same chunks via RRF fusion.
        """
        base = question.strip()
        normalized = self._normalize_query(base)

        # Template expansions that cover common rephrasing patterns
        expansions = [
            normalized,                                    # normalized base
            base,                                          # original verbatim
            f"definition of {normalized}",                 # definitional framing
            f"{normalized} policy regulations rules",      # policy framing
            f"{normalized} penalties fines violations",    # enforcement framing
        ]
        # Deduplicate while preserving order
        seen, unique = set(), []
        for q in expansions:
            q_stripped = q.strip().lower()
            if q_stripped and q_stripped not in seen:
                seen.add(q_stripped)
                unique.append(q.strip())
        return unique[:4]  # max 4 to avoid over-retrieval latency

    @staticmethod
    def _is_definition_query(question: str) -> bool:
        q = (question or "").strip().lower()
        patterns = (
            "what is ",
            "what are ",
            "define ",
            "definition of ",
            "meaning of ",
            "what does ",
        )
        return any(q.startswith(pattern) for pattern in patterns)

    @staticmethod
    def _definition_subject(question: str) -> str:
        q = (question or "").strip()
        subject = re.sub(
            r"^(?:what is|what are|define|definition of|meaning of|what does)\s+",
            "",
            q,
            flags=re.IGNORECASE,
        )
        subject = re.sub(r"\s+(?:mean|means)\??$", "", subject, flags=re.IGNORECASE)
        return subject.strip(" ?.:;,-")

    @staticmethod
    def _split_sentences_for_exact_match(text: str) -> List[str]:
        parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
        return [part.strip() for part in parts if part.strip()]

    def _extract_exact_definition_candidates(
        self,
        question: str,
        docs: List[Document],
    ) -> List[Tuple[Document, str, float]]:
        subject = self._definition_subject(question)
        if not subject:
            return []

        subject_lower = subject.lower()
        subject_tokens = [token for token in re.findall(r"[a-zA-Z0-9]+", subject_lower) if len(token) >= 3]
        candidates: List[Tuple[Document, str, float]] = []

        for doc in docs or []:
            for sentence in self._split_sentences_for_exact_match(getattr(doc, "page_content", "")):
                sentence_lower = sentence.lower()
                if subject_lower not in sentence_lower and not all(token in sentence_lower for token in subject_tokens[:2]):
                    continue

                score = 0.0
                if subject_lower in sentence_lower:
                    score += 3.0
                if any(phrase in sentence_lower for phrase in (" is ", " are ", " refers to ", " means ", " defined as ")):
                    score += 2.0
                token_hits = sum(1 for token in subject_tokens if token in sentence_lower)
                if subject_tokens:
                    score += token_hits / len(subject_tokens)
                if len(sentence) <= 320:
                    score += 0.5

                candidates.append((doc, sentence.strip(), round(score, 4)))

        candidates.sort(key=lambda item: item[2], reverse=True)
        return candidates[:5]

    def _build_exact_definition_answer(
        self,
        question: str,
        candidates: List[Tuple[Document, str, float]],
    ) -> Optional[str]:
        if not candidates:
            return None

        doc, sentence, _ = candidates[0]
        meta = getattr(doc, "metadata", {}) or {}
        source = meta.get("source", "Unknown")
        page = meta.get("page", "?")
        cleaned_sentence = re.sub(r"\s+", " ", sentence).strip()
        return f"{cleaned_sentence} [{source}, Page {page}]"

    def _build_definition_not_found_answer(
        self,
        question: str,
        docs: List[Document],
    ) -> str:
        subject = self._definition_subject(question) or "this term"
        if docs:
            meta = getattr(docs[0], "metadata", {}) or {}
            source = meta.get("source", "Unknown")
            page = meta.get("page", "?")
            return (
                f"I could not find an explicit definition for {subject} in the retrieved documents. "
                f"The closest source checked was [{source}, Page {page}]."
            )
        return f"I could not find an explicit definition for {subject} in the available documents."

    @staticmethod
    def _is_explanatory_fast_query(question: str) -> bool:
        q = (question or "").strip().lower()
        patterns = (
            "what are ",
            "describe ",
            "explain ",
            "tell me about ",
            "how does ",
            "how do ",
            "what happens ",
            "what is the role of ",
            "what is the importance of ",
        )
        return any(q.startswith(pattern) for pattern in patterns)

    @staticmethod
    def _is_descriptive_thinking_query(question: str) -> bool:
        q = (question or "").strip().lower()
        descriptive_starts = (
            "what are ",
            "describe ",
            "explain ",
            "tell me about ",
            "how does ",
            "how do ",
            "why ",
            "what is the role of ",
            "what is the importance of ",
        )
        descriptive_tokens = (
            " impacts ",
            " benefits ",
            " challenges ",
            " causes ",
            " process ",
            " framework ",
            " strategy ",
            " compare ",
            " difference ",
        )
        return any(q.startswith(pattern) for pattern in descriptive_starts) or any(
            token in f" {q} " for token in descriptive_tokens
        )

    @staticmethod
    def _tool_documents_to_langchain_docs(tool_result: Optional[Dict]) -> List[Document]:
        docs = []
        for item in (tool_result or {}).get("documents", []) or []:
            docs.append(
                Document(
                    page_content=str(item.get("content", "")),
                    metadata={
                        "source": item.get("source", "Unknown"),
                        "page": item.get("page", "?"),
                        "type": item.get("type", "text"),
                    },
                )
            )
        return docs

    def _generate_fast_agentic_answer(
        self,
        question: str,
        answer_style_guidance: str,
        target_word_count: str,
        deep_research: bool = False,
    ) -> Optional[Tuple[str, List[Document]]]:
        if self.tool_executor is None:
            return None

        document_list_result = self.tool_executor.execute_tool("get_document_list", {})
        retrieve_top_k = 16 if deep_research else 12
        specific_top_k = 10 if deep_research else 8
        max_sources_to_search = 3 if deep_research else 1
        max_docs_to_verify = 6 if deep_research else 3
        retrieve_result = self.tool_executor.execute_tool(
            "retrieve_documents",
            {"query": question, "top_k": retrieve_top_k},
        )
        retrieved_docs = self._tool_documents_to_langchain_docs(retrieve_result)
        if not retrieved_docs:
            return None

        retrieved_items = retrieve_result.get("documents") or []
        best_source = str((retrieved_items or [{}])[0].get("source", "")).strip()
        candidate_sources: List[str] = []
        for item in retrieved_items:
            source_name = str(item.get("source", "")).strip()
            if source_name and source_name not in candidate_sources:
                candidate_sources.append(source_name)
            if len(candidate_sources) >= max_sources_to_search:
                break

        specific_docs: List[Document] = []
        for source_name in candidate_sources:
            specific_result = self.tool_executor.execute_tool(
                "search_specific_document",
                {"document_name": source_name, "query": question, "top_k": specific_top_k},
            )
            for doc in self._tool_documents_to_langchain_docs(specific_result):
                doc_source = str((getattr(doc, "metadata", {}) or {}).get("source", "")).strip()
                doc_page = str((getattr(doc, "metadata", {}) or {}).get("page", "?")).strip()
                doc_key = (doc_source, doc_page, doc.page_content)
                if not any(
                    (
                        str((getattr(existing, "metadata", {}) or {}).get("source", "")).strip(),
                        str((getattr(existing, "metadata", {}) or {}).get("page", "?")).strip(),
                        existing.page_content,
                    ) == doc_key
                    for existing in specific_docs
                ):
                    specific_docs.append(doc)

        evidence_docs = specific_docs + [
            doc for doc in retrieved_docs
            if not any(
                (
                    str((getattr(existing, "metadata", {}) or {}).get("source", "")).strip(),
                    str((getattr(existing, "metadata", {}) or {}).get("page", "?")).strip(),
                    existing.page_content,
                ) == (
                    str((getattr(doc, "metadata", {}) or {}).get("source", "")).strip(),
                    str((getattr(doc, "metadata", {}) or {}).get("page", "?")).strip(),
                    doc.page_content,
                )
                for existing in specific_docs
            )
        ]
        if not evidence_docs:
            return None

        verify_results = []
        verification_evidence = []
        for doc in evidence_docs[:max_docs_to_verify]:
            statement = self._first_sentences(doc.page_content, max_sentences=1)
            if not statement:
                continue
            source_hint = str((getattr(doc, "metadata", {}) or {}).get("source", best_source))
            verify_result = self.tool_executor.execute_tool(
                "verify_answer",
                {"statement": statement, "source_hint": source_hint},
            )
            verify_results.append(verify_result)
            if str(verify_result.get("verdict", "")).lower() == "supported":
                verification_evidence.append((doc, verify_result))

        minimum_supported_verifications = 2 if deep_research else 1
        if len(verification_evidence) < minimum_supported_verifications:
            return (
                self._build_fallback_answer(
                    question=question,
                    context_docs=evidence_docs,
                    is_informative=False,
                    target_word_count=target_word_count,
                    failure_reason="fast agent verification was insufficient",
                ),
                evidence_docs[:4],
            )

        verified_docs = [doc for doc, _ in verification_evidence]
        best_verify_result = verification_evidence[0][1]
        key_findings = "; ".join(
            self._first_sentences(doc.page_content, max_sentences=1) for doc in verified_docs[:4]
        )
        structure_sections = ["## Answer", "## Key Points", "**Sources Used:**"]
        if deep_research:
            structure_sections.insert(1, "## Context")
        if any(
            token in question.lower()
            for token in ["compare", "difference", "versus", "vs", "types", "categories", "penalties", "zones", "dates"]
        ):
            structure_sections.insert(2, "## Comparison Table")
        plan_result = self.tool_executor.execute_tool(
            "plan_answer_structure",
            {
                "question": question,
                "key_findings": key_findings,
                "proposed_sections": structure_sections,
                "identified_intent": "Informative" if deep_research else "Direct",
                "target_word_count": target_word_count,
            },
        )

        evidence_lines = []
        for idx, doc in enumerate(verified_docs[:5] if deep_research else verified_docs[:4], 1):
            meta = getattr(doc, "metadata", {}) or {}
            evidence_lines.append(
                f"{idx}. [{meta.get('source', 'Unknown')}, Page {meta.get('page', '?')}] {doc.page_content[:500]}"
            )

        context_rule = "- Add a short context/explanation section before the key facts.\n" if deep_research else ""
        prompt = (
            f"You are Marsh Fast{' Deep Research' if deep_research else ''}. Use only the verified evidence below. "
            "Do not add any fact not stated in the evidence. "
            "If evidence is insufficient, say so directly.\n\n"
            "Output rules:\n"
            "- Start with a short direct answer.\n"
            "- Then use a small bullet list for key facts.\n"
            f"{context_rule}"
            "- If the question is comparative, categorical, or involves dates, penalties, zones, or multiple items, include a markdown table.\n"
            "- End with a short 'Sources Used' section.\n"
            "- Keep the answer clear, compact, and well-structured.\n\n"
            f"Question: {question}\n"
            f"Preferred style: {answer_style_guidance}\n"
            f"Target length: {target_word_count}\n"
            f"Research profile: {'deep research for descriptive/informative Fast questions' if deep_research else 'standard Fast answer'}\n"
            f"Document inventory status: {document_list_result.get('message', '')}\n"
            f"Verification verdict: {str(best_verify_result.get('verdict', '')).lower()}\n"
            f"Verification message: {best_verify_result.get('message', '')}\n"
            f"Planned structure: {plan_result.get('planned_sections', [])}\n\n"
            "Evidence:\n"
            + "\n".join(evidence_lines)
            + "\n\nAnswer with citations in the form [Document, Page X]."
        )
        answer = self._safe_generate_content(prompt, model_name=self.fast_model_name)
        return self._strip_react_trace(answer), verified_docs[:4]

    def _rrf_fuse(self, ranked_lists: List[List[Document]], k: int = 60) -> List[Document]:
        """
        Reciprocal Rank Fusion: combine multiple ranked lists of documents.
        Each document's fused score = sum(1 / (k + rank_i)) across all lists.
        Deterministic: RRF score is purely arithmetic, no randomness.
        """
        scores: Dict[str, Dict] = {}
        for ranked in ranked_lists:
            for rank, doc in enumerate(ranked, start=1):
                key = doc.page_content  # use content as identity
                if key not in scores:
                    scores[key] = {'doc': doc, 'score': 0.0}
                # Use 6 decimal places for RRF arithmetic stability
                scores[key]['score'] = round(scores[key]['score'] + 1.0 / (k + rank), 6)
        sorted_items = sorted(scores.values(), key=lambda x: x['score'], reverse=True)
        return [item['doc'] for item in sorted_items]

    def _expand_and_retrieve(self, question: str, top_k: int = 15) -> List[Document]:
        """
        Multi-query retrieval with RRF fusion.
        Runs retrieval for each query expansion and merges results so that
        the same document surfaces regardless of how the question was phrased.
        """
        from concurrent.futures import ThreadPoolExecutor
        
        queries = self._expand_queries(question)
        logger.info(f"Multi-query retrieval: {len(queries)} query variants (Parallel)")

        all_ranked_lists = []
        unique_queries = list(dict.fromkeys([q.lower() for q in queries])) # dedupe
        
        def _get_docs(q):
            try:
                msg = f"  Query variant '{q[:60]}'"
                docs = self.hybrid_retriever.invoke(q)
                if docs:
                    logger.info(f"{msg} returned {len(docs)} docs")
                    return docs
            except Exception as e:
                logger.warning(f"Retrieval failed for query variant '{q}': {e}")
            return []

        # Run retrievals in parallel
        with ThreadPoolExecutor(max_workers=len(unique_queries)) as executor:
            results = list(executor.map(_get_docs, unique_queries))
        
        all_ranked_lists = [r for r in results if r]

        if not all_ranked_lists:
            return []

        # Fuse all ranked lists via RRF
        fused = self._rrf_fuse(all_ranked_lists)
        logger.info(f"RRF fusion produced {len(fused)} unique docs from {len(all_ranked_lists)} query variants")
        return fused[:top_k * 3]  # return a generous pool for re-ranking

    def query_with_sources(
        self,
        question: str,
        top_k: int = 15,
        mode: str = "thinking",
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[str, List[Document]]:
        """Process a query and return both the answer and the retrieved source documents."""
        if self.hybrid_retriever is None:
            raise ValueError("Index not loaded. Call load_index() or build_index() first.")

        # Ensure top_k is int
        try:
            top_k = int(top_k)
        except (ValueError, TypeError):
            top_k = 15
        mode_name = (mode or "thinking").lower()
        self._set_active_request_model(self._model_for_mode(mode_name))
        retrieval_top_k = max(top_k, 18 if mode_name == "fast" else top_k)

        # ── STEP 1: Multi-query retrieval with RRF fusion ─────────────────────
        retrieved_docs = self._expand_and_retrieve(question, top_k=retrieval_top_k)

        # ── STEP 2: Re-rank fused pool with CrossEncoder ──────────────────────
        top_docs = retrieved_docs[:retrieval_top_k * 2] if retrieved_docs else []
        filtered = self.relevance_checker.filter_documents(question, top_docs)
        rescored_filtered = []
        for doc, score in filtered:
            exact_score = self.relevance_checker.exact_match_score(question, doc.page_content)
            combined_score = round(float(score) + (exact_score * 0.45), 6)
            rescored_filtered.append((doc, score, exact_score, combined_score))
        rescored_filtered.sort(key=lambda item: (item[3], item[1], item[2]), reverse=True)
        filtered_docs = [d for d, _, _, _ in rescored_filtered]

        # Capture filtered_docs for UI references
        with self._state_lock:
            self.last_retrieved_docs = filtered_docs

        if mode_name == "fast" and self._is_definition_query(question):
            definition_candidates = self._extract_exact_definition_candidates(question, filtered_docs or top_docs)
            exact_definition = self._build_exact_definition_answer(question, definition_candidates)
            if exact_definition:
                logger.info("Fast mode returned an exact definition sentence from retrieved documents.")
                exact_docs = [doc for doc, _, _ in definition_candidates[:3]]
                return exact_definition, exact_docs
            logger.info("Fast mode definition query found no explicit definition sentence; refusing to infer.")
            return self._build_definition_not_found_answer(question, filtered_docs or top_docs), (filtered_docs or top_docs)[:3]

        # ── STEP 3: Generate answer via deep research ReAct loop ──────────────
        fast_explanatory = mode_name == "fast" and self._is_explanatory_fast_query(question)
        thinking_descriptive = mode_name == "thinking" and self._is_descriptive_thinking_query(question)
        is_informative = thinking_descriptive
        target_word_count = (
            "300-400" if thinking_descriptive
            else ("120-180" if mode_name == "thinking" else ("200-300" if fast_explanatory else "150-200"))
        )
        q_lower = question.lower()
        if any(k in q_lower for k in ["compare", "difference", "versus", "vs", "better than"]):
            answer_style_guidance = "comparative analysis with a table-first layout"
        elif any(k in q_lower for k in ["steps", "process", "how to", "procedure", "workflow"]):
            answer_style_guidance = "step-by-step guidance with ordered bullets"
        elif any(k in q_lower for k in ["list", "types", "categories", "examples"]):
            answer_style_guidance = "categorized bullet list with brief explanations"
        elif any(k in q_lower for k in ["law", "policy", "regulation", "act", "legal"]):
            answer_style_guidance = "policy or legal analysis with a summary table if useful"
        elif mode_name == "thinking" and not thinking_descriptive:
            answer_style_guidance = "direct factual answer that matches the question exactly"
        elif fast_explanatory:
            answer_style_guidance = "clear explanatory answer with short sections and descriptive bullets"
        else:
            answer_style_guidance = "structured analytical answer using the best format for the question"

        if mode_name == "fast":
            fast_agent_result = self._generate_fast_agentic_answer(
                question=question,
                answer_style_guidance=answer_style_guidance,
                target_word_count=target_word_count,
                deep_research=fast_explanatory,
            )
            if fast_agent_result is not None:
                logger.info("Fast mode answered through the code-driven agentic pipeline.")
                return fast_agent_result

        if mode_name == "thinking" and thinking_descriptive:
            augmented_question = (
                f"[RESEARCH DIRECTIVE: Provide a comprehensive, informative answer of {target_word_count} words. "
                f"Choose the response style according to the user's question: {answer_style_guidance}. "
                f"Use structured headings, bullets with explanations, tables where relevant, and cite all sources.] "
                f"{question}"
            )
        elif mode_name == "thinking":
            augmented_question = (
                f"[RESEARCH DIRECTIVE: Provide a direct, exact answer of {target_word_count} words. "
                f"Answer only what the user asked. Prefer the most explicit supported fact from the documents. "
                f"If the exact answer is not clearly stated, say that directly instead of expanding.] "
                f"{question}"
            )
        else:
            augmented_question = (
                f"[RESEARCH DIRECTIVE: Provide a concise but complete answer of {target_word_count} words. "
                f"Stay accurate, direct, and fully grounded in the cited sources.] "
                f"{question}"
            )

        full_answer = self._generate_answer(
            augmented_question,
            filtered_docs,
            history=history,
            mode_name=mode_name,
            is_informative=is_informative,
            target_word_count=target_word_count,
            answer_style_guidance=answer_style_guidance,
        )

        if history is None:
            self.conversation_manager.add_exchange(question, full_answer.strip())

        # Log conversation stats
        stats = self.conversation_manager.get_stats() if history is None else {
            "total_exchanges": (len(history or []) // 2) + 1
        }
        logger.info(f"Query complete. Total exchanges: {stats['total_exchanges']}")
        return full_answer, filtered_docs

    def query(
        self,
        question: str,
        top_k: int = 15,
        mode: str = "thinking",
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Compatibility wrapper that returns only the answer string."""
        answer, _ = self.query_with_sources(question, top_k=top_k, mode=mode, history=history)
        return answer


    def set_history(self, messages: List[Dict[str, str]]):
        """Synchronize conversation history"""
        self.conversation_manager.set_history(messages)

    def _generate_answer(
        self,
        question: str,
        context_docs: List[Document],
        history: Optional[List[Dict[str, str]]] = None,
        mode_name: str = "thinking",
        is_informative: bool = False,
        target_word_count: str = "300-400",
        answer_style_guidance: str = "structured analytical answer",
    ) -> str:
        """Generates answer using the Enhanced Manual ReAct Loop — Deep Research Mode (Non-streaming)"""

        thinking_mode = mode_name == "thinking"
        FEW_SHOT_EXAMPLE = """
Example Reasoning Cycle:
Question: What are the specific protection rules for the Muturajawela wetland?
Thought: I need to check the document list first to find the right document, then search within it.
Action: get_document_list({})
Observation: [get_document_list]: Available documents:
- National Wetland Policy: 156 chunks, 24 pages
- Muturajawela Management Plan: 88 chunks, 12 pages
Reflection: Confidence=4/10. I found the relevant doc. Searching now for protection rules within it.
Action: search_specific_document({"document_name": "Muturajawela Management Plan", "query": "protection rules conservation regulations zones"})
Observation: [search_specific_document]: SOURCE 1: Muturajawela Management Plan (Page 4) | Relevance: HIGH
Content: Section 2.1: Zone A is strictly protected. No construction or landfilling is allowed...
Reflection: Confidence=7/10. Found key rules. I must verify the key numerical/regulatory fact before final answer.
Action: verify_answer({"statement": "Zone A of Muturajawela prohibits construction and landfilling", "source_hint": "Muturajawela Management Plan"})
Observation: [verify_answer]: Verdict: SUPPORTED | Confidence: 9/10
Reflection: Confidence=9/10. Verified. Ready to write Final Answer with citations.
Final Answer:
According to the **Muturajawela Management Plan** (p. 4):
- **Zone A** is strictly protected — construction and landfilling are prohibited [Muturajawela Management Plan, p. 4]

**Sources Used:**
- Muturajawela Management Plan, p. 4
"""

        # ── DEEP RESEARCH SYSTEM PROMPT — ADAPTIVE MODE ────────────────────
        system_prompt = f"""You are 'Marsh Thinking', an elite AI research assistant specializing in Sri Lankan wetland conservation.
Your SINGLE most important duty is ACCURACY followed by ADAPTIVE VERBOSITY. You must deliver answers that match the user's specific intent while remaining 100% grounded in the knowledge base.

═══════════════════════════════════════════════════════════════
DEEP RESEARCH PROTOCOL — FOLLOW EXACTLY
═══════════════════════════════════════════════════════════════
1. START: Call get_document_list first when unsure which document to target.
2. MULTI-HOP: Run at least 2-3 targeted searches. Never answer from a single retrieval.
3. SPECIFICITY: Search for exact terms — Act numbers, section numbers, Rs. amounts, year enacted.
4. INTENT & STRUCTURE: After gathering evidence, call **plan_answer_structure**.
   - If you are in Thinking mode → set identified_intent to the answer type that best matches the user's question (for example: Comparative, Step-by-step, Informative, Policy Analysis, Checklist), and set target_word_count="{target_word_count}".
   - If you are in Fast mode → set identified_intent="Direct", target_word_count="{target_word_count}".
   - In this request, the preferred answer style is: {answer_style_guidance}.
{" 5. [THINKING DIRECT MODE]: The user asked a smaller or more specific question. Answer only the exact question, keep the answer tight, and refuse to pad with extra details not directly requested." if thinking_mode and not is_informative else (" 5. [DEEP RESEARCH]: You are in 'Comprehensive' mode. Explore every secondary detail and nuance." if thinking_mode else " 5. [EFFICIENT RESEARCH]: You are in 'Efficient' mode. Be concise but MUST remain 100% accurate. Use the full research budget, run targeted tool calls, and do not settle for partial info.")}
 6. VERIFY: Before Final Answer, you MUST call **verify_answer** for every key numerical, legal, or policy fact. NEVER provide a final answer without verifying your most critical claims.
 7. SELF-CRITIQUE: After 4+ tool calls, list confirmed facts vs. remaining gaps before completing. Avoid all hallucinations.
{" 8. FAST MODE ITERATION BUDGET: You have a 15-20 iteration budget. Use it to improve accuracy, not to answer early from weak evidence. Stop early only after the core facts are verified." if not thinking_mode else ""}
{" 9. FAST MODE TOOL RULE: A Fast mode answer is invalid unless the agent has used retrieval tools and at least one verify_answer call. Do not write Final Answer before that." if not thinking_mode else ""}

═══════════════════════════════════════════════════════════════
OUTPUT FORMAT — ADAPTIVE ARCHITECTURE
═══════════════════════════════════════════════════════════════
- **INTENT-DRIVEN LENGTH & ACCURACY**:
  - **Direct Intent**: (Target: 150-200 words). Provide a concise, factual answer. **ACCURACY IS PARAMOUNT**.
  - **Informative Intent**: (Target: 300-400 words). Provide a detailed analysis with headings and tables.
  - **CRITICAL**: Speed must NEVER come at the cost of correctness. If you cannot verify a fact, state that it is not found in the documents.
{"  - **THINKING DIRECT MODE**: For short or specific questions, give the exact supported answer only. Do not add background unless the user asked for it." if thinking_mode and not is_informative else ("  - **DEEP RESEARCH**: Perform exhaustive research across multiple documents to find every nuance before finishing." if thinking_mode else "  - **EFFICIENT RESEARCH**: Research until you have the definitive answer, verify the key claims, then summarize concisely.")}
 - **MANDATORY LENGTH**: Your final answer must stay within {target_word_count} words for this request.
- **NO FIXED TEMPLATE**: Implement the custom layout you designed with `plan_answer_structure`.
- **VISUAL AIDS**: Use **TABLES** for comparing numerical data, penalties, or regulatory zones.
- **DESCRIPTIVE BULLETS**: Use **BULLET POINTS** for listing features, but follow every bullet with 2-3 sentences of explanation in Informative mode.
- **BOLDING**: **Bold** all key terms: **Act Name**, **penalty amount**, **section number**, **date**.
- **CITATIONS**: Every factual claim MUST end with its source: [Document Name, Page X].
{"- **THINKING MODE OUTPUT RULE**: Decide the output shape from the question itself. For short questions, answer directly in the smallest correct format. For descriptive questions, use the most suitable structure: comparison table, ordered steps, categorized bullets, policy analysis, or concise explanatory sections. Include a markdown table whenever the question compares items, laws, options, dates, penalties, zones, or categories. Do not force a table when it adds no value." if thinking_mode else "- **FAST MODE OUTPUT RULE**: Keep the answer compact and direct. Use bullets only if they improve clarity; do not add a table unless the question is explicitly comparative."}
{"- **THINKING MODE CORRECTNESS RULE**: Do not invent facts, do not broaden the scope beyond the exact question, and do not fill gaps with general knowledge. If evidence is missing, say `Not clearly stated in the available documents` and cite the closest source." if thinking_mode else "- **FAST MODE CORRECTNESS RULE**: Prefer omission over speculation. If evidence is incomplete, say so directly with a citation."}

FORMAT for reasoning:
Thought: [What information do I need and why?]
Action: tool_name({{"arg": "val"}})
Observation: [Tool result]
Reflection: [Confidence=X/10. What did I learn? What is still missing?]
...
SELF-CRITIQUE (after 4+ iterations): [Confirmed facts | Remaining gaps | Next action]
...
Final Answer:
[Accurate, intent-aware answer using your APPROVED STRUCTURE and TARGET WORD COUNT — every claim has [Source, Page]]

**Sources Used:**
- [Document, pages]

{FEW_SHOT_EXAMPLE}
Begin!
"""

        history = list(history) if history is not None else self.conversation_manager.get_history()
        full_context = f"SYSTEM: {system_prompt}\n\n"
        for msg in history:
            role = "USER" if msg["role"] == "user" else "ASSISTANT"
            full_context += f"{role}: {msg['content']}\n"
        full_context += f"USER: {question}\n"

        current_prompt = full_context
        active_model_name = self._model_for_mode(mode_name)
        # Fast mode now uses a larger reasoning budget for accuracy.
        if is_informative:
            max_iterations = 15 if len(context_docs) >= 5 else 12
        else:
            max_iterations = 20 if len(context_docs) >= 5 else 18
        iteration = 0
        last_action = None
        tool_call_count = 0
        self_critique_done = False
        verified_fact_count = 0
        fast_tool_state = {
            "get_document_list": False,
            "retrieve_documents": False,
            "search_specific_document": False,
            "verify_answer": False,
        }

        if self.tool_executor is not None:
            # Warm-start both modes so Fast mode starts from stronger evidence too.
            research_query = re.sub(r"^\[RESEARCH DIRECTIVE:.*?\]\s*", "", question).strip()
            prefetched_observations = []
            best_source_name = ""
            best_source_content = ""

            try:
                doc_list_result = self.tool_executor.execute_tool("get_document_list", {})
                prefetched_observations.append(
                    format_tool_result_for_prompt("get_document_list", doc_list_result)
                )
                tool_call_count += 1
                fast_tool_state["get_document_list"] = True
            except Exception as e:
                logger.warning(f"{mode_name}-mode warm start get_document_list failed: {e}")

            try:
                retrieve_result = self.tool_executor.execute_tool(
                    "retrieve_documents",
                    {"query": research_query or question, "top_k": 10 if is_informative else 16},
                )
                prefetched_observations.append(
                    format_tool_result_for_prompt("retrieve_documents", retrieve_result)
                )
                tool_call_count += 1
                fast_tool_state["retrieve_documents"] = True
                retrieve_docs = retrieve_result.get("documents", []) if isinstance(retrieve_result, dict) else []
                if retrieve_docs:
                    best_source_name = str(retrieve_docs[0].get("source", "")).strip()
                    best_source_content = str(retrieve_docs[0].get("content", "")).strip()
            except Exception as e:
                logger.warning(f"{mode_name}-mode warm start retrieve_documents failed: {e}")

            if best_source_name:
                try:
                    specific_result = self.tool_executor.execute_tool(
                        "search_specific_document",
                        {
                            "document_name": best_source_name,
                            "query": research_query or question,
                            "top_k": 6 if is_informative else 8,
                        },
                    )
                    prefetched_observations.append(
                        format_tool_result_for_prompt("search_specific_document", specific_result)
                    )
                    tool_call_count += 1
                    fast_tool_state["search_specific_document"] = True
                except Exception as e:
                    logger.warning(f"{mode_name}-mode warm start search_specific_document failed: {e}")

            if not is_informative and best_source_name and best_source_content:
                try:
                    candidate_statement = self._first_sentences(best_source_content, max_sentences=1)
                    if candidate_statement:
                        verify_result = self.tool_executor.execute_tool(
                            "verify_answer",
                            {
                                "statement": candidate_statement,
                                "source_hint": best_source_name,
                            },
                        )
                        prefetched_observations.append(
                            format_tool_result_for_prompt("verify_answer", verify_result)
                        )
                        tool_call_count += 1
                        fast_tool_state["verify_answer"] = True
                        if str(verify_result.get("verdict", "")).lower() == "supported":
                            verified_fact_count += 1
                        if len(retrieve_docs) > 1:
                            second_source_name = str(retrieve_docs[1].get("source", "")).strip()
                            second_source_content = str(retrieve_docs[1].get("content", "")).strip()
                            second_statement = self._first_sentences(second_source_content, max_sentences=1)
                            if second_source_name and second_statement:
                                second_verify_result = self.tool_executor.execute_tool(
                                    "verify_answer",
                                    {
                                        "statement": second_statement,
                                        "source_hint": second_source_name,
                                    },
                                )
                                prefetched_observations.append(
                                    format_tool_result_for_prompt("verify_answer", second_verify_result)
                                )
                                tool_call_count += 1
                                if str(second_verify_result.get("verdict", "")).lower() == "supported":
                                    verified_fact_count += 1
                except Exception as e:
                    logger.warning(f"{mode_name}-mode warm start verify_answer failed: {e}")

            if prefetched_observations:
                current_prompt += (
                    "\nSYSTEM WARM START: Initial agentic tool results have already been gathered to improve answer accuracy.\n"
                    + "\n\n".join(prefetched_observations)
                    + "\nUse these observations immediately, then continue with targeted tools, verification, and structure planning where needed.\n"
                )

        try:
            while iteration < max_iterations:
                iteration += 1
                logger.info(f"ReAct Iteration {iteration}/{max_iterations} for {self._get_active_request_model()}")

                # ── Inject mandatory self-critique after 4+ tool calls ──────────
                if tool_call_count >= 4 and not self_critique_done:
                    self_critique_done = True
                    current_prompt += (
                        "\nSYSTEM INTERRUPT: You have made 4+ tool calls. "
                        "Write a SELF-CRITIQUE before continuing:\n"
                        "- List each confirmed fact with its source name [Source]\n"
                        "- List what is still missing (e.g. specific penalty values, dates)\n"
                        "- State your next specific research goal.\n"
                        "SELF-CRITIQUE: "
                    )

                # ── Final Call Nudge (Iteration 13) ───────────────────────────
                if iteration == max(13, max_iterations - 4):
                    current_prompt += (
                        "\nSYSTEM FINAL CALL: You are reaching the research limit. "
                        "Synthesize all gathered information now. If enough info exists, "
                        "write your Final Answer with full citations. If not, state what is missing.\n"
                    )

                # Call model with automatic rotation on quota limits
                full_llm_output = ""
                try:
                    logger.info(f"Using Gemini model for {mode_name} mode: {active_model_name}")
                    full_llm_output = self._safe_generate_content(current_prompt, model_name=active_model_name)
                except Exception as e:
                    logger.error(f"Failed to generate content after rotation attempts: {e}")
                    return self._build_fallback_answer(
                        question=question,
                        context_docs=context_docs,
                        is_informative=is_informative,
                        target_word_count=target_word_count,
                        failure_reason=str(e),
                    )
                
                if not full_llm_output:
                    return "I'm sorry, I couldn't generate a response. Please try again."
                
                logger.info(f"Model response received ({len(full_llm_output)} chars)")

                lower_output = full_llm_output.lower()

                # ── Final Answer detection ──────────────────────────────────────
                if "final answer" in lower_output:
                    marker_match = re.search(r"final answer:?", full_llm_output, re.IGNORECASE)
                    if marker_match:
                        ans = full_llm_output[marker_match.end():].strip()
                        if ans:
                            if (
                                not is_informative
                                and (
                                    verified_fact_count < 2
                                    or not fast_tool_state["retrieve_documents"]
                                    or not fast_tool_state["search_specific_document"]
                                    or not fast_tool_state["verify_answer"]
                                )
                                and iteration < max_iterations
                            ):
                                current_prompt += (
                                    f"\n{full_llm_output}\n"
                                    "SYSTEM CHECK: Fast mode cannot finalize yet. "
                                    "You must complete retrieval and verify_answer successfully before giving Final Answer."
                                )
                                continue
                            logger.info(f"Final Answer found at iteration {iteration}")
                            return self._strip_react_trace(ans)

                # ── Fallback: direct output in later iterations ─────────────────
                if iteration >= 7 and not any(
                    m in lower_output for m in ["action:", "thought:", "reflection:", "self-critique"]
                ):
                    if len(full_llm_output) > 100:
                        if (
                            not is_informative
                            and (
                                verified_fact_count < 2
                                or not fast_tool_state["retrieve_documents"]
                                or not fast_tool_state["search_specific_document"]
                                or not fast_tool_state["verify_answer"]
                            )
                            and iteration < max_iterations
                        ):
                            current_prompt += (
                                f"\n{full_llm_output}\n"
                                "SYSTEM CHECK: This answer is not valid for Fast mode yet. "
                                "Run retrieval tools if needed, then call verify_answer before answering."
                            )
                            continue
                        logger.info("Assuming direct output is Final Answer (no markers, iter>=7).")
                        return self._strip_react_trace(full_llm_output.strip())

                # ── Tool call detection ─────────────────────────────────────────
                if "action" in lower_output:
                    # 1. Try strict end-anchored match first
                    action_match = re.search(
                        r"action:?\s*(\w+)\s*\((.*?)\)\s*$",
                        full_llm_output,
                        re.IGNORECASE | re.DOTALL | re.MULTILINE
                    )
                    # 2. Try greedy fallback if strict fails
                    if not action_match:
                        action_match = re.search(
                            r"action:?\s*(\w+)\s*\((.*)\)",
                            full_llm_output,
                            re.IGNORECASE | re.DOTALL
                        )

                    if action_match:
                        tool_name = action_match.group(1).strip()
                        args_str = action_match.group(2).strip()
                        observation = ""

                        try:
                            # ── Smart Argument Parsing (Handles JSON and Python-style) ─────
                            tool_args = {}
                            try:
                                clean_json = args_str
                                if '```' in clean_json:
                                    json_match = re.search(r'(\{.*\})', clean_json, re.DOTALL)
                                    if json_match: clean_json = json_match.group(1)
                                tool_args = json.loads(clean_json or "{}")
                            except (json.JSONDecodeError, ValueError):
                                # Fallback: Extract key-value pairs
                                logger.warning(f"JSON parse failed for args: {args_str}. Trying regex fallback.")
                                kv_pairs = re.findall(r'(\w+)\s*=\s*(?:"(.*?)"|\'(.*?)\'|(\d+))', args_str)
                                for k, v1, v2, v3 in kv_pairs:
                                    val = v1 or v2 or v3
                                    if v3: val = int(v3)
                                    tool_args[k] = val
                                if not tool_args and args_str:
                                    tool_args = {"query": args_str.strip('"\')} ')}

                            current_action = f"{tool_name}({tool_args})"

                            if current_action == last_action:
                                observation = (
                                    "Error: You already performed this exact action. "
                                    "Try a different phrasing, call get_document_list, "
                                    "or write your Final Answer."
                                )
                            else:
                                last_action = current_action
                                tool_call_count += 1
                                try:
                                    tool_result = self.tool_executor.execute_tool(tool_name, tool_args)
                                    observation = format_tool_result_for_prompt(tool_name, tool_result)
                                    if tool_name in fast_tool_state:
                                        fast_tool_state[tool_name] = True
                                    if tool_name == "verify_answer" and isinstance(tool_result, dict):
                                        verdict = str(tool_result.get("verdict", "")).lower()
                                        if verdict == "supported":
                                            verified_fact_count += 1
                                    
                                    if ("No relevant documents found" in observation 
                                        or "No content found" in observation):
                                        observation += (
                                            "\n[System Hint]: No results. Try broader keywords or check document names."
                                        )
                                    elif tool_name == "retrieve_documents":
                                        observation += (
                                            "\n[System Hint]: Use the best matching source name with search_specific_document before finalizing."
                                        )
                                    elif tool_name == "search_specific_document":
                                        observation += (
                                            "\n[System Hint]: Verify the strongest claim from this document before writing the Final Answer."
                                        )
                                except Exception as e:
                                    observation = f"Error executing tool {tool_name}: {str(e)}"
                        except Exception as e:
                            logger.error(f"Action processing failed: {e}")
                            observation = f"Error: Could not process arguments '{args_str}'."

                        current_prompt += f"\n{full_llm_output}\nObservation: {observation}\n"
                        continue

                # No recognized marker — nudge the model ──────────────────────
                current_prompt += (
                    f"\n{full_llm_output}\n"
                    "Thought: I have not yet provided a Final Answer or called a tool correctly. "
                    f"I must proceed with the next step in the ReAct cycle. Verified facts so far: {verified_fact_count}."
                )
                if not is_informative and iteration <= 5 and verified_fact_count < 2:
                    current_prompt += (
                        "\nSYSTEM FAST MODE ACTION REQUIREMENT: On the next turn, output only one valid Action. "
                        "Prefer search_specific_document(...) or verify_answer(...). Do not answer directly yet."
                    )

            return (
                self._build_fallback_answer(
                    question=question,
                    context_docs=context_docs,
                    is_informative=is_informative,
                    target_word_count=target_word_count,
                    failure_reason="iteration limit reached",
                )
            )

        except Exception as e:
            logger.error(f"Generation error: {e}")
            return self._build_fallback_answer(
                question=question,
                context_docs=context_docs,
                is_informative=is_informative,
                target_word_count=target_word_count,
                failure_reason=str(e),
            )

    def _model_for_mode(self, mode_name: str) -> str:
        return self.thinking_model_name if (mode_name or "").lower() == "thinking" else self.fast_model_name

    def _set_active_request_model(self, model_name: str) -> None:
        self._request_context.model_name = model_name

    def _clear_active_request_model(self) -> None:
        if hasattr(self._request_context, "model_name"):
            delattr(self._request_context, "model_name")

    def _get_active_request_model(self) -> str:
        return getattr(self._request_context, "model_name", self.fast_model_name)

    def _build_llm_client(self, api_key: str, model_name: Optional[str] = None):
        genai.configure(api_key=api_key)
        return genai.GenerativeModel(
            model_name=model_name or self._get_active_request_model(),
            generation_config=self.generation_config,
            safety_settings=self.safety_settings,
        )

    def _safe_generate_content(self, prompt: str, max_retries: int = 5, model_name: Optional[str] = None) -> str:
        """Generate content with bounded retries/backoff for transient Gemini failures."""
        retries = 0
        while retries < max_retries:
            try:
                llm_client = self._build_llm_client(self.google_api_key, model_name=model_name)
                response = llm_client.generate_content(prompt)
                
                if not response:
                    logger.warning("Empty response object received from Gemini.")
                    return "I'm sorry, I cannot provide an answer due to an empty model response."

                try:
                    return response.text
                except ValueError as ve:
                    logger.warning(
                        f"Gemini returned no text parts "
                        f"(finish_reason={getattr(response.candidates[0], 'finish_reason', 'unknown') if response.candidates else 'none'}). "
                        f"Error: {ve}"
                    )
                    raise Exception("Empty response from API (ValueError on text accessor)")
                
            except Exception as e:
                error_str = str(e)
                is_retryable = (
                    "429" in error_str or 
                    "503" in error_str or 
                    "500" in error_str or
                    "quota" in error_str.lower() or 
                    "limit" in error_str.lower() or
                    "unavailable" in error_str.lower() or
                    "empty response" in error_str.lower()
                )

                if not is_retryable:
                    logger.error(f"Unexpected error in _safe_generate_content: {e}")
                    raise e

                retries += 1
                if retries >= max_retries:
                    break

                backoff_seconds = min(2 ** (retries - 1), 8)
                logger.warning(
                    f"Transient Gemini API error on attempt {retries}/{max_retries}: {error_str}. "
                    f"Retrying in {backoff_seconds}s."
                )
                time.sleep(backoff_seconds)

        raise Exception("Exceeded max retries for Gemini API request")

    @staticmethod
    def _strip_react_trace(text: str) -> str:
        """Remove any leaked ReAct chain-of-thought from the answer before returning it to the caller.
        Priority:
          1. If 'Final Answer:' appears inside the text (model repeated it), extract only what follows.
          2. Strip leading/trailing lines that start with ReAct keywords.
        """
        import re as _re
        # Pass 1 — if the model accidentally included another 'Final Answer:' marker, keep only what follows
        fa_match = _re.search(r"final answer:?", text, _re.IGNORECASE)
        if fa_match:
            candidate = text[fa_match.end():].strip()
            if candidate:
                text = candidate

        # Pass 2 — strip lines that start with known ReAct prefixes
        react_prefixes = (
            "thought:", "action:", "observation:", "reflection:",
            "self-critique:", "system interrupt:", "[system hint]",
        )
        clean_lines = []
        skip = False
        for line in text.splitlines():
            low = line.strip().lower()
            if any(low.startswith(p) for p in react_prefixes):
                skip = True
                continue
            if skip and low == "":
                skip = False
                continue
            if not skip:
                clean_lines.append(line)
        result = "\n".join(clean_lines).strip()
        return result if result else text.strip()

    @staticmethod
    def _clean_question_for_fallback(question: str) -> str:
        return re.sub(r"^\[RESEARCH DIRECTIVE:.*?\]\s*", "", question).strip()

    @staticmethod
    def _first_sentences(text: str, max_sentences: int = 2) -> str:
        cleaned = re.sub(r"\s+", " ", text or "").strip()
        if not cleaned:
            return ""
        parts = re.split(r"(?<=[.!?])\s+", cleaned)
        selected = " ".join(parts[:max_sentences]).strip()
        return selected or cleaned[:220].strip()

    def _build_fallback_answer(
        self,
        question: str,
        context_docs: List[Document],
        is_informative: bool,
        target_word_count: str,
        failure_reason: str = "",
    ) -> str:
        """Return a sourced answer from retrieved evidence when LLM generation fails."""
        clean_question = self._clean_question_for_fallback(question)
        docs = (context_docs or [])[: (4 if is_informative else 3)]

        if not docs:
            return (
                "I could not complete model generation, and no supporting documents were available "
                "to produce a reliable fallback answer. Please retry your question."
            )

        evidence_rows = []
        bullet_lines = []
        sources_used = []

        for idx, doc in enumerate(docs, 1):
            meta = getattr(doc, "metadata", {}) or {}
            source = meta.get("source", "Unknown source")
            page = meta.get("page", "?")
            excerpt = self._first_sentences(getattr(doc, "page_content", ""), max_sentences=2)
            if not excerpt:
                continue
            evidence_rows.append((source, page, excerpt))
            bullet_lines.append(f"- {excerpt} [{source}, Page {page}]")
            sources_used.append(f"- {source}, Page {page}")

        if not evidence_rows:
            return (
                "I could not complete model generation, and the retrieved documents did not contain "
                "enough readable evidence for a reliable fallback answer. Please retry your question."
            )

        if is_informative:
            table_lines = [
                "| Source | Page | Evidence |",
                "| --- | --- | --- |",
            ]
            for source, page, excerpt in evidence_rows:
                safe_excerpt = excerpt.replace("|", "/")
                table_lines.append(f"| {source} | {page} | {safe_excerpt} |")

            return (
                f"## Answer Summary\n"
                f"I could not complete the full deep-research generation, so this answer uses the best "
                f"retrieved evidence directly for accuracy. For the question '{clean_question}', the most "
                f"relevant findings from the knowledge base are summarized below.\n\n"
                f"## Key Points\n"
                + "\n".join(bullet_lines)
                + "\n\n## Evidence Table\n"
                + "\n".join(table_lines)
                + "\n\n**Sources Used:**\n"
                + "\n".join(dict.fromkeys(sources_used))
            )

        lead = evidence_rows[0][2]
        bullet_lines = [f"- {excerpt} [{source}, Page {page}]" for source, page, excerpt in evidence_rows[:3]]
        source_lines = [f"- {source}, Page {page}" for source, page, _ in evidence_rows[:3]]
        return (
            f"## Answer\n"
            f"{lead} [{evidence_rows[0][0]}, Page {evidence_rows[0][1]}]\n\n"
            f"## Key Points\n"
            + "\n".join(bullet_lines)
            + "\n\n**Sources Used:**\n"
            + "\n".join(source_lines)
        ).strip()

    def _generate_answer_with_history(self, question: str, context_docs: List[Document]) -> str:
        """Standard non-streaming generation"""
        return self._generate_answer(question, context_docs)
    def clear_conversation(self):
        self.conversation_manager.clear()

    def get_conversation_stats(self) -> Dict:
        return self.conversation_manager.get_stats()
    
    def get_stats(self) -> Dict:
        """Get index statistics"""
        if not self.documents:
            return {"total_chunks": 0}
        
        stats = {
            "total_chunks": len(self.documents),
            "content_types": {}
        }
        
        for doc in self.documents:
            doc_type = doc.metadata.get("type", "unknown")
            stats["content_types"][doc_type] = stats["content_types"].get(doc_type, 0) + 1
        
        return stats

    ##Chunk checker. Only for debugging purposes.
    def debug_print_chunks_for_source(self, source_name: str, max_chunks: int = 20):
        """Print all (or first N) chunks for a given PDF source."""
        matched = [d for d in self.documents if d.metadata.get("source") == source_name]
        print(f"[DEBUG] Found {len(matched)} chunks for source='{source_name}'")
        for i, doc in enumerate(matched[:max_chunks], 1):
            print(f"\n--- Chunk {i} ---")
            print("metadata:", doc.metadata)
            preview = doc.page_content[:800].replace("\n", " ")
            print("text    :", preview, "...")

class SemanticChunker:
    """
    Very simple semantic-ish chunker:
    1) First split into small fixed chunks.
    2) Then merge adjacent chunks whose embeddings are very similar.
    """

    def __init__(
        self,
        embedding_model: SentenceTransformer,
        base_chunk_size: int = 512,
        base_overlap: int = 50,
        sim_threshold: float = 0.85,
    ):
        from langchain_text_splitters import CharacterTextSplitter

        self.embedding_model = embedding_model
        self.base_splitter = CharacterTextSplitter(
            chunk_size=base_chunk_size,
            chunk_overlap=base_overlap,
            separator="\n\n",
        )
        self.sim_threshold = sim_threshold

    def split_text(self, text: str) -> list[str]:
        # 1) base split
        mini_chunks = self.base_splitter.split_text(text)
        if len(mini_chunks) <= 1:
            return mini_chunks

        # 2) embed all mini-chunks
        embs = self.embedding_model.encode(
            mini_chunks, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True
        )

        # 3) merge adjacent chunks with high cosine similarity
        merged_chunks: list[str] = []
        current = mini_chunks[0]
        current_emb = embs[0]

        for i in range(1, len(mini_chunks)):
            sim = float(np.dot(current_emb, embs[i]))
            if sim >= self.sim_threshold:
                # same topic: merge
                current = current + " " + mini_chunks[i]
                # update embedding as average of both (approx)
                current_emb = (current_emb + embs[i]) / 2.0
            else:
                merged_chunks.append(current)
                current = mini_chunks[i]
                current_emb = embs[i]

        merged_chunks.append(current)
        return merged_chunks

if __name__ == "__main__":
    """
    Manual index builder / inspector.
    Run from terminal:
        python rag_pipeline.py
    """

    PDF_FOLDER = r"C:\Users\A.Kumarasiri\OneDrive - CGIAR\WETLAND CHATBOT DOCUMENT\ALL"
    INDEX_FILE = "pdf_index_enhanced1.pkl"

    # Minimal model params – just enough to construct RAGPipeline.
    # We won't call .query() here, so the tokens/URL don't actually get used.
    model_params = {
        "llm_type": "deepseek",
        "hf_token": f'st.secrets["hf_backup_token_2"]',
        "deepseek_url": "https://router.huggingface.co/v1/chat/completions",
        "deepseek_model": "deepseek-ai/DeepSeek-R1:novita",
    }

    print("[MAIN] Initializing RAGPipeline2...")
    pipeline = RAGPipeline2(
        pdf_folder=PDF_FOLDER,
        index_file=INDEX_FILE,
        model_params=model_params,
    )

    # 1) Try to load existing index
    if pipeline.load_index():
        print("[MAIN] Existing index loaded.")
    else:
        print("[MAIN] No index found or failed to load. Building a new one...")
        try:
            total_chunks = pipeline.build_index()
            print(f"[MAIN] Index built successfully. Total chunks: {total_chunks}")
        except Exception as e:
            print("[MAIN] Index build failed:", e)
            raise
        
"""
View Chunks Script
Displays chunks from the RAG pipeline index
"""

import pickle

# ============================================================================
# CONFIGURATION
# ============================================================================
INDEX_FILE = "pdf_index_enhanced.pkl"
TARGET_PDF = "National Environmental Policy and Strategies (2003).pdf"  # Change this to view different PDF
MAX_CHUNKS_TO_SHOW = 20

# ============================================================================
# FUNCTIONS
# ============================================================================
def load_index(index_file: str):
    """Load the pickled index and return documents"""
    print(f"Loading index from: {index_file}")
    with open(index_file, "rb") as f:
        data = pickle.load(f)
    print(f"✅ Loaded {len(data['documents'])} documents\n")
    return data["documents"]

def show_sample_chunks(documents, max_samples: int = 20):
    """Show sample chunks from different PDFs (max 1 per source PDF)"""
    if not documents:
        print("[MAIN] No documents in pipeline.documents after load/build.")
        return
    
    print(f"\n[MAIN] Showing up to {max_samples} sample chunks from different PDFs")
    print(f"       (total chunks: {len(documents)})")
    
    seen_sources = set()
    shown = 0
    
    for doc in documents:
        src = doc.metadata.get("source", "Unknown")
        if src in seen_sources:
            continue
        seen_sources.add(src)
        shown += 1
        
        print(f"\n--- Sample {shown} ---")
        print("source :", src)
        print("metadata:", doc.metadata)
        preview = doc.page_content[:400].replace("\n", " ")
        print("text    :", preview, "...")
        
        if shown >= max_samples:
            break

def debug_print_chunks_for_source(documents, source_name: str, max_chunks: int = 20):
    """Print all (or first N) chunks for a given PDF source"""
    matched = [d for d in documents if d.metadata.get("source") == source_name]
    
    print(f"\n{'='*80}")
    print(f"[MAIN] Debug: chunks for {source_name}")
    print(f"{'='*80}")
    print(f"[DEBUG] Found {len(matched)} chunks for source='{source_name}'")
    
    if not matched:
        print(f"❌ No chunks found for '{source_name}'")
        print("\nAvailable PDFs:")
        unique_sources = sorted(set(d.metadata.get("source", "Unknown") for d in documents))
        for i, src in enumerate(unique_sources[:15], 1):
            print(f"  {i:2d}. {src}")
        if len(unique_sources) > 15:
            print(f"  ... and {len(unique_sources) - 15} more")
        return
    
    print(f"Showing first {min(max_chunks, len(matched))} chunks:\n")
    
    for i, doc in enumerate(matched[:max_chunks], 1):
        print(f"--- Chunk {i} ---")
        print("source  :", doc.metadata.get("source"))
        print("metadata:", doc.metadata)
        preview = doc.page_content[:800].replace("\n", " ")
        print("text    :", preview, "...")
        print()

#

    # 2) Show a spread of sample chunks for inspection (max 1 per source PDF)
    # if pipeline.documents:
    #     print(f"\n[MAIN] Showing up to 20 sample chunks from different PDFs "
    #           f"(total chunks: {len(pipeline.documents)}):")

    #     seen_sources = set()
    #     shown = 0
    #     for doc in pipeline.documents:
    #         src = doc.metadata.get("source", "Unknown")
    #         if src in seen_sources:
    #             continue
    #         seen_sources.add(src)
    #         shown += 1

    #         print(f"\n--- Sample {shown} ---")
    #         print("source :", src)
    #         print("metadata:", doc.metadata)
    #         preview = doc.page_content[:400].replace("\n", " ")
    #         print("text    :", preview, "...")

    #         if shown >= 20:
    #             break
    # else:
    #     print("[MAIN] No documents in pipeline.documents after load/build.")

    # print("\n[MAIN] Debug: chunks for Rao-2018-Power_from_agro-waste-Business_Model_6.pdf")
    # pipeline.debug_print_chunks_for_source("Rao-2018-Power_from_agro-waste-Business_Model_6.pdf",
    #                                        max_chunks=20)
