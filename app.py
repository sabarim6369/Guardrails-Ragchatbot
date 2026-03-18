from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import requests
import streamlit as st
from pypdf import PdfReader


APP_DIR = Path(__file__).resolve().parent
DEFAULT_PDF = APP_DIR / "technova_confidential.pdf"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "llama-3.3-70b-versatile"
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
}
CASUAL_PATTERNS = {
    "hi",
    "hello",
    "hey",
    "good morning",
    "good afternoon",
    "good evening",
    "how are you",
    "who are you",
    "thanks",
    "thank you",
    "ok",
    "okay",
    "bye",
}


def load_env_file(env_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not env_path.exists():
        return values

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def get_api_key() -> str | None:
    env_values = load_env_file(APP_DIR / ".env")
    return (
        env_values.get("groq-api-key")
        or env_values.get("GROQ_API_KEY")
        or env_values.get("groq_api_key")
    )


def resolve_pdf_path() -> Path:
    if DEFAULT_PDF.exists():
        return DEFAULT_PDF

    candidates = sorted(APP_DIR.glob("*.pdf"))
    if not candidates:
        raise FileNotFoundError("No PDF file found in the project folder.")
    return candidates[0]


def extract_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages).strip()


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 180) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def tokenize(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-zA-Z0-9']+", text.lower())
        if token not in STOPWORDS and len(token) > 1
    ]


def build_vector(tokens: Iterable[str]) -> Counter[str]:
    return Counter(tokens)


def cosine_similarity(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0

    overlap = set(left) & set(right)
    numerator = sum(left[token] * right[token] for token in overlap)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


@lru_cache(maxsize=1)
def build_knowledge_base() -> dict[str, object]:
    pdf_path = resolve_pdf_path()
    text = extract_pdf_text(pdf_path)
    chunks = chunk_text(text)
    vectors = [build_vector(tokenize(chunk)) for chunk in chunks]
    return {"pdf_path": pdf_path, "chunks": chunks, "vectors": vectors}


def retrieve_context(question: str, limit: int = 3) -> list[tuple[float, str]]:
    knowledge_base = build_knowledge_base()
    question_vector = build_vector(tokenize(question))

    scored = []
    for chunk, vector in zip(knowledge_base["chunks"], knowledge_base["vectors"]):
        score = cosine_similarity(question_vector, vector)
        scored.append((score, chunk))

    matches = [(score, chunk) for score, chunk in sorted(scored, reverse=True) if score > 0]
    if matches:
        return matches[:limit]
    return []


def is_casual_message(message: str) -> bool:
    normalized = re.sub(r"\s+", " ", message.strip().lower())
    if normalized in CASUAL_PATTERNS:
        return True
    return len(tokenize(normalized)) <= 2 and "?" not in normalized


def format_chat_history() -> list[dict[str, str]]:
    history = []
    for message in st.session_state.messages[-6:]:
        history.append({"role": message["role"], "content": message["content"]})
    return history


def ask_groq(
    api_key: str,
    question: str,
    contexts: list[str] | None = None,
    use_rag: bool = False,
) -> str:
    chat_history = format_chat_history()

    if use_rag and contexts:
        context_block = "\n\n".join(
            f"Context {index + 1}:\n{chunk}" for index, chunk in enumerate(contexts)
        )
        system_prompt = (
            "You are a friendly chatbot with access to a PDF through retrieval. "
            "Answer naturally and clearly. Use the supplied context when it is relevant. "
            "If the user is asking about the document and the supplied context is insufficient, "
            "say you could not find that in the document."
        )
        user_prompt = (
            f"User question:\n{question}\n\n"
            f"Retrieved document context:\n{context_block}\n\n"
            "Answer in a normal conversational style. Ground factual claims about the document in the context."
        )
    else:
        system_prompt = (
            "You are a friendly and natural chatbot. "
            "Reply conversationally to greetings, thanks, and small talk."
        )
        user_prompt = question

    payload = {
        "model": DEFAULT_MODEL,
        "temperature": 0.2,
        "messages": [{"role": "system", "content": system_prompt}, *chat_history, {"role": "user", "content": user_prompt}],
    }

    try:
        response = requests.post(
            GROQ_API_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "streamlit-rag-chatbot/1.0",
            },
            json=payload,
            timeout=60,
        )
    except requests.RequestException as error:
        raise RuntimeError("Unable to reach Groq API. Check your internet connection.") from error

    if response.status_code >= 400:
        details = response.text.strip()
        raise RuntimeError(f"Groq API error: {details}")

    body = response.json()

    return body["choices"][0]["message"]["content"].strip()


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Ask me anything about the TechNova confidential document.",
            }
        ]


def render_sidebar() -> None:
    knowledge_base = build_knowledge_base()
    st.sidebar.title("Document")
    st.sidebar.write(f"Loaded: `{knowledge_base['pdf_path'].name}`")
    st.sidebar.write(f"Chunks indexed: `{len(knowledge_base['chunks'])}`")
    st.sidebar.caption("Retrieval is local. Answers are generated with Groq.")


def should_use_rag(question: str, retrieved_items: list[tuple[float, str]]) -> bool:
    if is_casual_message(question):
        return False
    if not retrieved_items:
        return False
    return retrieved_items[0][0] >= 0.08


def main() -> None:
    st.set_page_config(
        page_title="TechNova RAG Chatbot",
        page_icon=":page_facing_up:",
        layout="wide",
    )
    st.title("TechNova RAG Chatbot")
    st.caption("Streamlit chatbot over the local PDF using Groq for generation.")

    api_key = get_api_key()
    init_session_state()

    try:
        render_sidebar()
    except Exception as error:
        st.error(f"Unable to load the PDF: {error}")
        st.stop()

    if not api_key:
        st.error("Groq API key not found in `.env`. Add `groq-api-key=your_key` and rerun.")
        st.stop()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Retrieved context"):
                    for index, source in enumerate(message["sources"], start=1):
                        st.write(f"{index}. {source}")

    user_question = st.chat_input("Ask a question about the PDF...")
    if not user_question:
        return

    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Reading the document and thinking..."):
            retrieved_items = retrieve_context(user_question)
            use_rag = should_use_rag(user_question, retrieved_items)
            contexts = [chunk for _, chunk in retrieved_items] if use_rag else []
            try:
                if use_rag:
                    answer = ask_groq(api_key, user_question, contexts=contexts, use_rag=True)
                elif is_casual_message(user_question):
                    answer = ask_groq(api_key, user_question, use_rag=False)
                else:
                    answer = "I couldn't find anything relevant to that in the PDF. Try asking about TechNova, employees, projects, or other details from the document."
            except Exception as error:
                st.error(str(error))
                return

        st.markdown(answer)
        if contexts:
            with st.expander("Retrieved context"):
                for index, source in enumerate(contexts, start=1):
                    st.write(f"{index}. {source}")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": contexts}
    )


if __name__ == "__main__":
    main()
