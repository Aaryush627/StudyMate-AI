

import streamlit as st
import time
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from services.embedding_service import EmbeddingError, GeminiEmbeddingService
from services.flashcard_service import (
    FLASHCARD_COUNT,
    FLASHCARD_JSON_SCHEMA,
    FlashcardGenerationError,
    generate_flashcards,
)
from services.mcq_service import (
    MCQGenerationError,
    MCQ_JSON_SCHEMA,
    clean_option_label,
    generate_mcqs,
)
from services.pdf_processor import create_document_id
from services.rag_service import RAGService, RAGServiceError
from services.summarization_service import SummarizationError, summarize_documents
from services.vector_store import ChromaVectorStore
from ui_theme import apply_app_theme


st.set_page_config(
    page_title="StudyMate AI",
    page_icon=":material/school:",
    layout="wide",
)

# ---------- SESSION STATE ----------
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

if "chat_history" not in st.session_state:
    st.session_state.chat_history = st.session_state.get("messages", [])

st.session_state.setdefault("indexed_documents", {})
st.session_state.setdefault("removed_documents", {})
st.session_state.setdefault("dark_mode", True)
apply_app_theme(st.session_state.dark_mode)


# ---------- GEMINI CONFIGURATION ----------

# Load API key and model name from .env
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL",
    "gemini-embedding-2",
)


# Create Gemini client
@st.cache_resource
def get_gemini_client(api_key):
    return genai.Client(api_key=api_key)


@st.cache_resource
def get_embedding_service(api_key, model_name):
    return GeminiEmbeddingService(
        get_gemini_client(api_key),
        model_name=model_name,
    )


@st.cache_resource
def get_vector_store(persist_directory):
    return ChromaVectorStore(persist_directory)


# ---------- AI RESPONSE FUNCTION ----------


def generate_ai_response(prompt, response_schema=None):

    if not GEMINI_API_KEY:
        return "API key missing. Please check your .env file."

    try:
        client = get_gemini_client(GEMINI_API_KEY)

        generation_config = {
            "http_options": {
                "timeout": 30000
            }
        }
        if response_schema is not None:
            generation_config.update({
                "response_mime_type": "application/json",
                "response_schema": response_schema,
            })

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=generation_config,
        )

        if response.text:
            return response.text

        return "Gemini returned an empty response. Please try again."

    except Exception as e:
        # Show a safe error category, without revealing API key
        error_message = str(e).lower()

        if "429" in error_message or "quota" in error_message:
            return "Gemini API quota exceeded. Please check your API usage limits."

        elif "401" in error_message or "403" in error_message:
            return "Authentication failed. Please check your Gemini API key."

        elif "timeout" in error_message:
            return "Gemini request timed out. Please try again."

        else:
            return "Gemini could not respond. Please check your internet connection and API configuration."


# ---------- SIDEBAR ----------
with st.sidebar:

    st.markdown("## :material/school: StudyMate")
    st.caption("Your personal study workspace")
    st.toggle(
        "Dark mode",
        key="dark_mode",
        help="Switch between dark and light appearance.",
    )

    st.divider()

    st.subheader("Workspace", icon=":material/dashboard:")

    pages = [
        ("Dashboard", ":material/home:"),
        ("Chat with PDF", ":material/chat:"),
        ("Summarize PDF", ":material/subject:"),
        ("Generate MCQs", ":material/quiz:"),
        ("Create Flashcards", ":material/style:"),
    ]

    for page_name, page_icon in pages:
        if st.button(
            page_name,
            icon=page_icon,
            type="primary" if st.session_state.page == page_name else "tertiary",
            key=f"navigation_{page_name}",
            width="stretch",
        ):
            st.session_state.page = page_name

    st.divider()

    st.subheader("Your library", icon=":material/folder_open:")
    uploaded_file = st.file_uploader(
        "Add study PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDFs. Maximum size: 15 MB per file.",
        key="pdf_uploader",
    )

    st.caption("PDF files · 15 MB maximum each")

st.session_state.setdefault("pdf_text", "")
st.session_state.setdefault("pdf_page_count", 0)

max_pdf_size = 15 * 1024 * 1024
vector_store_path = Path(__file__).resolve().parent / "data" / "chroma"
vector_store = get_vector_store(str(vector_store_path))
rag_service = None

if GEMINI_API_KEY:
    rag_service = RAGService(
        embedding_service=get_embedding_service(
            GEMINI_API_KEY,
            GEMINI_EMBEDDING_MODEL,
        ),
        vector_store=vector_store,
        answer_generator=generate_ai_response,
    )

uploaded_document_ids = []
selected_upload_ids = set()

if uploaded_file:
    for pdf_file in uploaded_file:
        if pdf_file.size > max_pdf_size:
            st.error(f"{pdf_file.name}: PDF size exceeds 15 MB.")
            continue

        pdf_bytes = pdf_file.getvalue()
        document_id = create_document_id(pdf_file.name, pdf_bytes)
        selected_upload_ids.add(document_id)

        if document_id in st.session_state.removed_documents:
            continue

        if document_id not in st.session_state.indexed_documents:
            if rag_service is None:
                st.error("API key missing. Please check your .env file.")
                continue

            try:
                with st.spinner(f"Reading and indexing {pdf_file.name}..."):
                    document = rag_service.index_pdf(pdf_file.name, pdf_bytes)
                st.session_state.indexed_documents[document_id] = document
            except (RAGServiceError, EmbeddingError) as error:
                st.error(f"{pdf_file.name}: {error}")
                continue
            except Exception:
                st.error(f"{pdf_file.name}: The document could not be added to the index.")
                continue

        uploaded_document_ids.append(document_id)

st.session_state.pdf_text = "\n\n".join(
    st.session_state.indexed_documents[document_id]["text"]
    for document_id in uploaded_document_ids
)
st.session_state.pdf_page_count = sum(
    st.session_state.indexed_documents[document_id]["page_count"]
    for document_id in uploaded_document_ids
)

active_documents = vector_store.list_documents()

with st.sidebar:
    if active_documents:
        st.caption(f"{len(active_documents)} indexed document(s)")
        for document in active_documents:
            st.caption(document["filename"])
    else:
        st.caption("No indexed documents yet")

    if st.session_state.pdf_text:
        with st.expander("Extracted text preview", icon=":material/notes:"):
            st.caption(f"{st.session_state.pdf_page_count} pages in current uploads")
            st.text_area(
                "PDF extracted content",
                value=st.session_state.pdf_text,
                height=220,
                disabled=True,
            )

# ---------- PAGE ROUTING ----------

page = st.session_state.page

# ---------- DASHBOARD ----------
if page == "Dashboard":

    st.title("Your study workspace", icon=":material/dashboard:")
    st.caption("Turn your reading into clear notes, answers, and practice.")

    with st.container(border=True):
        st.markdown("### Start with your study material")
        st.write(
            "Add PDFs in your library, then ask questions, create a summary, "
            "build a quiz, or review with flashcards."
        )
        st.caption(
            f"{len(active_documents)} document(s) indexed · "
            "Your files stay available in this workspace."
        )

    st.subheader("Study tools", icon=":material/auto_awesome:")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("**Ask your PDFs**")
        st.caption("Find answers with page sources.")
        if st.button(
            "Open chat",
            icon=":material/chat:",
            key="dashboard_chat",
            width="stretch",
        ):
            st.session_state.page = "Chat with PDF"
            st.rerun()

    with col2:
        st.markdown("**Summarize**")
        st.caption("Review the main ideas quickly.")
        if st.button(
            "Create summary",
            icon=":material/subject:",
            key="dashboard_summary",
            width="stretch",
        ):
            st.session_state.page = "Summarize PDF"
            st.rerun()

    with col3:
        st.markdown("**Practice**")
        st.caption("Test your knowledge with a quiz.")
        if st.button(
            "Build a quiz",
            icon=":material/quiz:",
            key="dashboard_quiz",
            width="stretch",
        ):
            st.session_state.page = "Generate MCQs"
            st.rerun()

    with col4:
        st.markdown("**Review**")
        st.caption("Study one concept at a time.")
        if st.button(
            "Make flashcards",
            icon=":material/style:",
            key="dashboard_flashcards",
            width="stretch",
        ):
            st.session_state.page = "Create Flashcards"
            st.rerun()

    if active_documents:
        st.subheader("Recently added", icon=":material/description:")
        for document in active_documents[:3]:
            st.caption(document["filename"])
    else:
        st.info("Add a PDF from Your library to get started.", icon=":material/upload_file:")


# ---------- CHAT PAGE ----------

elif page == "Chat with PDF":

    st.title("Chat with your PDFs", icon=":material/chat:")

    st.caption("Ask a question and get an answer grounded in your documents.")

    if st.button(
        "Clear conversation",
        icon=":material/delete_outline:",
        type="tertiary",
        key="clear_chat_history",
    ):
        st.session_state.chat_history = []
        st.rerun()

    if active_documents:
        st.subheader("Indexed documents", icon=":material/description:")

        for document in active_documents:
            left_column, right_column = st.columns([4, 1])
            left_column.write(document["filename"])

            if right_column.button(
                "Remove",
                key=f"remove_{document['document_id']}",
            ):
                vector_store.remove_document(document["document_id"])
                st.session_state.indexed_documents.pop(
                    document["document_id"], None
                )
                st.session_state.removed_documents[document["document_id"]] = (
                    document["filename"]
                )
                st.rerun()
    else:
        st.warning("Please upload and index a PDF from the uploader first.")

    for document_id, filename in list(
        st.session_state.removed_documents.items()
    ):
        left_column, right_column = st.columns([4, 1])
        left_column.caption(f"Removed: {filename}")

        if document_id in selected_upload_ids:
            if right_column.button(
                "Re-index",
                key=f"restore_{document_id}",
            ):
                st.session_state.removed_documents.pop(document_id, None)
                st.rerun()
        else:
            right_column.caption("Re-upload to restore")

    if active_documents:
        st.divider()

        if not st.session_state.chat_history:
            with st.container(border=True):
                st.markdown("### Start with a question")
                st.caption("Ask about a concept, definition, or detail in your PDFs.")

        for message in st.session_state.chat_history:
            avatar = (
                ":material/person:"
                if message["role"] == "user"
                else ":material/auto_awesome:"
            )
            with st.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"])
                if message.get("sources"):
                    source_labels = ", ".join(
                        f"{source['filename']} (page {source['page_number']})"
                        for source in message["sources"]
                    )
                    st.caption(f"Sources: {source_labels}")

        with st.form(key="chat_form", clear_on_submit=True, border=False):
            user_prompt = st.text_input(
                "Your message",
                placeholder="Ask a question about your PDFs",
            )
            send_button = st.form_submit_button(
                "Send message",
                icon=":material/send:",
                type="primary",
                width="stretch",
            )

        if send_button:
            if not user_prompt.strip():
                st.warning("Please enter a question.")
            elif rag_service is None:
                st.error("API key missing. Please check your .env file.")
            else:
                st.session_state.chat_history.append({
                    "role": "user",
                    "content": user_prompt,
                })

                with st.chat_message("user", avatar=":material/person:"):
                    st.markdown(user_prompt)

                with st.chat_message("assistant", avatar=":material/auto_awesome:"):
                    with st.spinner("Searching your PDFs and generating an answer..."):
                        try:
                            ai_response, sources = rag_service.answer_question(
                                user_prompt
                            )
                        except EmbeddingError as error:
                            ai_response = str(error)
                            sources = []
                        except Exception:
                            ai_response = "StudyMate could not search the active PDF index. Please try again."
                            sources = []

                    st.markdown(ai_response)
                    if sources:
                        source_labels = ", ".join(
                            f"{source['filename']} (page {source['page_number']})"
                            for source in sources
                        )
                        st.caption(f"Sources: {source_labels}")

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": ai_response,
                    "sources": sources,
                })


# ---------- SUMMARIZE PAGE ----------
elif page == "Summarize PDF":

    st.title("Summarize your PDFs", icon=":material/subject:")

    summary_documents = [
        {
            "filename": st.session_state.indexed_documents[document_id]["filename"],
            "text": st.session_state.indexed_documents[document_id]["text"],
        }
        for document_id in uploaded_document_ids
        if document_id in st.session_state.indexed_documents
    ]
    summary_key = (
        tuple(uploaded_document_ids),
        st.session_state.get("summary_length", "Medium"),
    )

    if not summary_documents:
        st.warning("Please upload a PDF with extractable text first.")
    else:
        st.caption(f"Ready to summarize {len(summary_documents)} uploaded PDF(s).")

        summary_length = st.segmented_control(
            "Summary length",
            ["Short", "Medium", "Detailed"],
            default="Medium",
            key="summary_length",
        )

        if st.button(
            "Generate summary",
            icon=":material/auto_awesome:",
            type="primary",
        ):
            try:
                with st.spinner("Summarizing your PDF documents..."):
                    summary = summarize_documents(
                        summary_documents,
                        summary_length,
                        generate_ai_response,
                    )
                st.session_state.pdf_summary = summary
                st.session_state.pdf_summary_key = (
                    tuple(uploaded_document_ids),
                    summary_length,
                )
            except SummarizationError as error:
                st.error(str(error))

        if (
            st.session_state.get("pdf_summary")
            and st.session_state.get("pdf_summary_key") == summary_key
        ):
            st.subheader("Summary", icon=":material/notes:")
            with st.container(border=True):
                st.markdown(st.session_state.pdf_summary)

# ---------- MCQ PAGE ----------
elif page == "Generate MCQs":

    st.title("Knowledge check", icon=":material/quiz:")

    mcq_documents = [
        {
            "filename": st.session_state.indexed_documents[document_id]["filename"],
            "text": st.session_state.indexed_documents[document_id]["text"],
        }
        for document_id in uploaded_document_ids
        if document_id in st.session_state.indexed_documents
    ]

    if not mcq_documents:
        st.warning("Please upload a PDF with extractable text first.")
    else:

        st.caption(f"Questions will use {len(mcq_documents)} uploaded PDF(s).")

        count_column, difficulty_column = st.columns(2)
        with count_column:
            number_of_questions = st.segmented_control(
                "Number of questions",
                [5, 10, 15],
                default=10,
                key="mcq_question_count",
            )

        with difficulty_column:
            difficulty = st.segmented_control(
                "Difficulty",
                ["Easy", "Medium", "Hard"],
                default="Medium",
                key="mcq_difficulty",
            )

        if st.button(
            "Generate quiz",
            icon=":material/auto_awesome:",
            type="primary",
        ):
            try:
                with st.spinner("Creating questions from your PDF..."):
                    questions = generate_mcqs(
                        mcq_documents,
                        number_of_questions,
                        difficulty,
                        lambda prompt: generate_ai_response(
                            prompt,
                            response_schema=MCQ_JSON_SCHEMA,
                        ),
                    )
                st.session_state.mcq_questions = questions
                st.session_state.mcq_configuration = (
                    tuple(uploaded_document_ids),
                    number_of_questions,
                    difficulty,
                )
                st.session_state.mcq_quiz_id = (
                    st.session_state.get("mcq_quiz_id", 0) + 1
                )
                st.session_state.mcq_submitted = False
            except MCQGenerationError as error:
                st.error(str(error))

        current_mcq_configuration = (
            tuple(uploaded_document_ids),
            number_of_questions,
            difficulty,
        )
        if (
            st.session_state.get("mcq_questions")
            and st.session_state.get("mcq_configuration") == current_mcq_configuration
        ):
            quiz_id = st.session_state.mcq_quiz_id
            with st.form(key=f"mcq_quiz_form_{quiz_id}", border=False):
                for index, question in enumerate(st.session_state.mcq_questions):
                    with st.container(border=True):
                        st.caption(f"QUESTION {index + 1:02d}")
                        st.markdown(f"#### {question['question']}")
                        st.radio(
                            "Choose an answer",
                            [
                                f"{letter}. {clean_option_label(option)}"
                                for letter, option in zip("ABCD", question["options"])
                            ],
                            index=None,
                            key=f"mcq_answer_{quiz_id}_{index}",
                            label_visibility="collapsed",
                        )

                submitted = st.form_submit_button(
                    "Submit answers",
                    icon=":material/task_alt:",
                    type="primary",
                    width="stretch",
                )

            if submitted:
                st.session_state.mcq_submitted = True

            if st.session_state.get("mcq_submitted"):
                score = 0
                for index, question in enumerate(st.session_state.mcq_questions):
                    selected_option = st.session_state.get(
                        f"mcq_answer_{quiz_id}_{index}"
                    )
                    selected_letter = selected_option[:1] if selected_option else None

                    if selected_letter == question["correct_answer"]:
                        score += 1

                with st.container(border=True):
                    st.markdown("### Quiz complete")
                    st.metric(
                        "Your score",
                        f"{score} / {len(st.session_state.mcq_questions)}",
                    )

                for index, question in enumerate(st.session_state.mcq_questions):
                    selected_option = st.session_state.get(
                        f"mcq_answer_{quiz_id}_{index}"
                    )
                    selected_letter = selected_option[:1] if selected_option else None
                    if selected_letter != question["correct_answer"]:
                        correct_index = "ABCD".index(question["correct_answer"])
                        with st.container(border=True):
                            st.caption(f"REVIEW QUESTION {index + 1:02d}")
                            st.markdown(
                                f"**Correct answer:** {question['correct_answer']}. "
                                f"{clean_option_label(question['options'][correct_index])}"
                            )
                            st.write(question["explanation"])

# ---------- FLASHCARD PAGE ----------
elif page == "Create Flashcards":

    st.title("Flashcard review", icon=":material/style:")
    st.caption("Build recall by revealing one answer at a time.")

    flashcard_documents = [
        {
            "filename": st.session_state.indexed_documents[document_id]["filename"],
            "text": st.session_state.indexed_documents[document_id]["text"],
        }
        for document_id in uploaded_document_ids
        if document_id in st.session_state.indexed_documents
    ]

    if not flashcard_documents:
        st.warning("Please upload a PDF with extractable text first.")
    else:

        st.caption(f"Using {len(flashcard_documents)} uploaded PDF(s).")

        if st.button(
            "Create flashcards",
            icon=":material/auto_awesome:",
            type="primary",
        ):
            try:
                with st.spinner("Creating 10 flashcards from your PDFs..."):
                    cards = generate_flashcards(
                        flashcard_documents,
                        lambda prompt: generate_ai_response(
                            prompt,
                            response_schema=FLASHCARD_JSON_SCHEMA,
                        ),
                    )
                st.session_state.flashcards = cards
                st.session_state.flashcard_documents = tuple(uploaded_document_ids)
                st.session_state.flashcard_index = 0
                st.session_state.flashcard_revealed = False
                st.session_state.flashcard_set_id = (
                    st.session_state.get("flashcard_set_id", 0) + 1
                )
            except FlashcardGenerationError as error:
                st.error(str(error))

        if (
            st.session_state.get("flashcards")
            and st.session_state.get("flashcard_documents")
            == tuple(uploaded_document_ids)
        ):
            card_count = len(st.session_state.flashcards)
            card_index = st.session_state.flashcard_index
            card = st.session_state.flashcards[card_index]
            flashcard_set_id = st.session_state.flashcard_set_id

            st.progress((card_index + 1) / card_count)
            st.caption(f"CARD {card_index + 1:02d} OF {card_count:02d}")

            with st.container(border=True):
                st.caption("FRONT · QUESTION")
                st.markdown(f"## {card['front']}")

                if st.session_state.flashcard_revealed:
                    st.divider()
                    st.caption("BACK · ANSWER")
                    st.markdown(card["back"])

            reveal_label = (
                "Hide answer" if st.session_state.flashcard_revealed else "Reveal answer"
            )
            if st.button(
                reveal_label,
                icon=(
                    ":material/visibility_off:"
                    if st.session_state.flashcard_revealed
                    else ":material/visibility:"
                ),
                key=f"reveal_flashcard_{flashcard_set_id}",
                width="stretch",
            ):
                st.session_state.flashcard_revealed = (
                    not st.session_state.flashcard_revealed
                )
                st.rerun()

            previous_column, next_column = st.columns(2)
            if previous_column.button(
                "Previous",
                icon=":material/arrow_back:",
                disabled=card_index == 0,
                key=f"previous_flashcard_{flashcard_set_id}",
                width="stretch",
            ):
                st.session_state.flashcard_index -= 1
                st.session_state.flashcard_revealed = False
                st.rerun()

            if next_column.button(
                "Next",
                icon=":material/arrow_forward:",
                disabled=card_index >= card_count - 1,
                key=f"next_flashcard_{flashcard_set_id}",
                width="stretch",
            ):
                st.session_state.flashcard_index += 1
                st.session_state.flashcard_revealed = False
                st.rerun()

# ---------- FOOTER ----------
st.divider()

st.caption("StudyMate · AI-powered study tools")
