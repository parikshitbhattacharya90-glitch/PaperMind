import streamlit as st                                        # Streamlit is a library that puts HTML, CSS and Javascript in one single place making the UI easier for developers

from src.config.env import load_environment                  #Imports function "load_environment"
from src.config.settings import APP_NAME
from src.processing.file_brain import FileBrain
from src.utils.logger import get_logger


load_environment()                                       # Loads all environment variables from text file .env into a set called os.environ to be used by program     
logger = get_logger(__name__)                            # Registers a logger in the name of the file 


def apply_styles() -> None:                                
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(72, 116, 255, 0.10), transparent 32rem),
                linear-gradient(180deg, #f7f9fc 0%, #eef3f7 100%);
            color: #172033;
        }
        .block-container {
            max-width: 1120px;
            padding-top: 2.25rem;
            padding-bottom: 3rem;
        }
        [data-testid="stHeader"] {
            background: rgba(247, 249, 252, 0.72);
            backdrop-filter: blur(14px);
        }
        .pm-hero {
            padding: 1.6rem 0 1rem;
        }
        .pm-kicker {
            color: #4263eb;
            font-weight: 700;
            letter-spacing: 0.02em;
            text-transform: uppercase;
            font-size: 0.78rem;
            margin-bottom: 0.4rem;
        }
        .pm-title {
            color: #152033;
            font-size: 2.55rem;
            line-height: 1.08;
            font-weight: 800;
            margin: 0;
        }
        .pm-subtitle {
            max-width: 760px;
            color: #526070;
            font-size: 1.04rem;
            line-height: 1.6;
            margin-top: 0.8rem;
        }
        .pm-panel {
            border: 1px solid rgba(90, 108, 130, 0.16);
            background: rgba(255, 255, 255, 0.82);
            border-radius: 8px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 14px 40px rgba(22, 34, 51, 0.07);
            margin: 0.4rem 0 1.1rem;
        }
        .pm-file {
            color: #243044;
            font-weight: 700;
            margin-bottom: 0.15rem;
        }
        .pm-muted {
            color: #667385;
            font-size: 0.92rem;
        }
        .pm-ready {
            border-left: 4px solid #22a06b;
            background: #effaf5;
            color: #174f39;
            padding: 0.8rem 1rem;
            border-radius: 6px;
            margin: 0.7rem 0 1rem;
        }
        div.stButton > button {
            border-radius: 6px;
            font-weight: 700;
            min-height: 2.8rem;
        }
        div.stButton > button[kind="primary"] {
            background: #3157d5;
            border: 1px solid #3157d5;
        }
        div.stTextInput input {
            border-radius: 6px;
        }
        [data-testid="stTabs"] button {
            color: #243044 !important;
        }
        [data-testid="stTabs"] button[aria-selected="true"] {
            color: #3157d5 !important;
            border-bottom-color: #3157d5 !important;
        }
        [data-testid="stTabs"] [role="tab"] p {
            color: inherit !important;
            font-weight: 700;
        }
        [data-testid="stFileUploader"] {
            padding: 0.4rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def reset_document_state() -> None:
    st.session_state.pop("brain", None)
    st.session_state.pop("uploaded_signature", None)
    st.session_state.pop("processed", None)
    st.session_state.pop("summary", None)
    st.session_state.pop("answer", None)


def get_file_signature(uploaded_file) -> tuple[str, int]:
    return uploaded_file.name, uploaded_file.size


def build_brain(uploaded_file) -> FileBrain:
    file_bytes = uploaded_file.getvalue()
    return FileBrain(file_bytes=file_bytes, filename=uploaded_file.name)


def main() -> None:
    st.set_page_config(page_title=APP_NAME, page_icon="PM", layout="wide")
    apply_styles()

    st.markdown(
        """
        <section class="pm-hero">
            <div class="pm-kicker">Document intelligence workspace</div>
            <h1 class="pm-title">PaperMind AI</h1>
            <p class="pm-subtitle">
                Upload a PDF or text file, process it once, then generate a grounded
                summary or ask questions from the document context.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="pm-panel">', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Choose a document",
        type=["pdf", "txt", "md"],
        accept_multiple_files=False,
        help="Supported formats: PDF, TXT, MD",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_file is None:
        reset_document_state()
        st.info("Upload a document to begin.")
        return

    signature = get_file_signature(uploaded_file)
    if st.session_state.get("uploaded_signature") != signature:
        reset_document_state()
        st.session_state.uploaded_signature = signature

    if "brain" not in st.session_state:
        try:
            st.session_state.brain = build_brain(uploaded_file)
            st.session_state.processed = False
        except Exception as exc:
            logger.exception("Failed to initialize FileBrain")
            st.error(f"Could not load file: {exc}")
            return

    brain: FileBrain = st.session_state.brain

    st.markdown(
        f"""
        <div class="pm-panel">
            <div class="pm-file">{uploaded_file.name}</div>
            <div class="pm-muted">Ready to process. PaperMind will prepare the document once, then unlock summary and Q&A.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    process_clicked = st.button(
        "Process document",
        type="primary",
        use_container_width=True,
        disabled=bool(st.session_state.get("processed")),
    )
    if process_clicked:
        with st.spinner("Preparing your document..."):
            try:
                brain.vectorise()
                st.session_state.processed = True
                st.success("Document is ready. You can now summarise it or ask questions.")
            except Exception as exc:
                logger.exception("Document processing failed")
                st.error(f"Document processing failed: {exc}")

    if not st.session_state.get("processed"):
        st.warning("Process the document to unlock summarisation and Q&A.")
        return

    st.markdown(
        '<div class="pm-ready">Document processed. Choose what you want to do next.</div>',
        unsafe_allow_html=True,
    )

    summary_tab, qna_tab = st.tabs(["Summarise", "Ask questions"])

    with summary_tab:
        st.subheader("Summary")
        st.caption("Generate a concise overview from the uploaded document.")
        if st.button("Generate summary", type="primary", use_container_width=True):
            with st.spinner("Writing a grounded summary..."):
                try:
                    st.session_state.summary = brain.global_summary()
                except Exception as exc:
                    logger.exception("Summarisation failed")
                    st.session_state.summary = f"Summary unavailable: {exc}"

        if st.session_state.get("summary"):
            st.markdown(st.session_state.summary)

    with qna_tab:
        st.subheader("Q&A")
        st.caption("Ask a question and get an answer grounded in the document.")
        question = st.text_input(
            "Your question",
            placeholder="Example: What are the main skills mentioned?",
        )
        if st.button("Ask PaperMind", type="primary", disabled=not bool(question.strip()), use_container_width=True):
            with st.spinner("Searching the document and preparing an answer..."):
                try:
                    st.session_state.answer = brain.qna(question.strip())
                except Exception as exc:
                    logger.exception("QnA failed")
                    st.session_state.answer = f"Answer unavailable: {exc}"

        if st.session_state.get("answer"):
            st.markdown(st.session_state.answer)


if __name__ == "__main__":
    main()
