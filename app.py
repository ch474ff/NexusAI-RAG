
import streamlit as st

from src.hybrid_retriever import HybridRetriever
from src.generator import generate_answer
from src.query_classifier import classify_query


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="NexusAI Research Assistant",
    page_icon="🔎",
    layout="wide"
)


# ---------------- INITIALIZE RETRIEVER ----------------

@st.cache_resource
def load_retriever():
    return HybridRetriever(top_k=3)


retriever = load_retriever()


# ---------------- USER INTERFACE ----------------

st.title("🔎 NexusAI Research Assistant")

st.caption(
    "An evidence-based AI research assistant "
    "powered by hybrid retrieval and local LLMs."
)

st.divider()

st.subheader("Ask a question")

question = st.text_area(
    "Enter your question about the Panama Papers dataset:",
    placeholder="e.g. Which banks were mentioned in the investigation?",
    height=100
)


if st.button("Generate Answer", type="primary"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:

        try:
            # STEP 1: CLASSIFY THE QUERY

            with st.spinner("Understanding your question..."):
                classification = classify_query(question)

            category = classification["category"]

            st.subheader("Query classification")

            st.write(f"**Category:** {category}")
            st.caption(classification["reason"])

            # STEP 2: HANDLE IRRELEVANT QUERIES

            if category == "IRRELEVANT":

                st.warning(
                    "This question is outside the scope of "
                    "the Panama Papers research corpus. "
                    "Please ask a question related to the investigation."
                )

            # STEP 3: HANDLE AMBIGUOUS QUERIES

            elif category == "AMBIGUOUS":

                st.info(
                    "Your question needs a little more detail "
                    "before I can answer it."
                )

                st.markdown(
                    f"**Could you clarify?** "
                    f"{classification['clarification']}"
                )

            # STEP 4: PROCESS RELEVANT QUERIES

            elif category == "RELEVANT":

                with st.spinner(
                    "Retrieving evidence and generating answer..."
                ):

                    # Hybrid retrieval
                    retrieved_chunks = retriever.retrieve(question)

                    # Evidence evaluation and answer generation
                    result = generate_answer(
                        question,
                        retrieved_chunks,
                        return_details=True
                    )

                st.subheader("Answer")

                if not result["evidence_sufficient"]:
                    st.warning(result["answer"])
                else:
                    st.markdown(result["answer"])

                st.caption(
                    "Evidence assessment: "
                    + (
                        "Sufficient"
                        if result["evidence_sufficient"]
                        else "Insufficient"
                    )
                )

                # Evidence assessment details
                with st.expander("Evidence assessment details"):
                    st.write(result["evidence_reason"])

                # Retrieved evidence
                st.subheader("Retrieved Evidence")

                if not retrieved_chunks:

                    st.info("No relevant documents were retrieved.")

                else:

                    for index, chunk in enumerate(
                        retrieved_chunks, start=1
                    ):

                        metadata = chunk.get("metadata", {})

                        document_id = metadata.get(
                            "document_id", "Unknown document"
                        )

                        rrf_score = chunk.get("rrf_score")
                        semantic_similarity = chunk.get(
                            "semantic_similarity"
                        )
                        bm25_score = chunk.get("bm25_score")

                        score_details = []

                        if rrf_score is not None:
                            score_details.append(
                                f"RRF: {rrf_score:.6f}"
                            )

                        if semantic_similarity is not None:
                            score_details.append(
                                f"Semantic similarity: "
                                f"{semantic_similarity:.4f}"
                            )

                        if bm25_score is not None:
                            score_details.append(
                                f"BM25: {bm25_score:.4f}"
                            )

                        score_text = " | ".join(score_details)

                        with st.expander(
                            f"{index}. {document_id} — {score_text}"
                        ):

                            st.write(chunk.get("text", ""))

                            st.caption(
                                f"Chunk ID: "
                                f"{chunk.get('chunk_id', 'N/A')}"
                            )

                            if metadata.get("title"):
                                st.caption(
                                    f"Title: {metadata['title']}"
                                )

            # Classification diagnostics
            with st.expander("Query classification details"):
                st.json(classification)

        except Exception as error:
            st.error(f"An error occurred: {error}")


st.divider()

st.caption(
    "NexusAI | Answers are grounded in the provided research corpus. "
    "A citation does not independently establish the truth of a claim."
)
