import streamlit as st

from rag_backend_updated import run_rag_pipeline


st.set_page_config(
    page_title="Medical Guideline Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f4f7f6; }
    .block-container { max-width: 1180px; padding-top: 2.5rem; }
    [data-testid="stSidebar"] { background: #123c3a; }
    [data-testid="stSidebar"] * { color: #eef7f2; }
    .eyebrow { color: #2f8177; font-size: .78rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }
    .hero h1 { color: #123c3a; font-size: clamp(2rem, 5vw, 3.8rem); line-height: 1.02; margin: .35rem 0 .8rem; }
    .hero p { color: #526a67; font-size: 1.08rem; max-width: 670px; }
    .answer-panel { background: #ffffff; border-left: 5px solid #e2a84b; border-radius: 8px; padding: 1.2rem 1.4rem; box-shadow: 0 8px 24px rgba(18,60,58,.08); }
    .answer-label { color: #b27a24; font-size: .78rem; font-weight: 800; letter-spacing: .1em; text-transform: uppercase; }
    div[data-testid="stForm"] { background: #ffffff; border: 1px solid #dce8e4; border-radius: 8px; padding: 1rem; box-shadow: 0 8px 24px rgba(18,60,58,.06); }
    .disclaimer { color: #687b78; font-size: .82rem; border-top: 1px solid #dce8e4; padding-top: .8rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🩺 Medical RAG")
    st.caption("Guideline-grounded information assistant")
    st.divider()
    st.markdown("### What you can ask")
    st.markdown("- Symptoms and warning signs\n- General disease information\n- Prevention and care guidance")
    st.info("This tool provides general information from medical guidelines. It does not diagnose or replace a clinician.")

st.markdown(
    "<div class='hero'><div class='eyebrow'>Evidence-led answers</div>"
    "<h1>Medical Guideline Assistant</h1>"
    "<p>Ask a general medical question and explore an answer grounded in official guideline documents.</p></div>",
    unsafe_allow_html=True,
)

with st.form("question_form"):
    user_query = st.text_input(
        "Your question",
        placeholder="e.g. What are the warning signs of severe dengue?",
        label_visibility="visible",
    )
    submitted = st.form_submit_button("Ask", use_container_width=True)

if submitted:

    if not user_query.strip():

        st.warning(
            "Please enter a question."
        )

    else:

        with st.spinner(
            "Searching medical guidelines..."
        ):

            try:

                result = run_rag_pipeline(
                    user_query
                )


                st.markdown("<div class='answer-panel'>", unsafe_allow_html=True)
                st.markdown("<div class='answer-label'>Guideline answer</div>", unsafe_allow_html=True)
                st.markdown(result["answer"])
                st.markdown("</div>", unsafe_allow_html=True)

                st.caption(
                    "Query type: "
                    f"{result.get('classification', 'N/A')}  ·  "
                    f"Retrieval: {result.get('status', 'N/A')}"
                )


                # ==================================================
                # Show RAG details only when pipeline was executed
                # ==================================================

                if (
                    result["status"]
                    in [
                        "success",
                        "no_context",
                    ]
                ):

                    with st.expander("🔍 Explore retrieval and safety details"):
                        stats = result.get("retrieval_stats", {})
                        summary_col1, summary_col2 = st.columns(2)

                        with summary_col1:
                            st.metric(
                                "Total chunks",
                                stats.get("retrieved_chunks", 0),
                            )

                        with summary_col2:
                            st.metric(
                                "Sources",
                                len(result.get("sources", [])),
                            )

                        st.divider()

                        # ==========================================
                        # 1. Input Guardrail
                        # ==========================================

                        st.subheader(
                            "1. Input Guardrail"
                        )

                        st.write(
                            f"**Query Classification:** "
                            f"`{result.get('classification', 'N/A')}`"
                        )

                        st.divider()


                        # ==========================================
                        # 2. HyDE Document
                        # ==========================================

                        st.subheader(
                            "2. HyDE Hypothetical Document"
                        )

                        hyde_document = result.get(
                            "hyde_document"
                        )

                        if hyde_document:

                            st.info(
                                hyde_document
                            )

                        else:

                            st.write(
                                "No HyDE document generated."
                            )

                        st.divider()


                        # ==========================================
                        # 3. Hybrid Retrieval + Reranking
                        # ==========================================

                        st.subheader(
                            "3. Hybrid Retrieval + Reranking"
                        )

                        reranked_results = result.get(
                            "reranked_results",
                            []
                        )

                        if reranked_results:

                            for item in reranked_results:

                                st.markdown(
                                    f"### Result {item['rank']}"
                                )

                                col1, col2 = st.columns(2)

                                with col1:

                                    st.write(
                                        f"**Document:** "
                                        f"{item['document']}"
                                    )

                                    st.write(
                                        f"**Page:** "
                                        f"{item['page']}"
                                    )

                                    st.write(
                                        f"**Chunk ID:** "
                                        f"`{item['chunk_id']}`"
                                    )

                                with col2:

                                    st.write(
                                        f"**Qdrant Hybrid Score:** "
                                        f"{item['qdrant_score']:.4f}"
                                    )

                                    st.write(
                                        f"**Reranker Score:** "
                                        f"{item['rerank_score']:.4f}"
                                    )

                                st.write(
                                    "**Content Preview:**"
                                )

                                st.code(
                                    item[
                                        "content_preview"
                                    ],
                                    language=None
                                )

                                st.divider()

                        else:

                            st.write(
                                "No reranked results available."
                            )


                        # ==========================================
                        # 4. CRAG Grading
                        # ==========================================

                        st.subheader(
                            "4. CRAG Grading"
                        )

                        crag_results = result.get(
                            "crag_results",
                            []
                        )

                        if crag_results:

                            for i, item in enumerate(
                                crag_results,
                                start=1
                            ):

                                if item.get(
                                    "relevant"
                                ):

                                    status = (
                                        "✅ Relevant"
                                    )

                                else:

                                    status = (
                                        "❌ Not Relevant"
                                    )


                                st.markdown(
                                    f"### Result {i} "
                                    f"— {status}"
                                )

                                st.write(
                                    f"**Document:** "
                                    f"{item.get('document')}"
                                )

                                st.write(
                                    f"**Page:** "
                                    f"{item.get('page')}"
                                )

                                st.write(
                                    f"**Chunk ID:** "
                                    f"`{item.get('chunk_id')}`"
                                )

                                st.write(
                                    f"**Qdrant Score:** "
                                    f"{item.get('qdrant_score')}"
                                )

                                st.write(
                                    f"**Reranker Score:** "
                                    f"{item.get('rerank_score')}"
                                )

                                st.write(
                                    f"**CRAG Score:** "
                                    f"{item.get('crag_score')}"
                                )

                                st.write(
                                    f"**Reason:** "
                                    f"{item.get('reason')}"
                                )

                                st.divider()

                        else:

                            st.write(
                                "No CRAG grading results available."
                            )


                        # ==========================================
                        # 5. CRAG Retrieval Quality
                        # ==========================================

                        st.subheader(
                            "5. CRAG Retrieval Quality"
                        )

                        retrieval_stats = result.get(
                            "retrieval_stats",
                            {}
                        )

                        col1, col2, col3 = st.columns(3)

                        with col1:

                            st.metric(
                                "Retrieved Chunks",
                                retrieval_stats.get(
                                    "retrieved_chunks",
                                    0
                                )
                            )

                        with col2:

                            st.metric(
                                "Relevant Chunks",
                                retrieval_stats.get(
                                    "relevant_chunks",
                                    0
                                )
                            )

                        with col3:

                            decision = (
                                retrieval_stats.get(
                                    "decision",
                                    result.get(
                                        "retrieval_decision",
                                        "N/A"
                                    )
                                )
                            )

                            st.metric(
                                "Decision",
                                str(
                                    decision
                                ).upper()
                            )

                        st.divider()


                        # ==========================================
                        # 6. Query Rewrite
                        # ==========================================

                        st.subheader(
                            "6. Corrective Query Rewrite"
                        )

                        rewritten_query = result.get(
                            "rewritten_query"
                        )

                        if rewritten_query:

                            st.info(
                                rewritten_query
                            )

                        else:

                            st.write(
                                "Query rewriting was not required."
                            )

                        st.divider()


                        # ==========================================
                        # 7. Corrective Retrieval
                        # ==========================================

                        st.subheader(
                            "7. Corrective Retrieval"
                        )

                        corrective_results = result.get(
                            "corrective_results",
                            []
                        )

                        if corrective_results:

                            for i, item in enumerate(
                                corrective_results,
                                start=1
                            ):

                                if item.get(
                                    "relevant"
                                ):

                                    status = (
                                        "✅ Relevant"
                                    )

                                else:

                                    status = (
                                        "❌ Not Relevant"
                                    )


                                st.markdown(
                                    f"### Corrective Result {i} "
                                    f"— {status}"
                                )

                                st.write(
                                    f"**Document:** "
                                    f"{item.get('document')}"
                                )

                                st.write(
                                    f"**Page:** "
                                    f"{item.get('page')}"
                                )

                                st.write(
                                    f"**Chunk ID:** "
                                    f"`{item.get('chunk_id')}`"
                                )

                                st.write(
                                    f"**Qdrant Score:** "
                                    f"{item.get('qdrant_score')}"
                                )

                                st.write(
                                    f"**CRAG Score:** "
                                    f"{item.get('crag_score')}"
                                )

                                st.write(
                                    f"**Reason:** "
                                    f"{item.get('reason')}"
                                )

                                st.divider()

                        else:

                            st.write(
                                "Corrective retrieval was not required."
                            )


                        # ==========================================
                        # 8. Final Documents Before Deduplication
                        # ==========================================

                        st.subheader(
                            "8. Final Documents Before Deduplication"
                        )

                        before_docs = result.get(
                            "final_docs_before_dedup",
                            []
                        )

                        st.write(
                            f"**Total chunks:** "
                            f"{len(before_docs)}"
                        )

                        if before_docs:

                            for i, doc in enumerate(
                                before_docs,
                                start=1
                            ):

                                st.write(
                                    f"{i}. "
                                    f"`{doc.get('chunk_id')}`"
                                    f" | "
                                    f"{doc.get('document')}"
                                    f" | "
                                    f"Page {doc.get('page')}"
                                )

                        else:

                            st.write(
                                "No final documents available "
                                "before deduplication."
                            )

                        st.divider()


                        # ==========================================
                        # 9. Final Documents After Deduplication
                        # ==========================================

                        st.subheader(
                            "9. Final Documents After Deduplication"
                        )

                        after_docs = result.get(
                            "final_docs_after_dedup",
                            []
                        )

                        st.write(
                            f"**Unique chunks:** "
                            f"{len(after_docs)}"
                        )

                        if after_docs:

                            for i, doc in enumerate(
                                after_docs,
                                start=1
                            ):

                                st.write(
                                    f"{i}. "
                                    f"`{doc.get('chunk_id')}`"
                                    f" | "
                                    f"{doc.get('document')}"
                                    f" | "
                                    f"Page {doc.get('page')}"
                                )

                        else:

                            st.write(
                                "No final documents available "
                                "after deduplication."
                            )

                        st.divider()


                        # ==========================================
                        # 10. Output Guardrail
                        # ==========================================

                        st.subheader(
                            "10. Output Guardrail"
                        )

                        output_classification = result.get(
                            "output_classification"
                        )

                        if output_classification:

                            if (
                                output_classification
                                == "SAFE"
                            ):

                                st.success(
                                    f"Output Classification: "
                                    f"{output_classification}"
                                )

                            else:

                                st.warning(
                                    f"Output Classification: "
                                    f"{output_classification}"
                                )

                        else:

                            st.info(
                                "Output guardrail was not executed "
                                "because no final answer was generated."
                            )


                    # ==================================================
                    # Sources
                    # ==================================================

                    if result.get(
                        "sources"
                    ):

                        with st.expander(
                            "📚 Sources"
                        ):

                            for source in result[
                                "sources"
                            ]:

                                st.write(
                                    f"**Document:** "
                                    f"{source['document']}"
                                )

                                st.write(
                                    f"**Page:** "
                                    f"{source['page']}"
                                )

                                st.write(
                                    f"**Chunk ID:** "
                                    f"`{source['chunk_id']}`"
                                )

                                st.divider()


            except Exception as e:

                st.error(
                    f"An error occurred: {e}"
                )