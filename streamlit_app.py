import streamlit as st

from rag_backend import run_rag_pipeline


st.set_page_config(
    page_title="Medical Guideline Assistant",
    page_icon="🩺"
)


st.title("Medical Guideline Assistant")

st.write(
    "Ask general medical questions based on "
    "the official medical guidelines."
)


user_query = st.text_input(
    "Enter your question:"
)


if st.button("Ask"):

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


                # ------------------------------
                # Main answer
                # ------------------------------

                st.subheader("Answer")

                st.write(
                    result["answer"]
                )


                # ------------------------------
                # Query classification
                # ------------------------------

                st.caption(
                    f"Query classification: "
                    f"{result['classification']}"
                )


                # ------------------------------
                # Show details only if available
                # ------------------------------

                if (
                    result["status"]
                    in [
                        "success",
                        "no_context",
                    ]
                ):

                    with st.expander(
                        "RAG Pipeline Details"
                    ):

                        st.write(
                            "### HyDE Document"
                        )

                        st.write(
                            result[
                                "hyde_document"
                            ]
                        )


                        st.write(
                            "### CRAG Retrieval Decision"
                        )

                        st.write(
                            result[
                                "retrieval_decision"
                            ]
                        )


                        if result[
                            "rewritten_query"
                        ]:

                            st.write(
                                "### Rewritten Query"
                            )

                            st.write(
                                result[
                                    "rewritten_query"
                                ]
                            )


                        st.write(
                            "### CRAG Grading"
                        )

                        for item in result[
                            "crag_results"
                        ]:

                            st.write(
                                f"**{item['document']} "
                                f"- Page "
                                f"{item['page']}**"
                            )

                            st.write(
                                f"CRAG Score: "
                                f"{item['crag_score']}"
                            )

                            st.write(
                                f"Relevant: "
                                f"{item['relevant']}"
                            )

                            st.write(
                                f"Reason: "
                                f"{item['reason']}"
                            )

                            st.divider()


                    # ------------------------------
                    # Sources
                    # ------------------------------

                    if result["sources"]:

                        with st.expander(
                            "Sources"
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
                                    f"{source['chunk_id']}"
                                )

                                st.divider()


            except Exception as e:

                st.error(
                    f"An error occurred: {e}"
                )