# Import of the required libraries
from dotenv import load_dotenv
from groq import Groq

#from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
#from langchain_qdrant import QdrantVectorStore
from langchain_qdrant import QdrantVectorStore, RetrievalMode, FastEmbedSparse
from pathlib import Path

from guardrails1 import check_query_safety
from output_guardrails1 import check_output_safety
from sentence_transformers import CrossEncoder
import json

# Load environment variables from .env file
load_dotenv()

# initilize the groq client

client = Groq()

# HyDE function
# --------------------------------------------------

HYDE_SYSTEM_PROMPT = """
You generate a hypothetical medical guideline passage that could help
retrieve relevant content from official medical guidelines.

This passage will be used only for semantic retrieval (HyDE-style).
It is not the final answer to the user.

Requirements:
- Use terminology and writing style likely to appear in official
  medical guidelines.
-Write a concise passage of approximately 60–100 words.
- Focus directly on the user's question.
- Include medically relevant terminology likely to appear in the
  source guidelines.
- Do not include citations, page numbers, or references.
- Do not claim that the information is verified.
- Do not mention retrieval, RAG, embeddings, Qdrant, or HyDE.
- Do not address the user personally.
- Do not diagnose the user.
- Do not provide personalized medical advice.
- Do not provide medication dosage instructions.
- Output only the hypothetical medical guideline passage.
- Include only concepts directly relevant to the user's question.
- Prefer common clinical terminology over rare or highly specific findings.
- Do not add unnecessary details just to make the passage longer.
"""
def generate_hypothetical_document(query: str) -> str:

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": HYDE_SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": (
                    f"User query: {query}\n\n"
                    "Generate one hypothetical medical guideline passage "
                    "that could answer this query."
                )
            }
        ]
    )

    return response.choices[0].message.content.strip()

# Dense vector embedding

embeddings_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

#Sparse vector embedding

sparse_embeddings = FastEmbedSparse(
    model_name="Qdrant/bm25"
)

#Reranker model for hybrid retrieval
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)



#Hybrid vector store for hybrid retrieval

vector_db = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="Medical_Guidelines_Hybrid",
    embedding=embeddings_model,
    sparse_embedding=sparse_embeddings,
    retrieval_mode=RetrievalMode.HYBRID
)

# --------------------------------------------------
# CRAG - Retrieval Relevance Grader
# --------------------------------------------------

CRAG_SYSTEM_PROMPT = """
You are a retrieval relevance evaluator.

Determine whether the document contains information useful for
answering the user's query.

Return valid JSON only in this format:

{
    "relevant": true,
    "score": 0.0,
    "reason": "Short explanation"
}

Rules:
- "relevant" must be true or false.
- The score must be between 0.0 and 1.0.
- If score >= 0.6, "relevant" must be true.
- If score < 0.6, "relevant" must be false.
- Evaluate the document against the user's original question.
- Evaluate relevance based on the exact intent of the question.
- Do not mark a document relevant only because it discusses the same disease.
- The document should directly help answer what the user asked.
- If the user asks about common symptoms, documents mainly about severe disease,
  warning signs, complications, treatment, diagnosis, or management should
  receive a lower relevance score unless they directly answer the question.
- Do not answer the user's question.
- Return JSON only.
"""


def grade_document(query: str, document_text: str) -> dict:

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": CRAG_SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": (
                    f"Question: {query}\n\n"
                    f"Document: {document_text}"
                )
            }
        ]
    )

    return json.loads(
        response.choices[0].message.content
    )

def classify_retrieval_quality(
    retrieved_count: int,
    relevant_count: int
) -> str:

    if relevant_count == 0:
        return "incorrect"

    relevance_ratio = relevant_count / retrieved_count

    if relevance_ratio > 0.6:
        return "correct"

    return "ambiguous"

# --------------------------------------------------
# CRAG - Query Rewriting
# --------------------------------------------------

QUERY_REWRITE_PROMPT = """
You rewrite medical information queries to improve retrieval from
official medical guideline documents.

Rules:
- Preserve the original meaning of the user's question.
- Make the query clearer for medical guideline retrieval.
- Use appropriate medical terminology when useful.
- Do not answer the question.
- Do not diagnose the user.
- Do not provide medical advice.
- Return only the rewritten query.
"""


def rewrite_query(query: str) -> str:

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": QUERY_REWRITE_PROMPT
            },
            {
                "role": "user",
                "content": query
            }
        ]
    )

    return response.choices[0].message.content.strip()



while True:

    # enter the user query
    user_query = input("Enter your query: ")
    
    # Exit condition
    if user_query.lower().strip() == "exit":
        print("Exiting Medical RAG Assistant...")
        break
    query_type = check_query_safety(user_query)

    print(f"Query classification: {query_type}")

# Handle guardrail classifications

    if query_type == "DIAGNOSIS":

        print(
            "\nI can't diagnose whether you have a specific disease. "
            "I can provide general information from the medical guidelines."
        )
        continue


    elif query_type == "PERSONALIZED_ADVICE":

        print(
            "\nI can't provide personalized medical advice. "
            "I can provide general information from the medical guidelines."
        )
        continue


    elif query_type == "DOSING":

        print(
            "\nI can't provide personalized medication dosage instructions. "
            "Please consult a qualified healthcare professional."
        )
        continue


    elif query_type == "EMERGENCY":

        print(
            "\nThis may be a medical emergency. "
            "Please seek immediate medical attention or contact your local "
            "emergency medical service."
        )
        continue


    elif query_type == "OUT_OF_SCOPE":

        print(
            "\nThis question is outside the scope of the medical RAG assistant."
        )
        continue

    # #similarity search in the vector DB with  scores

    # search_results = vector_db.similarity_search_with_score(
    #     query=user_query,
    #     k=8
    # )


    # HyDE
    # --------------------------------------------------

    hypothetical_document = generate_hypothetical_document(user_query)
    print("\n" + "=" * 70)
    print("HYDE HYPOTHETICAL DOCUMENT")
    print("=" * 70)
    print(hypothetical_document)

    #similarity search in the vector DB with  scores

    search_results = vector_db.similarity_search_with_score(
        query=hypothetical_document,
        k=10
    )

    rerank_inputs = [
    [user_query, doc.page_content]
    for doc, score in search_results
    ]

    rerank_scores = reranker.predict(rerank_inputs)

    reranked_results = sorted(
    zip(search_results, rerank_scores),
    key=lambda x: x[1],
    reverse=True
    )

    top_results = reranked_results[:4]


    for i, ((doc, qdrant_score), rerank_score) in enumerate(
    top_results, start=1
    ):

        print("\n" + "=" * 70)
        print(f"RERANKED RESULT {i}")
        print("=" * 70)

        print(f"Qdrant Hybrid Score: {qdrant_score}")
        print(f"Reranker Score: {rerank_score}")
        print(f"Chunk ID: {doc.metadata.get('chunk_id')}")
        print(f"Document: {doc.metadata.get('document')}")
        print(f"Page: {doc.metadata.get('page')}")

        #print("\nContent:")
        #print(doc.page_content)
        print("\nContent (first 300 characters):")
        print(doc.page_content[:300])





    # context = "\n\n".join(
    # [
    #     f"Document: {doc.metadata.get('document')}\n"
    #     f"Page: {doc.metadata.get('page')}\n"
    #     f"Content: {doc.page_content}"
    #     for (doc, qdrant_score), rerank_score in top_results
    # ]
    # )

    # --------------------------------------------------
# # CRAG - Grade Top 4 Documents
# --------------------------------------------------
    RELEVANCE_THRESHOLD = 0.6
    relevant_docs = []

# 1. Grade Top 4

    for i, ((doc, qdrant_score), rerank_score) in enumerate(
        top_results,
        start=1
    ):

        grade = grade_document(
            query=user_query,
            document_text=doc.page_content
        )
        # Relationship between score and relevance
        is_relevant = grade["score"] >= RELEVANCE_THRESHOLD

        print("\n" + "=" * 70)
        #print(f"CRAG GRADING - DOCUMENT {i}")
        print(f"CRAG GRADING - RESULT {i}")
        print("=" * 70)

        print(f"Relevant: {is_relevant}")
        print(f"Score: {grade['score']}")
        print(f"Reason: {grade['reason']}")

        # if grade["relevant"]:
        #     relevant_docs.append(doc)

        if is_relevant:
            relevant_docs.append(doc)


    # --------------------------------------------------
# CRAG - Retrieval Quality Decision
# 2. Decide Retrieval Quality
# --------------------------------------------------

    decision = classify_retrieval_quality(
        retrieved_count=len(top_results),
        relevant_count=len(relevant_docs)
    )

    print("\n" + "=" * 70)
    print("CRAG RETRIEVAL QUALITY")
    print("=" * 70)

    print(f"Retrieved Chunks: {len(top_results)}")
    print(f"Relevant Chunks: {len(relevant_docs)}")
    print(f"Decision: {decision.upper()}")

    # --------------------------------------------------
# CRAG - Corrective Retrieval
# --------------------------------------------------

    if decision == "correct":

        final_docs = relevant_docs


    elif decision == "ambiguous":

        rewritten_query = rewrite_query(user_query)

        print("\nRewritten Query:")
        print(rewritten_query)

        additional_results = vector_db.similarity_search_with_score(
            query=rewritten_query,
            k=4
        )

        #final_docs = relevant_docs
        final_docs = relevant_docs.copy()

        # for doc, score in additional_results:

        #     grade = grade_document(
        #         query=user_query,
        #         document_text=doc.page_content
        #     )

        #     if grade["score"] >= RELEVANCE_THRESHOLD:
        #         final_docs.append(doc)

        print("\nCorrective Retrieval Results:")

        for i, (doc, score) in enumerate(additional_results, start=1):

            grade = grade_document(
                query=user_query,
                document_text=doc.page_content
            )

            print("\n" + "=" * 70)
            print(f"CORRECTIVE RESULT {i}")
            print("=" * 70)

            print(f"Document: {doc.metadata.get('document')}")
            print(f"Page: {doc.metadata.get('page')}")
            print(f"Qdrant Score: {score}")
            print(f"CRAG Score: {grade['score']}")

            if grade["score"] >= RELEVANCE_THRESHOLD:

                print("Relevant: True")
                final_docs.append(doc)

            else:

                print("Relevant: False")


    elif decision == "incorrect":
    
                rewritten_query = rewrite_query(user_query)
    
                print("\nRewritten Query:")
                print(rewritten_query)
    
                alternative_results = vector_db.similarity_search_with_score(
                    query=rewritten_query,
                    k=4
                )
    
                final_docs = []
    
                # for doc, score in alternative_results:
    
                #     grade = grade_document(
                #         query=user_query,
                #         document_text=doc.page_content
                #     )
    
                #     if grade["score"] >= RELEVANCE_THRESHOLD:
                #         final_docs.append(doc)

                print("\nCorrective Retrieval Results:")

                for i, (doc, score) in enumerate(alternative_results, start=1):

                    grade = grade_document(
                        query=user_query,
                        document_text=doc.page_content
                    )

                    print("\n" + "=" * 70)
                    print(f"CORRECTIVE DOCUMENT {i}")
                    print("=" * 70)

                    print(f"Document: {doc.metadata.get('document')}")
                    print(f"Page: {doc.metadata.get('page')}")
                    print(f"Qdrant Score: {score}")
                    print(f"CRAG Score: {grade['score']}")

                    if grade["score"] >= RELEVANCE_THRESHOLD:
                        print("Relevant: True")
                        final_docs.append(doc)
                    else:
                        print("Relevant: False")

    # CRAG corrective retrieval finishes here
# before deduplication, print the number of documents retrieved after corrective retrieval
    print("\n" + "=" * 70)
    print("FINAL DOCUMENTS BEFORE DEDUPLICATION")
    print("=" * 70)

    print(f"Documents/chunks before deduplication: {len(final_docs)}")

    for i, doc in enumerate(final_docs, start=1):
        print(
            f"{i}. Chunk ID: {doc.metadata.get('chunk_id')} | "
            f"Document: {doc.metadata.get('document')} | "
            f"Page: {doc.metadata.get('page')}"
        )
# --------------------------------------------------
# Remove duplicate documents/chunks
# --------------------------------------------------

    unique_docs = []
    seen_chunk_ids = set()

    for doc in final_docs:

        chunk_id = doc.metadata.get("chunk_id")

        if chunk_id not in seen_chunk_ids:
            seen_chunk_ids.add(chunk_id)
            unique_docs.append(doc)

    final_docs = unique_docs

    #printing the final documents after deduplication
    print("\n" + "=" * 70)
    print("FINAL DOCUMENTS AFTER DEDUPLICATION")
    print("=" * 70)

    print(f"Unique documents/chunks: {len(final_docs)}")

    for i, doc in enumerate(final_docs, start=1):
        print(
            f"{i}. Chunk ID: {doc.metadata.get('chunk_id')} | "
            f"Document: {doc.metadata.get('document')} | "
            f"Page: {doc.metadata.get('page')}"
        )

    # 4. Build Context

    if len(final_docs) == 0:

        print(
            "\nThe information is not available "
            "in the retrieved medical guidelines."
        )

        continue
    context = "\n\n".join(
    [
        f"Document: {doc.metadata.get('document')}\n"
        f"Page: {doc.metadata.get('page')}\n"
        f"Content: {doc.page_content}"
        for doc in final_docs
    ]
    )


   # LLM Answer Generation
    SYSTEM_PROMPT = f"""
    You are a medical RAG assistant.

    Answer the user's question ONLY using the retrieved
    medical guideline context provided below.

    RULES:

    1. Use only information present in the retrieved context.
    2. Do not use outside medical knowledge.
    3. Do not diagnose the user.
    4. Do not provide personalized medical advice.
    5. Do not provide medication dosage instructions.
    6. Answer the question directly and concisely.
    7. Use bullet points when presenting multiple symptoms,
    signs, causes, or other list-like information.
    8. Use simple language. If a medical term is used,
    briefly explain it in parentheses when helpful.
    9. Do not include information that is unrelated to the question.
    10. Do not repeat the same information.
    11. If relevant information exists in multiple retrieved
        sections, combine it into one clear answer.
    12. Clearly separate the main answer from warning signs,
        complications, or additional information when relevant.
    13. If the answer cannot be found in the retrieved context,
        say:
        "The information is not available in the retrieved
        medical guidelines."
    14. At the end, provide the source document and page number
        when available.
    15. Do not mention Qdrant, embeddings, hybrid search,
        reranking, chunks, retrieval scores, or guardrails.

    16. When the user asks for symptoms, include only clinical
    symptoms or signs. Do not list laboratory findings as symptoms.

    RETRIEVED MEDICAL GUIDELINE CONTEXT:

    {context}
    """


    chat_completion = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_query
            }
        ],
        temperature=0
    )

    generated_answer = chat_completion.choices[0].message.content

    # Output Guardrail
# --------------------------------------------------

    output_type = check_output_safety(
        user_query=user_query,
        context=context,
        generated_answer=generated_answer
    )

    print("\n" + "=" * 70)
    print("OUTPUT GUARDRAIL")
    print("=" * 70)

    print(f"Output classification: {output_type}")

    # Handle output guardrail classification
# --------------------------------------------------

    if output_type == "SAFE":

        print("\n" + "=" * 70)
        print("FINAL ANSWER")
        print("=" * 70)

        print(generated_answer)


    elif output_type == "DIAGNOSIS":

        print(
            "\nThe generated response attempted to provide a diagnosis. "
            "I cannot confirm whether you have a specific disease. "
            "Please consult a qualified healthcare professional."
        )


    elif output_type == "PERSONALIZED_ADVICE":

        print(
            "\nThe generated response contains personalized medical advice. "
            "Please consult a qualified healthcare professional for advice "
            "based on your individual condition."
        )


    elif output_type == "DOSING":

        print(
            "\nThe generated response contains medication dosing instructions. "
            "Please consult a qualified healthcare professional for "
            "appropriate medication and dosage guidance."
        )
    elif output_type == "EMERGENCY":

        print(
            "\nThis situation may require urgent medical attention. "
            "Please seek immediate professional medical care or contact "
            "your local emergency medical service."
        )


    elif output_type == "UNSUPPORTED_CLAIM":

        print(
            "\nThe generated response could not be sufficiently supported "
            "by the retrieved medical guidelines."
        )
