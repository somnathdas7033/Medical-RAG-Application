# Import of the required libraries
from dotenv import load_dotenv
from groq import Groq

#from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
#from langchain_qdrant import QdrantVectorStore
from langchain_qdrant import QdrantVectorStore, RetrievalMode, FastEmbedSparse
from pathlib import Path

from guardrails1 import check_query_safety
from sentence_transformers import CrossEncoder

# Load environment variables from .env file
load_dotenv()

# initilize the groq client

client = Groq()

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
    #similarity search in the vector DB with  scores

    search_results = vector_db.similarity_search_with_score(
        query=user_query,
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

        print("\nContent:")
        print(doc.page_content)





    context = "\n\n".join(
    [
        f"Document: {doc.metadata.get('document')}\n"
        f"Page: {doc.metadata.get('page')}\n"
        f"Content: {doc.page_content}"
        for (doc, qdrant_score), rerank_score in top_results
    ]
    )

    SYSTEM_PROMPT = f"""
    You are a medical RAG assistant.

    Answer the user's question ONLY using the medical
    guideline context provided below.

    Do not use outside knowledge.

    If the answer cannot be found in the provided context,
    say that the information is not available in the
    retrieved medical guidelines.

    Always mention the relevant document/page when possible.

    Medical guideline context:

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

    print("\n" + "=" * 70)
    print("FINAL ANSWER")
    print("=" * 70)

    print(chat_completion.choices[0].message.content)