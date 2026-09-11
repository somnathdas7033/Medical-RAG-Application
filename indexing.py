# Import of the required libraries
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
#from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from pathlib import Path


# Load environment variables from .env file
load_dotenv()

#File Path of the PDF document to be indexed


pdf_dir = Path(__file__).parent / "medical_guidelines"

# # Store documents from all PDFs

all_docs = []

for pdf_path in pdf_dir.glob("*.pdf"):

    print(f"Loading: {pdf_path.name}")

    loader = PyPDFLoader(file_path=pdf_path)

    pdf_docs = loader.load()

    #storing metadata

    for doc in pdf_docs:

        doc.metadata["source"] = "MOHFW"
        doc.metadata["document"] = pdf_path.name
        doc.metadata["doc_id"] = pdf_path.stem
    

    all_docs.extend(pdf_docs)



print(f"Total pages loaded: {len(all_docs)}")


#chunking the document 

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

split_docs = text_splitter.split_documents(all_docs)

print(f"Total chunks created: {len(split_docs)}")

# Add unique ID to every chunk

for i, doc in enumerate(split_docs):

    doc.metadata["chunk_id"] = f"chunk_{i}"



#vector embedding of the document chunks using HuggingFaceEmbeddings

embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")



#  Store embeddings in Qdrant
try:
    # Create a Qdrant vector store from the split documents and embeddings
    vector_store = QdrantVectorStore.from_documents(
        documents=split_docs,
        url="http://localhost:6333",
        collection_name="Medical_Guidelines",
        embedding=embeddings_model,
       
        
    )
    print("Indexing completed successfully.")
  

except Exception as e:
    print(f"Error while creating vector store: {e}")


