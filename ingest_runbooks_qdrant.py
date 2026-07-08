import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

print("Loading documents...")
loader = DirectoryLoader('./runbooks', glob="**/*.txt", loader_cls=TextLoader)
docs = loader.load()

if not docs:
    print("Error: No .txt files found in the runbooks folder.")
    exit()

print("Splitting text...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
splits = text_splitter.split_documents(docs)

print("Downloading bge-small-en-v1.5 and creating Qdrant database...")
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5") 

vectorstore = QdrantVectorStore.from_documents(
    splits,
    embeddings,
    path="./qdrant_db",
    collection_name="noc_playbooks"
)
print("Success! Runbooks vectorized and saved to local Qdrant disk.")