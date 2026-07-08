import json
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

file_path = '/Users/db/Desktop/bah-ai-copilot/ml_training_dataset.json'

print(f"Loading data from {file_path}...")

# 1. Load the JSON file natively
with open(file_path, 'r', encoding='utf-8') as file:
    data = json.load(file)

# Handle both lists of objects and single large objects
if isinstance(data, dict):
    data = [data]

# 2. Convert JSON objects into LangChain Documents
docs = []
for item in data:
    # Convert each JSON object into a readable string
    text_content = json.dumps(item, indent=2)
    doc = Document(page_content=text_content, metadata={"source": file_path})
    docs.append(doc)

print(f"Loaded {len(docs)} JSON records. Splitting text...")

# 3. Split the text for the vector database
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
splits = text_splitter.split_documents(docs)

print("Vectorizing and adding to Qdrant...")

# 4. Embed and store in the existing Qdrant collection
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
vectorstore = QdrantVectorStore.from_documents(
    splits,
    embeddings,
    path="./qdrant_db",
    collection_name="noc_playbooks"
)

print("Success! JSON data vectorized and permanently added to Qdrant disk.")