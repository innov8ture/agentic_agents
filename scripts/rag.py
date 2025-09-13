from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import os

load_dotenv()

# Folder containing PDFs
PDF_FOLDER = "pdfs"
VECTORSTORE_DIR = "template"

# Get all PDF files in folder
pdf_files = [
    os.path.join(PDF_FOLDER, f)
    for f in os.listdir(PDF_FOLDER)
    if f.lower().endswith(".pdf")
]

all_docs = []
for pdf_file in pdf_files:
    loader = PyPDFLoader(pdf_file)
    docs = loader.load()
    all_docs.extend(docs)

print(f"Total documents loaded: {len(all_docs)}")

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=20)
documents = text_splitter.split_documents(all_docs)
print(f"Total document chunks created: {len(documents)}")

# Create embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Create FAISS vectorstore
db = FAISS.from_documents(documents, embeddings)

# Save vectorstore
os.makedirs(VECTORSTORE_DIR, exist_ok=True)
db.save_local(VECTORSTORE_DIR)
print(f"✅ FAISS vectorstore saved in: {VECTORSTORE_DIR}/")
