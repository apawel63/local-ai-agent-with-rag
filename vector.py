# Vector Search is a database; it's going to be hosted locally on our own computer using ChromaDB
# Helps us quickly look up relevant info that we can pass to our model
# Our model can use that data to give us more contextually relevant response

# In this case, we will
# 1. Take entire csv file and save it in vector-enabled database
# 2. Everytime a question is asked
# ==> Lookup relevant docs in chroma db
# ==> Pass the docs to the LLM as a list of reviews
# ==> LLM searches through the reviews and answers our question

from langchain_ollama import OllamaEmbeddings # Embedding model takes text and converts it into vector of numbers that we can use to efficiently lookup data
from langchain_chroma import Chroma # Vector store
from langchain_core.documents import Document # We create documents and pass them to chroma database
import os
import pandas as pd

# bring in the csv file
df = pd.read_csv("realistic_restaurant_reviews.csv")

# define embeddings model from ollama
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# check if location for our chroma db already exists
db_location = "./chroma_langchain_db"
add_documents = not os.path.exists(db_location)

# If location for chroma db does not exist, then prepare data by converting it into documents
if (add_documents):
    documents = []
    ids = []
    
    for i, row in df.iterrows():
        document = Document(
            page_content=row["Title"] + " " + row["Review"], # important info that we will be querying the database by
            metadata={"rating": row["Rating"], "date": row["Date"]}, # additional info that we will grab, but won't be querying by the metadata
            id=str(i)
        )
        ids.append(str(i))
        documents.append(document)

# Initialize vector store
vector_store = Chroma(
    collection_name="restaurant_reviews",
    persist_directory=db_location,
    embedding_function=embeddings
)

# Add documents to vector store if vector store does not already exist
if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)

# Create retriever from the vector store that will allow us to grab relevant documents
retriever = vector_store.as_retriever(
    search_kwargs={"k": 5} # k = how many documents to retrieve and pass back to the model
)