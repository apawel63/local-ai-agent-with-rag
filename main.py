# LangChain is a framework that makes it a lot easier for us to work with LLMs
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

# Ollama should be running in the background on your computer
# We can trigger Ollama to uitilize the models we pulled from code in Python

# 1. Specify model
model = OllamaLLM(model="llama3.2")


template = """
You are an expert in answering questions about a pizza restaurant

Here are some relevant reviews: {reviews}

Here is the question to answer: {question}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    print("\n\n-------------------------------")
    question = input("Ask your question (q to quit): ")
    print("\n\n")
    if question == "q":
        break
    
    # Pass search string to the retriever that we created in vector.py
    # Retriever will automatically embedd the question, go into the vector store, 
    # lookup all relevant reviews using a similarity search algorithm, 
    # grab the top 5 reviews, and pass this to our chain
    reviews = retriever.invoke(question)
    result = chain.invoke({"reviews": reviews, "question": question})
    print(result)