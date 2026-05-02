from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_mistralai import ChatMistralAI
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

loader = PyPDFLoader("doliprane.pdf")
pages = loader.load()

chunk_size = 1000
chunk_overlap = 200
splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
chunks = splitter.split_documents(pages)

model_name = "all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(model_name=model_name)
vectorstore = FAISS.from_documents(chunks, embeddings)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

template = """Tu es un assistant spécialisé en pharmacologie.
Utilise uniquement le contexte suivant pour répondre à la question.
Si tu ne trouves pas la réponse dans le contexte, dis-le clairement.

Contexte : {context}

Question : {question}

Réponse :"""

prompt = PromptTemplate(input_variables=["context", "question"], template=template)

load_dotenv()
api_key = os.getenv("MISTRAL_API_KEY")
llm = ChatMistralAI(model="mistral-small-latest", api_key=api_key)

chain = {"context": retriever, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()
while True:
    question = input("\nTa question : ")
    reponse = chain.invoke(question)
    print(reponse)