import os
import uuid

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
llm = OpenAI(model_name="gpt-4o-mini")

data_dir = "../chapter_1/Big Star Collectibles"

files = os.listdir(data_dir)
file_texts = []
for file in files:
    print(f"Processing file: {file}")
    with open(f"{data_dir}/{file}", "r", encoding="utf-8") as f:
        file_text = f.read()
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=128, chunk_overlap=32, separators=["\n"])

    texts = text_splitter.split_text(file_text)
    start_indx = len(file_texts)
    for i, chunk_text in enumerate(texts):
        chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{file}:{i}"))
        token_len = text_splitter._length_function(chunk_text)
        file_texts.append(Document(page_content=chunk_text,
                                   metadata={
                                       "source": file,
                                       "doc_title": file.split(".")[0],
                                       "chunk_id":chunk_id,
                                       "token_length":token_len,
                                       "page_number": texts.index(chunk_text),
                                       "chunk_size": len(chunk_text),
                                       "chunk_num": i}))
        print ("Metadata : \n",file_texts[start_indx+i].metadata)
#print ("Page content : \n",file_texts[0].page_content)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
vector_store = FAISS.from_documents(file_texts, embeddings)

retriever = vector_store.as_retriever(top_k=4)

#retriever.invoke("What year the Big Star Collectibles started?")
template = """You are a helpful assistant that answers questions based on the context provided.Also cite the sources.
Question:{question}
Context:{context}
Answer: """

prompt = ChatPromptTemplate.from_template(template)

chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
        )

response = chain.invoke("What year the Big Star Collectibles started?")
print(response)
