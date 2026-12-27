import base64
import glob
import os

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_experimental.open_clip import OpenCLIPEmbeddings

paths = glob.glob("../images/**/*.jpeg",recursive=True)

lc_docs =[]
def encode_image(path):
    with open(path,"rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

for path in paths:
    doc = Document(page_content=encode_image(path),
                    metadata={"source":path} )

lc_docs.append(doc)

vector_store = FAISS.from_documents(lc_docs, embedding=OpenCLIPEmbeddings())

retriever = vector_store.as_retriever()

docs = retriever.invoke(encode_image("../images/cat_1.jpeg"),k=4)

for doc in docs:
    print(doc.metadata)


#embedding_model = OpenCLIPEmbeddings()

#embeddings = embedding_model.embed_image(paths)

#print(embeddings[0])
