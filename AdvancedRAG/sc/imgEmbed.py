import glob
import os

from langchain_experimental.open_clip import OpenCLIPEmbeddings

paths = glob.glob("../images/**/*.jpeg",recursive=True)
embedding_model = OpenCLIPEmbeddings()

embeddings = embedding_model.embed_image(paths)

print(embeddings[0])
