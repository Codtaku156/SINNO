import os
import numpy as np
from google import genai
from google.genai import types
from qdrant_client import QdrantClient,  models

client = genai.Client(api_key="AQ.Ab8RN6JwjRyFJiJlYvPufIw3Ql9G8Skx-LNLdec3J_3EzBnX9g")
DataBase_API = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6OTk0YjAxMGQtZGE0Ni00OTVmLThlZWItNWUyZWJhMDRhOGViIn0.dqyQKBOOmUxGqFnZR3WcZNz94Jcyrpm3e-Hjx64iBdw"
texts = [
    "Cách chạy embedding bằng Python",
    "Tìm kiếm ngữ nghĩa trong tài liệu",
]

qdrant_client = QdrantClient(
    url="https://e17f6e26-6d7f-4302-9fb5-801d1ee3b553.australia-southeast1-0.gcp.cloud.qdrant.io", 
    api_key=DataBase_API,
)

response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=texts,
    config=types.EmbedContentConfig(output_dimensionality=512)
)
vectors = np.array([emb.values for emb in response.embeddings], dtype=np.float32)
vector_size = vectors.shape[1] 

DB_name = "test"
if not qdrant_client.collection_exists(collection_name=DB_name):
    qdrant_client.create_collection(
        collection_name=DB_name,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE,
        ),
    )

points = [
    models.PointStruct(
        id=idx + 1,
        vector=vec.tolist(),
        payload={
            "text": text,
            "source": "demo",
        },
    )
    for idx, (vec, text) in enumerate(zip(vectors, texts))
]

operation_info = qdrant_client.upsert(
    collection_name=DB_name,
    points=points,
)
print("Trạng thái upsert:", operation_info.status)

# print("Shape:", vectors.shape)
# print("số chiều của vector:", vectors[1].size)
# for i in vectors[1]:
#     print(i, end = ' ')
# print("Vector đầu tiên (5 số đầu):", vectors)