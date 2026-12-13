import os
from enum import StrEnum
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pgvector.psycopg import register_vector
from pgvector import Vector

BASE_DIR = Path(__file__).resolve().parent
load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSIONS = 768
DATABASE_URL = os.environ["DATABASE_URL"]

class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"

def embed(texts: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    with genai.Client(api_key=os.environ["GEMINI_API_KEY"]) as client:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents= texts,
            config=types.EmbedContentConfig(
                output_dimensionality=DIMENSIONS,
                task_type= task_type
            )
        )
    return [embedding.values for embedding in response.embeddings]

def index_documents():
    paths = (BASE_DIR / "data" / "docs").glob("*")
    doc_texts = [path.read_text() for path in paths]

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXIST vector")
        conn.execute(f"""
                    CREATE TABLE IF NOT EXISTS chunks (
                        id SERIAL PRIMARY KEY,
                        content TEXT NOT NULL,
                        embedding vector({DIMENSIONS}) NOT NULL
                    )
                """)
        register_vector(conn)

        vectors = embed(texts=doc_texts, task_type="RETRIEVAL_DOCUMENT")

        for text, vector in zip(doc_texts, vectors):
            conn.execute(
                """
                    INSERT INTO chunks
                    VALUES (%s %s)
                """, (text, Vector(vector)))

