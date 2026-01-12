from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from sentence_transformers import SentenceTransformer
import uuid
import os

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))

encoder = SentenceTransformer("all-MiniLM-L6-v2")


def ingest_scouting_reports():
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    collection = "scouting_reports"

    if not client.collection_exists(collection):
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )

    # Dummy Scouting Reports
    reports = [
        {
            "text": "Caleb Williams holds the ball too long under pressure.",
            "player": "Caleb Williams",
        },
        {
            "text": "Jayden Daniels shows elite acceleration but must protect his frame.",
            "player": "Jayden Daniels",
        },
        {
            "text": "Brock Bowers excels in YAC and route versatility.",
            "player": "Brock Bowers",
        },
        {
            "text": "Bijan Robinson is explosive in open space and has elite vision as a runner.",
            "player": "Bijan Robinson",
        },
        {
            "text": "Jaxon Smith-Njigba has exceptional hands and route precision.",
            "player": "Jaxon Smith-Njigba",
        },
        {
            "text": "Marcelino Ballard displays great coverage instincts but can struggle in press man.",
            "player": "Marcelino Ballard",
        },
        {
            "text": "Will Anderson Jr. is relentless as a pass rusher but occasionally loses containment.",
            "player": "Will Anderson Jr.",
        },
        {
            "text": "Jahmyr Gibbs is quick and elusive, but ball security must improve.",
            "player": "Jahmyr Gibbs",
        },
        {
            "text": "Zach Charbonnet shows power running ability but needs to improve pass protection.",
            "player": "Zach Charbonnet",
        },
        {
            "text": "Trevor Penning has great size and strength but needs better footwork in pass blocking.",
            "player": "Trevor Penning",
        },
        {
            "text": "Tyler Linderbaum is technically sound but can get overpowered in double-team situations.",
            "player": "Tyler Linderbaum",
        },
        {
            "text": "Christian Gonzalez has elite coverage skills but needs experience against top-tier receivers.",
            "player": "Christian Gonzalez",
        },
        {
            "text": "Calijah Kancey plays with high motor and gap discipline but lacks ideal size for edge.",
            "player": "Calijah Kancey",
        },
        {
            "text": "Jaxon Kohler is a strong interior lineman but needs more agility in pulling schemes.",
            "player": "Jaxon Kohler",
        },
        {
            "text": "Peter Skoronski is versatile across the line but occasionally telegraphs his blocks.",
            "player": "Peter Skoronski",
        },
    ]

    points = []
    for r in reports:
        vector = encoder.encode(r["text"]).tolist()
        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={"player": r["player"], "report": r["text"]},
            )
        )

    client.upsert(collection, points=points)
    print("Scouting reports ingested into Qdrant.")


if __name__ == "__main__":
    ingest_scouting_reports()
