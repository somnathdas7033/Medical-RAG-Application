from qdrant_client import QdrantClient

# Connect to local Qdrant
client = QdrantClient(
    url="http://localhost:6333"
)

# Get 2 points/chunks from your collection
points = client.scroll(
    collection_name="Medical_Guidelines",
    limit=2,
    with_vectors=True,
    with_payload=True
)[0]

# Display them
for point in points:
    print("=" * 80)

    print("ID:", point.id)

    print("\nVector dimensions:", len(point.vector))

    print("\nFirst 10 values of embedding:")
    print(point.vector[:10])

    print("\nFULL PAYLOAD:")
    print(point.payload)

    print("\nText:")
    print(point.payload.get("page_content", "")[:200])