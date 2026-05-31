from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Product data
products = [
    "iPhone 15 with advanced camera",
    "Samsung Galaxy phone with AI features",
    "Dell laptop for programming",
    "Sony wireless headphones",
    "Apple smartwatch"
]

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Convert products into embeddings
embeddings = model.encode(products)

# Create FAISS database
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(np.array(embeddings))

print("🤖 E-Commerce AI Chatbot")
print("Type 'exit' to stop\n")

# Chat loop
while True:

    query = input("You: ")

    if query.lower() == "exit":
        print("Chatbot: Thank you!")
        break

    # Query embedding
    query_embedding = model.encode([query])

    # Search similar products
    distances, indices = index.search(np.array(query_embedding), k=1)

    # Get result
    result = products[indices[0][0]]

    print("Chatbot:", result)
    print()
