
import chromadb
from FlagEmbedding import BGEM3FlagModel
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "merged_db"
COLLECTION_NAME = "dotm_all"

MODEL_NAME = "BAAI/bge-m3"

DEFAULT_TOP_K = 5

# Available document sources
SOURCES = {
    "1": {
        "name": "ALL DOCUMENTS",
        "source_document": None,
    },
    "2": {
        "name": "AIN",
        "source_document": "ain_2049",
    },
    "3": {
        "name": "NIYAMAWALI",
        "source_document": "niyam_2054",
    },
    "4": {
        "name": "KARYABIDHI",
        "source_document": "nirdeshika_2060",
    },
}


# ============================================================
# INITIALIZE CHROMADB
# ============================================================

def initialize_database():

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"\nDatabase directory not found:\n{DB_PATH}\n\n"
            "Run build_vector_db.py first."
        )

    print("\nConnecting to ChromaDB...")

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    try:
        collection = client.get_collection(
            name=COLLECTION_NAME
        )
    except Exception as error:
        raise RuntimeError(
            f"Could not find collection '{COLLECTION_NAME}'. "
            "Build the database first."
        ) from error

    count = collection.count()

    if count == 0:
        raise RuntimeError(
            "The collection exists but contains no records."
        )

    print("Database connected successfully.")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Total records: {count}")

    return collection


# ============================================================
# LOAD BGE-M3 MODEL
# ============================================================

def load_embedding_model():

    print("\nLoading BGE-M3 embedding model...")
    print(f"Model: {MODEL_NAME}")

    model = BGEM3FlagModel(
        MODEL_NAME,
        use_fp16=True,
    )

    print("BGE-M3 loaded successfully.")

    return model


# ============================================================
# GENERATE QUERY EMBEDDING
# ============================================================

def generate_query_embedding(model, query):

    output = model.encode(
        [query],
        batch_size=1,
        max_length=8192,
    )

    dense_embedding = output["dense_vecs"][0]

    # Convert NumPy array to a regular Python list
    query_embedding = dense_embedding.tolist()

    if len(query_embedding) != 1024:
        raise ValueError(
            "Incorrect query embedding dimension. "
            f"Expected 1024, got {len(query_embedding)}."
        )

    return query_embedding


# ============================================================
# SEARCH VECTOR DATABASE
# ============================================================

def search_database(
    collection,
    model,
    query,
    top_k=DEFAULT_TOP_K,
    source_document=None,
):

    if not query.strip():
        print("Please enter a valid question.")
        return

    if top_k < 1:
        print("top_k must be at least 1.")
        return

    print("\nGenerating query embedding...")

    query_embedding = generate_query_embedding(
        model,
        query,
    )

    # Build metadata filter
    where_filter = None

    if source_document is not None:
        where_filter = {
            "source_document": source_document
        }

    # Do not request more results than available records
    available_count = collection.count(
        where=where_filter
    ) if where_filter else collection.count()

    if available_count == 0:
        print("No records found for this document source.")
        return

    result_count = min(top_k, available_count)

    print("Searching vector database...")

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=result_count,
        where=where_filter,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    print("\n" + "=" * 75)
    print("SEARCH RESULTS")
    print("=" * 75)

    print(f"\nQuestion: {query}")
    print(f"Results found: {len(ids)}")

    for index in range(len(ids)):

        chunk_id = ids[index]
        document = documents[index] or ""
        metadata = metadatas[index] or {}
        distance = distances[index]

        # ChromaDB uses cosine distance.
        similarity = 1.0 - distance

        print("\n" + "-" * 75)
        print(f"RESULT {index + 1}")
        print("-" * 75)

        print(f"Chunk ID: {chunk_id}")

        print(
            f"Source: "
            f"{metadata.get('source_document', 'N/A')}"
        )

        print(
            f"Document Type: "
            f"{metadata.get('document_type', 'N/A')}"
        )

        print(
            f"Legal Year: "
            f"{metadata.get('legal_year', 'N/A')}"
        )

        print(
            f"Chapter: "
            f"{metadata.get('chapter', 'N/A')}"
        )

        print(
            f"Clause Number: "
            f"{metadata.get('clause_number', 'N/A')}"
        )

        print(
            f"Subclause Number: "
            f"{metadata.get('subclause_number', 'N/A')}"
        )

        print(
            f"Title: "
            f"{metadata.get('title', 'N/A')}"
        )

        print(
            f"Content Type: "
            f"{metadata.get('content_type', 'N/A')}"
        )

        print(
            f"Cosine Distance: {distance:.4f}"
        )

        print(
            f"Cosine Similarity: {similarity:.4f}"
        )

        print("\nDocument Content:")
        print("-" * 75)
        print(document)

        summary = metadata.get("summary")

        if summary:
            print("\nSummary:")
            print(summary)

    print("\n" + "=" * 75)


# ============================================================
# SELECT DOCUMENT SOURCE
# ============================================================

def select_source():

    print("\nSELECT DOCUMENT SOURCE")
    print("-" * 45)

    for key, source in SOURCES.items():
        print(f"{key}. {source['name']}")

    while True:

        choice = input("\nSelect source (1-4): ").strip()

        if choice in SOURCES:
            return SOURCES[choice]

        print("Invalid choice. Please select 1, 2, 3, or 4.")


# ============================================================
# INTERACTIVE QUERY LOOP
# ============================================================

def interactive_query(collection, model):

    print("\n" + "=" * 65)
    print("DOTM LEGAL DOCUMENT SEARCH SYSTEM")
    print("=" * 65)

    print("\nAvailable commands:")
    print("  Enter a question to search.")
    print("  Type 'source' to change document source.")
    print("  Type 'exit' to quit.")

    selected_source = select_source()

    while True:

        print("\n" + "-" * 65)

        query = input("\nEnter your question: ").strip()

        if query.lower() in ["exit", "quit"]:
            print("\nExiting search system.")
            break

        if query.lower() == "source":
            selected_source = select_source()
            continue

        if not query:
            print("Question cannot be empty.")
            continue

        # Ask for number of results
        top_k_input = input(
            f"Number of results (default {DEFAULT_TOP_K}): "
        ).strip()

        if not top_k_input:
            top_k = DEFAULT_TOP_K
        else:
            try:
                top_k = int(top_k_input)

                if top_k < 1:
                    print("Please enter a positive number.")
                    continue

            except ValueError:
                print("Invalid number. Using default top_k.")
                top_k = DEFAULT_TOP_K

        try:

            search_database(
                collection=collection,
                model=model,
                query=query,
                top_k=top_k,
                source_document=selected_source[
                    "source_document"
                ],
            )

        except Exception as error:

            print("\nAn error occurred during search:")
            print(error)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nInitializing DOTM search system...")

    # Connect to database
    collection = initialize_database()

    # Load embedding model only once
    model = load_embedding_model()

    # Start interactive search
    interactive_query(
        collection=collection,
        model=model,
    )


if __name__ == "__main__":
    main()
