import streamlit as st
import weaviate
from weaviate.classes.config import Property, DataType, Configure
from langchain_community.document_loaders import PyPDFLoader
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import tempfile

# ------------------------------------------------------
# 1️⃣ Connect to Weaviate
# ------------------------------------------------------
client = weaviate.connect_to_custom(
    http_host="localhost",
    http_port=8080,
    http_secure=False,
    grpc_host="localhost",
    grpc_port=50051,
    grpc_secure=False
)

# ------------------------------------------------------
# 2️⃣ Load Models (Fast + Stable)
# ------------------------------------------------------
embedder = SentenceTransformer("all-MiniLM-L6-v2")

model_name = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
llm = pipeline("text2text-generation", model=model, tokenizer=tokenizer)


# ------------------------------------------------------
# 3️⃣ Streamlit UI
# ------------------------------------------------------
st.title("📚 Ultra-Fast PDF RAG Chatbot")
st.caption("Fast Retrieval • Stable Weaviate • Flan-T5 Reasoning")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])


# ------------------------------------------------------
# 4️⃣ Create Collection (New Weaviate Format)
# ------------------------------------------------------
if "Docs" not in client.collections.list_all():
    client.collections.create(
        name="Docs",
        properties=[
            Property(name="filename", data_type=DataType.TEXT),
            Property(name="content", data_type=DataType.TEXT),
        ],
        vectorizer_config=Configure.Vectorizer.none(),
        vector_index_config=Configure.VectorIndex.hnsw()
    )

collection = client.collections.get("Docs")


# ------------------------------------------------------
# 5️⃣ PDF Ingestion
# ------------------------------------------------------
if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        pdf_path = tmp.name

    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    texts = [p.page_content for p in pages]
    vectors = embedder.encode(texts)

    for i, text in enumerate(texts):
        collection.data.insert(
            properties={
                "filename": f"Page_{i+1}",
                "content": text
            },
            vector=vectors[i]
        )

    st.success(f"Inserted {len(texts)} pages into Weaviate!")


# ------------------------------------------------------
# 6️⃣ Query + LLM Answering
# ------------------------------------------------------
query = st.text_input("Ask a question:")

if query:
    query_vec = embedder.encode([query])[0]

    results = collection.query.near_vector(
        near_vector=query_vec,
        limit=3
    )

    if not results.objects:
        st.warning("No results found.")
    else:
        context = "\n\n".join([obj.properties["content"] for obj in results.objects])

        prompt = (
            "You are a helpful assistant. Answer ONLY from the context.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\nAnswer clearly and accurately:"
        )

        answer = llm(prompt, max_length=200, temperature=0.0)[0]["generated_text"]

        st.subheader("Answer")
        st.write(answer)

        with st.expander("Retrieved Context"):
            st.write(context)
