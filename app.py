import streamlit as st
import weaviate
from weaviate.classes.config import Property, DataType, Configure
from langchain_community.document_loaders import PyPDFLoader
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import tempfile

# ----------------------------
# 1️⃣ Connect to Weaviate
# ----------------------------
client = weaviate.connect_to_custom(
    http_host="localhost",
    http_port=8080,
    http_secure=False,
    grpc_host="localhost",
    grpc_port=50051,
    grpc_secure=False
)

# ----------------------------
# 2️⃣ Setup models
# ----------------------------
embedder = SentenceTransformer("all-MiniLM-L6-v2")

model_name = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
llm = pipeline("text2text-generation", model=model, tokenizer=tokenizer)

# ----------------------------
# 3️⃣ Streamlit UI
# ----------------------------
st.title("📚 Local PDF RAG Chatbot (Tiny LLM + Weaviate)")
st.caption("Upload a PDF → Embed → Chat using Flan-T5-Small")

# Upload section
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

# ----------------------------
# 4️⃣ Collection setup
# ----------------------------
if "Docs" not in client.collections.list_all():
    client.collections.create(
        name="Docs",
        properties=[
            Property(name="filename", data_type=DataType.TEXT),
            Property(name="content", data_type=DataType.TEXT),
        ],
        vectorizer_config=Configure.Vectorizer.none()
    )

collection = client.collections.get("Docs")

# ----------------------------
# 5️⃣ PDF ingestion
# ----------------------------
if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        pdf_path = tmp.name

    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    texts = [p.page_content for p in pages]
    vectors = embedder.encode(texts)

    # Insert into Weaviate
    for i, text in enumerate(texts):
        collection.data.insert(
            properties={
                "filename": f"Page_{i+1}",
                "content": text
            },
            vector=vectors[i]
        )
    st.success(f"✅ Ingested {len(texts)} pages into Weaviate!")

# ----------------------------
# 6️⃣ Chat interface
# ----------------------------
query = st.text_input("💬 Ask something about your document:")

if query:
    # Embed query
    query_vector = embedder.encode([query])[0]

    # Retrieve relevant chunks
    results = collection.query.near_vector(
        near_vector=query_vector,
        limit=3
    )

    if not results.objects:
        st.warning("No matching data found in Weaviate.")
    else:
        context = "\n\n".join([r.properties['content'] for r in results.objects])

        # Build prompt
        prompt = f"Answer the question based only on the context below.\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:"

        # Generate answer
        response = llm(prompt, max_length=200, temperature=0.3)[0]['generated_text']

        st.subheader("🤖 Chatbot Answer")
        st.write(response)

        with st.expander("📄 Retrieved Context"):
            st.write(context)
