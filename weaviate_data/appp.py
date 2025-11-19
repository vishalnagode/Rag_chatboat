import weaviate
import time
import streamlit as st
from weaviate.classes.config import Property, DataType, Configure
from transformers import pipeline
import PyPDF2
import pandas as pd

# --- Weaviate Connection Handling ---
def wait_for_weaviate(timeout=60):
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            client = weaviate.connect_to_local()
            if client.is_ready():
                print("✅ Weaviate is ready.")
                return client
        except Exception:
            print("⏳ Waiting for Weaviate to start...")
        time.sleep(3)
    raise TimeoutError("❌ Weaviate did not start within the expected time.")

# --- MAIN APP EXECUTION ---
try:
    client = wait_for_weaviate()

    # --- Schema Setup ---
    existing = client.collections.list_all()
    if "Docs" in existing:
        print("🗑️ Deleting existing Docs collection...")
        client.collections.delete("Docs")

    # ✅ Modern syntax for Weaviate 1.27+
    collection = client.collections.create(
        name="Docs",
        description="Document chunks for RAG QA",
        properties=[
            Property(name="text", data_type=DataType.TEXT),
        ],
        vector_config={
            "text": Configure.Vectorizer.text2vec_transformers(
                vectorize_collection_name=False
            )
        },
    )
    print("✅ Created collection: Docs")

    # --- Streamlit App ---
    st.set_page_config(page_title="Local RAG Chatbot", layout="wide")
    st.title("🧠 Local RAG Chatbot (PDF/CSV/Excel + Tiny Flan-T5)")

    uploaded_file = st.file_uploader("Upload PDF, CSV, or Excel", type=["pdf", "csv", "xlsx"])
    query = st.text_input("Ask a question:")

    if uploaded_file:
        file_type = uploaded_file.name.split(".")[-1].lower()
        docs = []

        if file_type == "pdf":
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            for page in pdf_reader.pages:
                text = page.extract_text()
                if text:
                    docs.append(text)
        elif file_type == "csv":
            df = pd.read_csv(uploaded_file)
            docs.append(df.to_string())
        elif file_type == "xlsx":
            df = pd.read_excel(uploaded_file)
            docs.append(df.to_string())

        for chunk in docs:
            collection.data.insert(properties={"text": chunk})
        st.success("✅ File uploaded and stored in Weaviate!")

    if query:
        near_text = collection.query.near_text(query, limit=1)
        context = near_text.objects[0].properties["text"] if near_text.objects else "No context found."

        model_name = "google/flan-t5-small"
        qa_pipeline = pipeline("text2text-generation", model=model_name, device_map="auto")

        prompt = f"Context: {context}\n\nQuestion: {query}\nAnswer:"
        answer = qa_pipeline(prompt, max_new_tokens=100)[0]["generated_text"]

        st.subheader("📄 Context")
        st.write(context)
        st.subheader("💬 Answer")
        st.write(answer)

finally:
    try:
        client.close()
        print("🔒 Weaviate connection closed.")
    except Exception:
        pass
