import pandas as pd
import os
from langchain_core.documents import Document
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
import chromadb

def datacleaner(df: pd.DataFrame) -> pd.DataFrame:
    columns_to_drop = [
        "rotten_tomatoes_link",
        "tomatometer_status",
        "tomatometer_count",
        "audience_status",
        "audience_rating",
        "audience_count",
        "tomatometer_top_critics_count",
        "tomatometer_fresh_critics_count",
        "tomatometer_rotten_critics_count"
    ]
    df = df.drop(columns=columns_to_drop, errors='ignore')
    return df


class OllamaCSVVectorRAG:
    def __init__(self, llm_model="mistral", embedding_model="nomic-embed-text"):
        """Initialize Ollama-based RAG system"""
        self.llm = OllamaLLM(model=llm_model, temperature=0)
        self.embedder = OllamaEmbeddings(model=embedding_model)
        self.vectorstore = None
        self.retriever = None
        self.row_transform_prompt = ChatPromptTemplate.from_messages([
            ("system", """
            You are a data transformation assistant. Convert the given CSV row data into a natural, 
            coherent sentence that captures all the information from the row.
            
            Guidelines:
            - Include all column names and their corresponding values
            - Make it readable and natural
            - Preserve all important information
            - Keep it concise but complete
            
            Example:
            Headers: name, age, city, occupation
            Row: John Smith, 28, Boston, Software Engineer
            Output: John Smith is a 28-year-old Software Engineer who lives in Boston.
            """),
            ("human", "Headers: {headers}\n Row Data: {row_data}\n Convert this into a natural sentence:")
        ])
        self.transform_chain = self.row_transform_prompt | self.llm | StrOutputParser()

    def load_csv(self, file_path):
        try:
            df = pd.read_csv(file_path)
            print(f"Loaded CSV with {len(df)} rows and {len(df.columns)} columns")
            df = datacleaner(df)
            print(f"Cleaned CSV with {len(df)} rows and {len(df.columns)} columns")
            return df
        except Exception as e:
            print(f"Error loading CSV: {e}")
            return None

    def transform_row_to_sentence(self, row, headers):
        row_data = ", ".join([f"{col}: {row[col]}" for col in headers])
        headers_str = ", ".join(headers)
        try:
            sentence = self.transform_chain.invoke({"headers": headers_str, "row_data": row_data})
            return sentence.strip()
        except Exception as e:
            print(f"Error transforming row: {e}")
            return f"Record with {row_data}"

    def csv_to_documents(self, csv_path, max_rows=30):
        df = self.load_csv(csv_path)
        if df is None:
            return []
        headers = list(df.columns)
        documents = []
        print(f"Transforming first {max_rows} CSV rows to sentences using Ollama LLM...")

        # Limit to first 50 rows using .head()
        for idx, row in df.head(max_rows).iterrows():
            print(f"Processing row {idx + 1}/{min(max_rows, len(df))}", end='\r')
            sentence = self.transform_row_to_sentence(row, headers)
            doc = Document(page_content=sentence, metadata={"row_index": idx, "source_file": os.path.basename(csv_path),
                                                            **{col: str(row[col]) for col in headers}})
            documents.append(doc)
        print(f"\nTransformed {len(documents)} rows into sentences")
        return documents

    def create_vectorstore(self, documents, persist_directory="./chroma_ollama_db"):
        print("Creating embeddings and vector store using Ollama...")
        try:
            self.vectorstore = Chroma.from_documents(documents=documents, embedding=self.embedder, persist_directory=persist_directory)
            print(f"Vector store created with {len(documents)} documents")
            return self.vectorstore
        except Exception as e:
            print(f"Error creating vector store: {e}")
            return None

    def setup_retriever(self, k=5):
        if self.vectorstore:
            self.retriever = self.vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k})
            return self.retriever
        return None

    def process_csv(self, csv_path, persist_directory="./chroma_ollama_db", k=5):
        print(f"Processing CSV file: {csv_path}")
        documents = self.csv_to_documents(csv_path)
        if not documents:
            return False
        vectorstore = self.create_vectorstore(documents, persist_directory)
        if not vectorstore:
            return False
        self.setup_retriever(k)
        print("CSV processing complete!")
        return True

    def query(self, question, k=5):
        if not self.retriever:
            raise ValueError("Please process a CSV file first using process_csv()")
        print(f"Searching for: {question}")
        try:
            relevant_docs = self.retriever.get_relevant_documents(question)
            context = "\n\n".join([doc.page_content for doc in relevant_docs[:k]])
            rag_prompt = f"Based on the following context information, answer the question clearly and concisely.\nContext:\n{context}\nQuestion:\n{question}"
            answer = self.llm.invoke(rag_prompt)
            return answer, relevant_docs
        except Exception as e:
            print(f"Error during query: {e}")
            return None, []


# Example usage
if __name__ == "__main__":
    rag_system = OllamaCSVVectorRAG()

    # Path to your CSV file
    csv_file_path = r"C:\ccvv\data\rotten_tomatoes_movies.csv"

    # Process CSV to create vector embeddings
    success = rag_system.process_csv(csv_file_path)
    if not success:
        print("Failed to process CSV file.")
        exit(1)

    # Query example
    while True:
        query_text = input("You: ")

        if query_text.lower() in ["exit", "quit", "q"]:
            print("👋 Goodbye!")
            break

        answer, docs = rag_system.query(query_text)

        print("\nAnswer:")
        print(answer)

        print("\nRelated Documents:")
        for i, d in enumerate(docs):
            print(f"{i + 1}. {d.page_content}")
        print("-" * 50)
