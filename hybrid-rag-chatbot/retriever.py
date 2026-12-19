import hashlib
from pathlib import Path

from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from config import (
    EMBEDDING_MODEL,
    COLLECTION_NAME,
    PERSIST_DIRECTORY,
    DISTANCE_METRIC,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
)


class DocumentRetriever:

    def __init__(self):

        self.embedding_model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            encode_kwargs={
                "normalize_embeddings": True
            }
        )

        self.vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self.embedding_model,
            persist_directory=PERSIST_DIRECTORY,
            collection_metadata={
                "hnsw:space": DISTANCE_METRIC
            }
        )

    @staticmethod
    def file_hash(file_path):

        digest = hashlib.sha256()

        with open(file_path, "rb") as file:
            for block in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):
                digest.update(block)

        return digest.hexdigest()

    def read_pdf(self, file_name, current_hash):

        reader = PdfReader(file_name)

        docs = []

        for page_number, page in enumerate(
            reader.pages,
            start=1
        ):

            text = page.extract_text() or ""

            if not text.strip():
                continue

            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(Path(file_name).resolve()),
                        "page": page_number,
                        "file_hash": current_hash
                    }
                )
            )

        return docs

    def split_documents(self, docs):

        splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )

        return splitter.split_documents(docs)

    def generate_ids(self, chunks):

        ids = []

        for index, chunk in enumerate(chunks):

            identity = (
                f"{chunk.metadata['source']}|"
                f"{chunk.metadata['page']}|"
                f"{index}|"
                f"{chunk.page_content}"
            )

            chunk_id = hashlib.sha256(
                identity.encode("utf-8")
            ).hexdigest()

            ids.append(chunk_id)

        return ids

    def index_pdf(self, file_name):
        file_path = Path(file_name).resolve()

        if not file_path.is_file():
            raise FileNotFoundError(file_path)

        current_hash = self.file_hash(file_path)
        source = str(file_path)

        existing = self.vector_store.get(
            where={"source": source},
            include=["metadatas"]
        )

        existing_ids = existing.get("ids", [])
        existing_metadata = existing.get("metadatas", [])

        if existing_ids:
            existing_hashes = {
                metadata.get("file_hash")
                for metadata in existing_metadata
                if metadata
            }

            if existing_hashes == {current_hash}:
                return 0

        # Read and process the new PDF before deleting old data.
        docs = self.read_pdf(str(file_path), current_hash)

        if not docs:
            raise ValueError(
                "No readable text found in PDF. "
                "The PDF may require OCR."
            )

        chunks = self.split_documents(docs)

        if not chunks:
            raise ValueError("No chunks generated from PDF.")

        ids = self.generate_ids(chunks)

        # Replace old documents only after successful processing.
        if existing_ids:
            self.vector_store.delete(ids=existing_ids)

        self.vector_store.add_documents(
            documents=chunks,
            ids=ids
        )

        return len(chunks)

    def retrieve(self, query):

        results = self.vector_store.similarity_search_with_score(
            query,
            k=TOP_K
        )

        return results
