import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List
from app.schemas.chunking import DocumentRecord


class BaseParser(ABC):
    @abstractmethod
    def parse(self, file_path: Path) -> List[DocumentRecord]:
        raise NotImplementedError


class JSONCorpusParser(BaseParser):
    def parse(self, file_path: Path) -> List[DocumentRecord]:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        records = raw if isinstance(raw, list) else [raw]
        docs: List[DocumentRecord] = []

        for idx, item in enumerate(records):
            doc_id = str(item.get("doc_id") or item.get("id") or f"doc_{idx}")
            title = item.get("title")
            text = item.get("text") or item.get("content") or ""
            if not text.strip():
                continue
            docs.append(
                DocumentRecord(
                    doc_id=doc_id,
                    title=title,
                    text=text,
                    metadata={
                        "source_type": "json",
                        "source_file": file_path.name,
                        "supporting_facts": item.get("supporting_facts", []),
                    },
                )
            )
        return docs


class PDFDocumentParser(BaseParser):
    def parse(self, file_path: Path) -> List[DocumentRecord]:
        pages_text: List[tuple[int, str]] = []

        try:
            import fitz  # PyMuPDF

            doc = fitz.open(file_path)
            for page_num, page in enumerate(doc, start=1):
                txt = (page.get_text("text") or "").strip()
                if txt:
                    pages_text.append((page_num, txt))
            doc.close()
        except ImportError:
            from pypdf import PdfReader

            reader = PdfReader(str(file_path))
            for page_num, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    pages_text.append((page_num, txt))

        docs: List[DocumentRecord] = []
        for page_num, txt in pages_text:
            docs.append(
                DocumentRecord(
                    doc_id=f"{file_path.stem}_p{page_num}",
                    title=f"{file_path.stem} (Page {page_num})",
                    text=txt,
                    metadata={
                        "source_type": "pdf",
                        "source_file": file_path.name,
                        "page_number": page_num,
                    },
                )
            )
        return docs


def get_parser(file_path: Path) -> BaseParser:
    ext = file_path.suffix.lower()
    if ext == ".json":
        return JSONCorpusParser()
    if ext == ".pdf":
        return PDFDocumentParser()
    raise ValueError(f"Unsupported file extension: {ext}")