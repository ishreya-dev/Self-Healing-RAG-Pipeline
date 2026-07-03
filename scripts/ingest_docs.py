"""
Document ingestion and chunking for the RAG pipeline.

Chunks raw documents into the Chunk schema used by the retriever.
Per TRD Section 8.3: produces a list[Chunk] pickled for scripts/build_index.py to consume.

Usage:
    python -m scripts.ingest_docs --input_dir ./raw_docs --chunk_size 500 --overlap 50
"""
from __future__ import annotations

import argparse
import pickle
import re
from pathlib import Path
from typing import List

from graph.state import Chunk
from observability.logger import get_logger

logger = get_logger(__name__)


class IngestionError(Exception):
    """Raised when document ingestion fails."""
    pass


def split_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split text into overlapping chunks.
    
    Args:
        text: Text to split
        chunk_size: Maximum number of words per chunk
        overlap: Number of overlapping words between chunks
        
    Returns:
        List of text chunks
        
    Raises:
        ValueError: If chunk_size or overlap are invalid
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if overlap < 0:
        raise ValueError(f"overlap must be non-negative, got {overlap}")
    if overlap >= chunk_size:
        raise ValueError(f"overlap ({overlap}) must be less than chunk_size ({chunk_size})")
    
    words = re.split(r"\s+", text.strip())
    if not words:
        return []
    
    chunks = []
    step = max(1, chunk_size - overlap)
    
    for i in range(0, len(words), step):
        end_idx = min(i + chunk_size, len(words))
        piece = " ".join(words[i:end_idx])
        if piece:
            chunks.append(piece)
        if end_idx >= len(words):
            break
    
    logger.debug(f"Split text into {len(chunks)} chunks (chunk_size={chunk_size}, overlap={overlap})")
    return chunks


def ingest(input_dir: str, chunk_size: int = 500, overlap: int = 50) -> List[Chunk]:
    """Ingest all text files from a directory and split them into chunks.
    
    Args:
        input_dir: Directory containing text files to ingest
        chunk_size: Maximum number of words per chunk
        overlap: Number of overlapping words between chunks
        
    Returns:
        List of Chunk objects with text and metadata
        
    Raises:
        IngestionError: If ingestion fails
    """
    try:
        input_path = Path(input_dir)
        if not input_path.exists():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        if not input_path.is_dir():
            raise NotADirectoryError(f"Input path is not a directory: {input_dir}")
        
        chunks: List[Chunk] = []
        txt_files = sorted(input_path.glob("**/*.txt"))
        
        if not txt_files:
            logger.warning(f"No .txt files found in {input_dir}")
            return chunks
        
        for path in txt_files:
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
                text_chunks = split_text(text, chunk_size, overlap)
                
                for i, piece in enumerate(text_chunks):
                    chunk = Chunk(
                        id=f"{path.stem}_chunk_{i}",
                        text=piece,
                        metadata={
                            "document_id": path.stem,
                            "section": f"chunk_{i}",
                            "source_path": str(path),
                        },
                    )
                    chunks.append(chunk)
                
                logger.debug(f"Ingested {len(text_chunks)} chunks from {path.name}")
                
            except Exception as exc:
                logger.warning(f"Failed to ingest {path}: {exc}")
                continue
        
        logger.info(
            f"Ingested {len(chunks)} chunks from {len(txt_files)} files in {input_dir}",
            extra={
                "fields": {
                    "chunks_count": len(chunks),
                    "files_count": len(txt_files),
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                }
            },
        )
        
        return chunks
        
    except Exception as exc:
        logger.error(f"Ingestion failed: {exc}", exc_info=True)
        raise IngestionError(f"Ingestion failed: {exc}") from exc


def save_chunks(chunks: List[Chunk], output_path: str) -> None:
    """Save chunks to a pickle file.
    
    Args:
        chunks: List of Chunk objects to save
        output_path: Path to save the pickle file
        
    Raises:
        IngestionError: If saving fails
    """
    try:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "wb") as f:
            pickle.dump(chunks, f)
        
        logger.info(f"Saved {len(chunks)} chunks to {output_path}")
        
    except Exception as exc:
        logger.error(f"Failed to save chunks: {exc}", exc_info=True)
        raise IngestionError(f"Failed to save chunks: {exc}") from exc


def main() -> None:
    """Main entry point for document ingestion."""
    parser = argparse.ArgumentParser(
        description="Ingest and chunk raw documents for the RAG pipeline"
    )
    parser.add_argument(
        "--input_dir",
        required=True,
        help="Directory containing text files to ingest",
    )
    parser.add_argument(
        "--output",
        default="data/raw_chunks.pkl",
        help="Path to save pickled chunks",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=500,
        help="Maximum number of words per chunk",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=50,
        help="Number of overlapping words between chunks",
    )
    args = parser.parse_args()

    try:
        logger.info("Starting document ingestion")
        
        # Ingest documents
        chunks = ingest(args.input_dir, args.chunk_size, args.overlap)
        
        if not chunks:
            logger.warning("No chunks were created, exiting")
            return
        
        # Save chunks
        save_chunks(chunks, args.output)
        
        logger.info(
            "Document ingestion completed successfully",
            extra={
                "fields": {
                    "chunks_count": len(chunks),
                    "input_dir": args.input_dir,
                    "output_path": args.output,
                }
            },
        )
        
        print(f"✓ Ingested {len(chunks)} chunks from {args.input_dir}")
        print(f"✓ Saved to: {args.output}")
        
    except IngestionError as exc:
        logger.error(f"Ingestion failed: {exc}")
        print(f"✗ Ingestion failed: {exc}")
        raise SystemExit(1) from exc
    except Exception as exc:
        logger.error(f"Unexpected error during ingestion: {exc}", exc_info=True)
        print(f"✗ Unexpected error: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
