# -*- coding: utf-8 -*-

class ChunkConfig:
    """Configuration for text chunking"""

    CHUNK_SIZE = 512              # Number of tokens/characters per chunk
    CHUNK_OVERLAP = 100           # Overlap between consecutive chunks
    TOKENIZER_ENCODING = "cl100k_base"  # OpenAI's tokenizer encoding


# Usage example
if __name__ == "__main__":
    print(f"Chunk Size: {ChunkConfig.CHUNK_SIZE}")
    print(f"Chunk Overlap: {ChunkConfig.CHUNK_OVERLAP}")
