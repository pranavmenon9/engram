# Retrieval-Augmented Generation

## What is RAG
RAG retrieves relevant text chunks from a knowledge base and gives them to a language model as
context, so answers are grounded in real documents and can cite their sources.

## Chunking
Documents are split into overlapping chunks. Small chunks are precise but lose context; large
chunks keep context but dilute the embedding. Overlap keeps sentences on a boundary retrievable.

## Embeddings and vector search
Each chunk is converted to a vector by an embedding model. A question is embedded the same way, and
the vector database returns the chunks whose vectors are closest by cosine similarity.
