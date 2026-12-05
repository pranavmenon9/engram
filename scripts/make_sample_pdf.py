"""Generate data/sample_docs/neural_networks.pdf (2 pages) so the sample folder has a PDF."""
import pymupdf

pages = [
    "Neural networks. A neural network is a stack of layers of simple units. Each unit computes a "
    "weighted sum of its inputs and applies a non-linear activation such as ReLU. Training adjusts "
    "the weights with backpropagation.",
    "Transformers. A transformer uses self-attention so every token can look at every other token. "
    "This replaced recurrent networks for language tasks because it trains in parallel.",
]
doc = pymupdf.open()
for text in pages:
    doc.new_page().insert_textbox(pymupdf.Rect(72, 72, 520, 700), text, fontsize=12)
doc.save("data/sample_docs/neural_networks.pdf")
