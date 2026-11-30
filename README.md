# MiniGPT and Interactive Playground

I'm building a small language model I can train, inspect and demonstrate. It connects to my interest in language models with hands-on deep learning. Each feature creates a reason to learn a specific concept. I'll implement the model in PyTorch, train it from random initial weights, then create an interactive playground showing next-character predictions, generation and attention.

### The Bigram Language Model

Running the Bigram Language model produced Shakespeare-like gibberish - that is, it generated new characters and even tried to write it with capitalised names, colons and line breaks, but it's ultimately just gibberish.

Trained on 892,315 characters.
Validated on 111,539 characters.

Final Validation Loss: 2.5036 (after 3000 steps)
Parameters: 4536