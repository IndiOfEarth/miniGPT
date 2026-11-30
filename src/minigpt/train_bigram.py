""" 
Training the bigram baseline model on Tiny Shakespeare
This is run from the project root with:
    uv run python src/minigpt/train_bigram.py
"""

from pathlib import Path

import torch
from minigpt.data import build_vocab, decode, encode, get_batch, split_text
from minigpt.model import BigramLanguageModel

# Hyperparameters: "if I change this, am I trying to get a better model?"
# SETTINGS - in one place
BATCH_SIZE = 32      # B: how many windows the model looks at per step
BLOCK_SIZE = 8       # T: how many characters in each window
MAX_STEPS = 3000     # how many times we update the weights
EVAL_INTERVAL = 300  # print the score every 300 steps
EVAL_ITERS = 50      # how many batches to average when scoring
LEARNING_RATE = 1e-2 # how big each weight update is
SEED = 1337          # fixed seed, so every run gives the same result

# This bit works out where the data to train on should be
# Get the PROJECT ROOT first - go up two folders from train_bigram.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Where it should be:
DATA_PATH = PROJECT_ROOT / "data" / "input.txt"

def main():
    # --------------------------------------------------------------------
    # 1. Load the text and turn it into tensors of IDs
    text = DATA_PATH.read_text(encoding="utf-8")
    # Split the text (80/10/10), so no validation text leaks into training.
    train_text, val_text, test_text = split_text(text)

    # Build the vocabulary from training text
    stoi, itos = build_vocab(train_text)
    vocab_size = len(stoi) # +1 because ID 0 is kept for unknown characters

    # Text -> Becomes list of IDs -> 1-D tensor of whole numbers (dtype long)
    # Embedding tables and cross-entropy both need long (integer) IDs
    # test_text stays untouched until the end of the project.
    train_data = torch.tensor(encode(train_text, stoi), dtype=torch.long)
    val_data = torch.tensor(encode(val_text, stoi), dtype=torch.long)

    print(f"vocab size: {vocab_size}")
    print(f"train: {len(train_data):,} chars | val: {len(val_data):,} chars")

    # --------------------------------------------------------------------
    # 2. Seeds makes the run repeatable
    torch.manual_seed(SEED) # this fixes the model's random starting weights
    batch_gen = torch.Generator().manual_seed(SEED)

    # --------------------------------------------------------------------
    # 3. Create the model and the optimiser
    # model.parameters() gives AdamW every number in the 66x66 table, so it knows what it's allowed to change.
    # parameter count: 66 x 66 = 4356

    model = BigramLanguageModel(vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE) # AdamW is the rule that nudges weights after every step
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}")

    # --------------------------------------------------------------------
    # Checks the model's loss -> Is the model actually getting any better?
    # Averages the batches to get a steadier estimate (based on EVAL_ITERS)
    # The result is loss - how wrong is the model - lower is better.
    @torch.no_grad() # doesn't update the model
    def estimate_loss():
        model.eval()
        scores = {} # a dictionary for the two results
        # Run everything on training data, then validation data
        for name, data in [("train", train_data), ("val", val_data)]:
            losses = torch.zeros(EVAL_ITERS) # Makes a list of empty slots, one per test batch
            # For each batch...
            for i in range(EVAL_ITERS):
                # Grabs random chunks of text. x is the input, y is the correct next character at each position
                x, y = get_batch(data, BATCH_SIZE, BLOCK_SIZE, generator=batch_gen)
                # The model guesses and gets scored. _ means "ignore the first output" (the raw guesses)
                # Remember this calls the forward() pass
                _, loss = model(x, y) 
                
                # Turns the score into a plain number and put it in slot i
                losses[i] = loss.item()
            scores[name] = losses.mean().item() # Averages all 50 scores
        model.train() # back to training mode
        return scores

    # --------------------------------------------------------------------
    # 4. The training loop
    for step in range(MAX_STEPS + 1):
        # Every 300 steps (and at step 0), print the score on train AND val.
        # Evaluate, then train
        if step % EVAL_INTERVAL == 0:
            scores = estimate_loss() # Called at the top of the loop every 300 steps
            print(f"step {step:4d} | train loss {scores['train']:.4f} | val loss {scores['val']:.4f}")
            if step == MAX_STEPS:
                break

        # a) Get a random batch of practice questions (x) and answers (y).
        x, y = get_batch(train_data, BATCH_SIZE, BLOCK_SIZE, generator=batch_gen)
        # b) Forward: the model guesses, and the loss scores the guess.
        _, loss = model(x, y)
        # c) Clear the old gradients (otherwise PyTorch adds them together).
        optimizer.zero_grad(set_to_none=True)
        # d) Backward: work out which way to nudge each weight.
        loss.backward()
        # e) Step: actually nudge the weights.
        optimizer.step()
        
    # --------------------------------------------------------------------
    # 5. Generating some text
    # Starts from a single newline character. Shape [1, 1] = 1 row, 1 character.
    start = torch.tensor([[stoi["\n"]]], dtype=torch.long)
    # .generate() adds 300 new characters
    out = model.generate(start, max_new_tokens=300, generator=batch_gen) # [1, 301]
    print("\n--- sample ---")
    # out[0] takes the single row and decode turns it back into text
    print(decode(out[0], itos)) # out[0] = the first row

    print("\n--- write these down ---")
    print(f"final val loss: {scores['val']:.4f}")
    print(f"parameters:     {n_params:,}")


if __name__ == "__main__":
    main()