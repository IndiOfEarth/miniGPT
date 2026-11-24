# data.py contains the data pipeline
# 1. Turns the dataset into training examples that the model can train on
# 2. Turns the model's numbers back into text so you can read the output.

# Data Pipeline
# input.txt -> split_text -> build_vocab (from train only) -> encode each split -> torch.tensor -> get_batch -> (x, y) -> model

import torch

UNK_CHAR = "\ufffd"

# Builds the vocabulary - a list of every unique character in the training text.
# Each gets an integer token ID (character-level tokenisation)
# Creates two lookup tables: stoi (string-to-index) and itos(index-to-string)
    # stoi: {"a": 1, "b": 2, "n": 3}
    # itos: {1: "a", 2:"b", 3: "n"}
# ID 0 is for the unknown token 
def build_vocab(train_text: str) -> tuple[dict[str, int], dict[int, str]]:
    """Return (stoi, itos). ID 0 is reserved for unknown characters."""
    # 1. create a sorted set using train_text (pulls all unique characters)
    uni_chars = sorted(set(train_text))
    # 2. enumerate over the sorted character set
    stoi, itos = {UNK_CHAR: 0}, {0: UNK_CHAR}
    for idx, char in enumerate(uni_chars, start=1):
        # 3. add each to stoi dict (start at 1, account for unknown at 0) and itos dict
        stoi[char] = idx
        itos[idx] = char
    # 4. return a tuple of (stoi, itos)
    return stoi, itos


# turns characters into IDs
def encode(text: str, stoi: dict[str, int]) -> list[int]:
    """Characters -> IDs. Unseen characters become 0."""
    # 1. initialise the integer encoding list
    encoding = []
    # 2. for each char in text, lookup in stoi
    for char in text:
        # 3. add to the integer encoding list
        # .get returns 0 (the unknown ID) when char isn't in the vocabulary
        encoding.append(stoi.get(char, 0))
    # 4. return integer encoding list
    return encoding


# turns token IDs back to text
def decode(ids, itos: dict[int, str]) -> str:
    """IDs -> text. Accept a list or a 1-D tensor."""
    # 1. intialised decoded_string
    decoding = ""
    # 1b. a tensor yields tensor(5), not 5, when looped over - convert to plain ints first
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    # 2. for each id in the tensor, lookup in itos
    for i in ids:
        # 3. concatenate to the string
        decoding += itos[i]
    # 4. return the string
    return decoding


# the train/validation/test split
def split_text(text: str, 
               train_frac=0.8, 
               val_frac=0.1) -> tuple[str, str, str]:
    """Continuous split: first 80% / next 10% / last 10%."""
    # 1. store the length of the text in a variable
    length = len(text)
    # 2. find the first cut point = length * train_frac, turned into an int
    train_end = int(length * train_frac)
    # 3. find the second cut point = first cut point + (length x val_frac, turned into an int)
    val_end = train_end + int(length * val_frac)
    # 4. slice out the three pieces.
    # 5. return them as a tuple: return train, val, test
    return text[:train_end], text[train_end:val_end], text[val_end:]
 

# gets a random sample batch of training examples to train on.
# provide a batch_size, block_size and it returns inputs,x and targets y, with shape [B, T]
# batch_size (B): how many windows the model processes in parallel
# block_size (T): the context length, which is how many characters the model sees at once
# y is x shifted one character to the right -> x="bana", y="anan
# a next-token prediction setup - one window of T characters gives the model T training examples
# self-supervised - the text supplies its own answers, so no one has to label anything
# seeded generator - makes the random batches the same on every run.
def get_batch(data: torch.Tensor, 
              batch_size: int, 
              block_size: int,
              generator: torch.Generator | None = None):
    """data: 1-D tensor of IDs from ONE split.
    Returns x, y, each tensors of shape [batch_size, block_size], with y one step ahead of x."""
    # 1. Pick random valid start points (exclusive upper bound is len(data) - block_size)
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)

    # 2 & 3. Slice x and y for each start index and stack into [batch_size, block_size]
    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])

    return x, y