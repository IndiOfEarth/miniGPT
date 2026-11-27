import torch
from minigpt.data import build_vocab, encode, decode, split_text, get_batch, UNK_CHAR

# arrange -> act -> assert

def test_encode_then_decode_gives_back_original():
    # Arrange
    stoi, itos = build_vocab("banana")
    # Act
    result = decode(encode("banana", stoi), itos)
    # Assert
    assert result == "banana"

def test_encode_gives_known_ids():
    # Unique sorted characters are a, b, n  →  a=1, b=2, n=3  (0 is unknown)
    stoi, itos = build_vocab("banana")
    assert encode("banana", stoi) == [2, 1, 3, 1, 3, 1]

# Does an unknown character give an unknown value
def test_unknown_character_becomes_zero():
    # Arrange
    stoi, itos = build_vocab("banana")
    # Act & Assert
    assert encode("é", stoi) == [0]
    assert decode([0], itos) == UNK_CHAR

def test_decode_accepts_tensor():
    stoi, itos = build_vocab("banana")
    assert decode(torch.tensor([2, 1, 3]), itos) == "ban"

def test_split_sizes_and_order():
    # Split a string
    # Work out by hand what train, val and teset should be
    # Assert each one and assert train + val + test == text
    train, val, test = split_text("abcdefghij")
    assert train == "abcdefgh"
    assert val == "i"
    assert test == "j"
    assert train + val + test == "abcdefghij"

def test_get_batch_shapes():
    data = torch.arange(100)
    x, y = get_batch(data, 4, 8)
    assert x.shape == (4, 8)
    assert y.shape == (4, 8)
    assert x.dtype == torch.long

def test_targets_are_shifted_by_one():
    data = torch.arange(100)
    x, y = get_batch(data, 4, 8)
    assert torch.equal(y, x + 1)