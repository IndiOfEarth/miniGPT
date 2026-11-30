import torch
import math
from minigpt.model import BigramLanguageModel

def test_forward_shapes():
    # Arrange: a model for a 66-token vocab, and a batch of 4 windows x 8 characters
    model = BigramLanguageModel(vocab_size=66)
    idx = torch.zeros((4,8), dtype=torch.long) # all ID 0, which is fine for a shape test

    # Act
    logits, loss = model(idx)

    # Assert: one row of 66 scores for every one of the 4x8 positions
    assert logits.shape == (4, 8, 66)

def test_loss_is_none_without_targets():
    # Arrange: same as test_forward_shapes()
    model = BigramLanguageModel(vocab_size=66)
    idx = torch.zeros((4,8), dtype=torch.long) # all ID 0, which is fine for a shape test

    # Act: calls the model with no targets
    logits, loss = model(idx)

    # Assert
    assert loss is None

def test_initial_loss_near_ln_vocab():
    # Arrange
    torch.manual_seed(0)
    model = BigramLanguageModel(vocab_size=66)
    idx = torch.randint(0, 66, (4, 8))
    targets = torch.randint(0, 66, (4, 8))

    # Act
    _, loss = model(idx, targets)

    # Assert
    assert abs(loss.item() - math.log(66)) < 0.1

def test_generate_adds_tokens():
    # Arrange
    model = BigramLanguageModel(vocab_size=66)
    idx = torch.zeros((1,1), dtype=torch.long) # 1 window holding one characters

    # Act
    out = model.generate(idx, max_new_tokens=20) # asks for 20 more characters

    # Assert
    assert out.shape == (1, 21) # 1 starting + 20 new

