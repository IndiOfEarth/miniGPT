import torch
import math
from minigpt.model import BigramLanguageModel, Head, MultiHeadAttention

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


# Testing the Attention Heads
# 1. The output has the right shape
# 2. Every row of attention weights sums to 1.
# 3. Every weight point at a future position is exactly 0
# 4. Changing later characters cannot change earlier outputs.

# Helper Function
def make_head():
    torch.manual_seed(0)
    return Head(n_embd=128, head_size=32, context_length=16)

def test_head_output_shape():
    # Arrange: a head and a batch of 2 windows x 8 characters x 128 numbers
    head = make_head()
    x = torch.randn(2, 8, 128)

    # Act
    out = head(x)

    # Assert: same batch and length as the input, but each vector is now head_size wide
    assert out.shape == (2, 8, 32)

def test_sum_of_weights():
    # Arrange: Each row of the weight grid should add to 100%. It is one character's attention spread over the character's it can see.
    head = make_head()
    x = torch.randn(2, 8, 128)

    # Act
    head(x)
    weights = head.last_weights # [2, 8, 8]
    row_sums = weights.sum(dim=-1) # [2, 8]

    # Assert - torch.allclose instead of ==, because computers store decimals slightly
    assert torch.allclose(row_sums, torch.ones(2, 8))

def test_future_weights_are_zero():
    # Arrange
    head = make_head()
    x = torch.randn(2, 8, 128)

    # Act
    head(x)
    # torch.triu() is the mirror image of tril. Keeps only the cells strictly above the diagonal and sets everything else to zero
    future = torch.triu(head.last_weights, diagonal=1)

    # Assert
    # Checks torch.all(future == 0) so if the mask worked then what's left is entirely zeros.
    assert torch.all(future == 0)


def test_changing_suffix_does_not_change_earlier_outputs():
    # Arrange - Proves no cheating is possible
    # Takes an input, runs it through the head and notes the outputs
    # Makes a copy where only the last three characters are different and runs that through
    # If position 4 truly can't see positions 5,6 and 7, its output must be identical in both runs, because nothing it's allowed to see has changed.
    head = make_head()
    head.eval()                           # dropout off: only the suffix differs
    x1 = torch.randn(2, 8, 128)
    x2 = x1.clone()
    x2[:, 5:] = torch.randn(2, 3, 128)    # change positions 5, 6, 7 only

    # Act
    out1 = head(x1)
    out2 = head(x2)

    # Assert
    assert torch.allclose(out1[:, :5], out2[:, :5])       # past unaffected
    assert not torch.allclose(out1[:, 5:], out2[:, 5:])   # the change was real


# MultiHeadAttention class tests
def test_invalid_head_count():
    # Successful test expects value error
    with pytest.raises(ValueError):
        MultiHeadAttention(128, 0, 8)

def test_invalid_embedding_dimension():
    with pytest.raises(ValueError):
        MultiHeadAttention(128, 3, 8)