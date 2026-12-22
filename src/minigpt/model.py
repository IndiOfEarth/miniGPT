import math
import torch
import torch.nn as nn # nn holds the building blocks for models
import torch.nn.functional as F # holds the ready made functions such as softmax and loss

class BigramLanguageModel(nn.Module):
    # Builds the token table using PyTorch
    # Needed before adding anything to the model
    def __init__(self, vocab_size):
        # 1. one nn.embedding: vocab_size rows, vocab_size columns
        super().__init__()
        self.token_table = nn.Embedding(vocab_size, vocab_size)
        nn.init.normal_(self.token_table.weight, mean=0.0, std=0.02)

    # Forward pass through the model
    # Passes idx into the table, fetches one row of scores for each ID.
    def forward(self, idx, targets=None):
        # 1. look up the rows for idx → logits [B, T, V]
        logits = self.token_table(idx)
        # 2. if no targets: return logits, None
        if targets is None:
            return logits, None
        # 3. flatten logits to [B*T, V] and targets to [B*T]
         # .view() reshapes the grids to become a list of 32 rows (4 * 8)
        B,T,V = logits.shape
        flat_logits = logits.view(B * T, V) # [B, T, V] 
        flat_targets = targets.view(B * T)
        # 4. loss = F.cross_entropy(...)
        loss = F.cross_entropy(flat_logits, flat_targets)
        # 5. return logits (original shape), loss
        return logits, loss

    @torch.no_grad()
    # Writes text one character at a time
    # 0. torch.no_grad() tells Pytorch we're only using the model, not training
    # Remember B, T, V is Batch (which window?), Time (which character?), Vocabulary (which guess?)
    # 1. Pass in an idx, e.g.: t=0, h=1, o=2 and the text is 'ot' so idx=[[2,0]] -> meaning 1 window, 2 characters long
    # 2. Parameters take the starting text (idx), how many characters to add (max_new_tokens) and an optional random number source (generator) for repeatable results
    # 3. Repeats for each new character
    # 4. gets the raw scores (logits). self(idx) runs the forward method and returns logits and loss
    # 5. gives one row of scores for each character in the text
    # 6. last_logits looks for the scores only for the last character ('t' in this case) [B, T, V] -> keeps all windows, keeps only the last character and keeps all the scores.
    # 7. Scores are turned into probabilities using softmax -> makes the numbers positive and makes them add to 1. dim=-1, does this on the last dimenstion which is the 3 scores
    # 8. Picks a next character using a weighted random pick (like a spinning wheel with uneven proportions)
    # 9. adds it to the text -> so [[2, 0]] + [[1]] → [[2, 0, 1]], which is oth.
    # 10. the loop goes back to the last position (which is 'h') now
    def generate(self, idx, max_new_tokens, generator=None):
        # loop max_new_tokens times:
        for _ in range(max_new_tokens):
        #   1. get logits for idx
            logits, _ = self(idx)
        #   2. keep only the LAST position → [B, V]   (why the last? answer below)
            last_logits = logits[:, -1, :]
        #   3. softmax → probabilities
            probs = F.softmax(last_logits, dim=-1)
        #   4. torch.multinomial to sample 1 ID per row → [B, 1]
            next_id = torch.multinomial(probs, num_samples=1, generator=generator)
        #   5. torch.cat it onto idx along the time dimension
            idx = torch.cat((idx, next_id), dim=1)
        return idx


# Creating an Attention Head
# Attention Weights are the dial settings that decide how much each past token contributes
# Attention Head is the entire mechanism that:
# 1. Computes q, k, v
# 2. Builds the score/weight table (with scaling)
# 3. Masks it
# 4. Applies softmax
# 5. Blends v to produce the output vectors.
class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, n_embd, head_size, context_length, dropout=0.1):
        """
        n_embd: size of each character's vector or number of embedding dimensions. Shape: [B, T, 128] default here
        head_size: size of the query, key and value vectors this head produces
        context_length: the longest input the head will ever see. Needs to know so it can build mask triangle right.
        dropout: fraction of attention weights randomly switched off during training
        """
        # Switches on PyTorch machinery that:
            # Finds every learnable weight inside it (so optimiser can update them)
            # Moves them to a GPU when asked
            # Switches dropout on and off with .train() and .eval()
            # Saves and loads them in checkpoints
        super().__init__()

        # Each token starts with one base embedding vector (of 128 numbers), and 
        # then three separate linear projections (nn.Linear) turn that one vector
        # into a query, a key, and a value tailored for those three jobs.
        # Produces 32 numbers for each, where each output is a weighted mix of all 128 inputs.
        # Shape: [B, T, 32]

        # The three layers start with different random weights and are trained independently.
        # bias=False -> each layer is a pure weighted mix and this would add the same fixed amount to every character's query (or key)
        self.query = nn.Linear(n_embd, head_size, bias=False) # What a token looks for from previous tokens.
        self.key = nn.Linear(n_embd, head_size, bias=False) # What a token advertises or has to offer.
        self.value = nn.Linear(n_embd, head_size, bias=False) # What the token passes on when used.

        # Each grid above holds 128 x 32 = 4096 numbers, and there are three of them, so one head has 12,288 learnable parameters.
        # Nearly 3 times as many as the bigram model (4356) - the transformer has so much more capacity.

        # Outside, In.
        # Makes a square grid filled with ones
        # Keeps the ones on and below the diagonal and sets everything above it to zero.
        # tensor([[1., 0., 0., 0.],
        #         [1., 1., 0., 0.],
        #         [1., 1., 1., 0.],
        #         [1., 1., 1., 1.]])
        # Use a buffer because this should be fixed.
        # Parameters are learnable and the optimiser updates them, but buffers travel with the model and are never trained.
        # Benefit 1: As a buffer it can move to the GPU and not error out.
        # Benefit 2: Mask is not improved by AdamW later on/
        self.register_buffer("tril", torch.tril(torch.ones(context_length, context_length)))

        # Dropout randomly zeroes a fraction of the values passed through it only in training mode.
        # The idea is to stop the model leaning too heavily on any one connection.
        self.dropout = nn.Dropout(dropout)
        self.head_size = head_size # store the head size because it's needed for the scaling step
        self.last_weights = None # After each forward pass, put that pass's attention weights here so the attention viewer can read them

    # Forward Pass time
    def forward(self, x):
        # x is the input: a batch of character vectors with shape [B, T, C]
            # B is how many windows are in the batch
            # T is how many characters each window holds
            # C is how many numbers describe each character (128) 
        B, T, C = x.shape

        # Making the query, key and value for every character
        # Each line sends the whole batch through one lens
        # Turns each 128 number vector into a 32 number vector.
        # Each character's query, key and value are computed purely from that character's own vector
        # The mixing between characters, which is the whole point of attention only happens in the next three steps.
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # --------------------
        # We want raw scores for each token. For each token, we want
        # to know how well it's query (what's its looking for) matches
        # another token's key. So we do the dot product (matrix multiplication)
        # of it's query and the key of the other token. 
        # We do this for each token against each other token.

        # 1. k.transpose(-2, -1) swaps the last two dimensions of the keys, turning [2,8,32] into [2,32,8]
        # 2. @ does matrix multiplication for each window separately
            # [8, 32] @ [32, 8] -> [8, 8]
            # (inner 32s match and disappear.)
        # 3. Divide everything by √32 to keep the scores in softmax's sensitive range
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_size)

        # 4. This step masks the future because without it every score accounts for future tokens
        # tril is a grid of 1s and 0s with 1s on and below the diagonal. 1 means 'you can look here' and 0 means 'this is the future, hidden.'
        # :T only looks at the characters in this window (8x8 window here)
        # == 0 finds the hidden spots and blanks them out
        # After masking:
        # [[-0.40,  -inf,  -inf,  -inf],
        #  [ 0.36,  0.33,  -inf,  -inf],
        #  [-0.18, -0.37, -0.24,  -inf],
        #  [-0.18,  0.36, -0.47, -0.38]]
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))

        # 5. Softmax turns each row of scores into weights that are positive and add up to 1
        # dim=-1 is crucial -> Normalises across each row.
        # Each row is one token's opinion of all the character it can see.
        # [[1.00, 0.00, 0.00, 0.00],
        #  [0.51, 0.49, 0.00, 0.00],
        #  [0.36, 0.30, 0.34, 0.00],
        #  [0.23, 0.40, 0.18, 0.19]]
        # row sums: [1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00]

        # Importantly, training is what pulls the weights aparts and what makes some tokens matter much more than others
        weights = F.softmax(scores, dim=-1)
        self.last_weights = weights.detach()

        weights = self.dropout(weights)
        out = weights @ v
        return out


# Implementing Multi Head Attention
# - Calculate the size of each head
# - Initialise the four heads using nn.ModuleList
# - Create the output projection and dropout layer
# - Run every head on the input, concatenate the results and project them

# E.g. Class accepts an input of shape (4, 8, 128) and returns an output of shape (4, 8, 128)
# Consider how you'd reject an embedding dimension that isn't divisble by the number of heads
class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, context_length, dropout=0.1):
        super().__init__()

        # Input validation
        if n_head <= 0:
            raise ValueError("Number of heads must be positive")
        if n_embd % n_head != 0:
            raise ValueError("Embedding dimension must be divisible by number of heads")


        # Calculates the size of each head
        head_size = n_embd // n_head
        # Initialise the four heads using nn.ModuleList
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, context_length, dropout) for _ in range(n_head)]
        )
        # Learnable linear layer that maps n_embd input features
        # to n_embd output features, mixing information across attention heads.
        self.proj = nn.Linear(n_embd, n_embd) 
        self.dropout = nn.Dropout(dropout)

    # Forward pass
    def forward(self, x):
        # Passes x through each attention head independently.
        # Concatenates their outputs along the last dimension (feature dimension).
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        # self.proj(out) - mixes information from the combined attention heads using a learnable linear transformation
        # self.dropout - randomly zeros some features during training to reduce overfitting
        return self.dropout(self.proj(out))


# Building a Feed Forward Network
# Feed-forward network processes each token independently,
# using the same learnable network for every token.
class FeedForward(nn.Module):
    def __init__(self, n_embd, ffn_width, dropout=0.1):
        super().__init__()
        # 1. Create a sequential network
        # Use an nn.Sequential() - a PyTorch container that executes layers in order, 
        # passing the output of one layer into the next.

        # 1. nn.Linear - expand the embedding
        # 2. nn.GELU - introduce non-linearity
        # 3. nn.Linear - restore the embedding dimensions
        # 4. nn.Dropout - regularisation

        self.net = nn.Sequential(
            nn.Linear(n_embd, ffn_width),
            nn.GELU(),
            nn.Linear(ffn_width, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # Pass x through the network
        return self.net(x)


# Transfomer Block
# Four key parts (not in this order)
# 1. Multi Head attention
# 2. Feed-forward computation
# 3. Residual connections
# 4. Layer normalisation
class Block(nn.Module):
    def __init__(self, n_embd, n_head, ffn_width, context_length, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd) # First LayerNorm
        self.attn = MultiHeadAttention(n_embd, n_head, context_length, dropout) # MultiHeadAttention
        self.ln2 = nn.LayerNorm(n_embd) # Second LayerNorm
        self.ffwd = FeedForward(n_embd, ffn_width, dropout) # FeedForward



    def forward(self, x):
        # 1. Normalise x
        # 2. Pass the normalised embedding through multi-head attention.
        # 3. Add the result to the original x
        x = x + self.attn(self.ln1(x))

        # 4. Normalise the updated x
        # 5. Pass it through the feed-forward network
        # 6. Add that result to the updated x
        x = x + self.ffwd(self.ln2(x))
        return x


# The TinyGPT class
class TinyGPT(nn.Module):
    def __init__(self, 
                 vocab_size, 
                 context_length=128,
                 n_embd=128, 
                 n_head=4, 
                 n_layer=2, 
                 ffn_width=512,
                 dropout=0.1):
        super().__init__()
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, n_embd) # Embedding table representing each token as a vector of learnable numbers.
        self.position_embedding = nn.Embedding(context_length, n_embd) # Another embedding table that represents positions rather than characters.
        # Building the transformer block process - where the model's computation happens
        # Passes through attention heads and feed forward networks - it can encode information about preceding characters.
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, ffn_width, context_length, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd) # Final LayerNorm - normalise the represetnations, preparing for prediction

        # Language modelling head that makes predictions - the bridge between model's internal represetnation and its predictions
        # Vocab contains 66 possible characters so this uses a linear layer to convert those 128 features into 66 scores.
        self.lm_head = nn.Linear(n_embd, vocab_size) 
        self.apply(self._init_weights)

