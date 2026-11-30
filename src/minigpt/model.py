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