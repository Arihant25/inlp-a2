from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from nltk.corpus import brown

# hyperparameters
window_size = 7
k = 100
learning_rate = 0.01
batch_size = 512
epochs = 5
num_neg_samples = 5

print("Preprocessing corpus...")
sentences = [[w.lower() for w in sent] for sent in brown.sents()]

# create vocabulary, reserving index 0 for <PAD> to handle sentence boundaries
all_words = [w for sent in sentences for w in sent]
word_counts = Counter(all_words)
vocab = ["<PAD>"] + sorted(word_counts, key=word_counts.get, reverse=True)
word2idx = {word: i for i, word in enumerate(vocab)}
V = len(vocab)

# prepare negative sampling distribution (frequency ^ 0.75)
freqs = torch.zeros(V)
for word, count in word_counts.items():
    freqs[word2idx[word]] = count
freqs = freqs**0.75
freqs[0] = (
    0  # we don't want to use <PAD> as a negative sample, as it would skew the training
)

neg_weights = freqs / freqs.sum()


class CBOW(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super(CBOW, self).__init__()
        # context vectors (input embeddings)
        self.context_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # target vectors (output embeddings)
        self.target_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

    def forward(self, context, target, negatives):
        # average the context embeddings
        # context: (batch, 2 * window_size) -> h: (batch, embed_dim)
        h = self.context_embed(context).mean(dim=1)

        # target embeddings: (batch, embed_dim)
        u_target = self.target_embed(target)

        # negative embeddings: (batch, num_neg_samples, embed_dim)
        u_negatives = self.target_embed(negatives)

        # positive loss: log(sigmoid(h dot target))
        pos_score = torch.sum(h * u_target, dim=1)
        pos_loss = -torch.nn.functional.logsigmoid(pos_score)

        # negative loss: sum(log(sigmoid(-h dot negative)))
        # bmm computes the dot product across the batch
        neg_score = torch.bmm(u_negatives, h.unsqueeze(2)).squeeze(2)
        neg_loss = -torch.nn.functional.logsigmoid(-neg_score).sum(dim=1)

        return (pos_loss + neg_loss).mean()


def get_batches(sentences, window_size, batch_size):
    context_batch, target_batch = [], []
    for sent in sentences:
        sent_indices = [word2idx[w] for w in sent]
        for i, target in enumerate(sent_indices):
            start = max(0, i - window_size)
            end = min(len(sent), i + window_size + 1)

            # extract context and pad to uniform size
            context = [sent_indices[j] for j in range(start, end) if i != j]
            context += [0] * ((2 * window_size) - len(context))

            context_batch.append(context)
            target_batch.append(target)

            if len(context_batch) == batch_size:
                yield torch.tensor(context_batch), torch.tensor(target_batch)
                context_batch, target_batch = [], []

    if context_batch:
        yield torch.tensor(context_batch), torch.tensor(target_batch)


print("Initializing model and optimizer...")
model = CBOW(V, k)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

print(f"Training CBOW model for {epochs} epochs...")
for epoch in range(epochs):
    total_loss = 0
    batches = 0

    for context, target in get_batches(sentences, window_size, batch_size):
        # get the actual batch size (last batch might be smaller)
        current_batch_size = context.size(0)

        # draw negative samples for the batch
        negatives = torch.multinomial(
            neg_weights, current_batch_size * num_neg_samples, replacement=True
        )
        negatives = negatives.view(current_batch_size, num_neg_samples)

        optimizer.zero_grad()
        loss = model(context, target, negatives)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        batches += 1

    print(f"Epoch {epoch + 1}/{epochs} | Loss: {total_loss / batches:.4f}")

print("Saving embeddings...")
torch.save(
    {"embeddings": model.context_embed.weight.data, "word2idx": word2idx},
    "embeddings/cbow.pt",
)
print("Done!")
