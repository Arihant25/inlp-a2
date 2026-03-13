from collections import Counter

import torch
from nltk.corpus import brown
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import svds

window_size = 7
k = 100

print("Preprocessing corpus...")
sentences = [[w.lower() for w in sent] for sent in brown.sents()]

# create vocabulary
all_words = [w for sent in sentences for w in sent]
word_counts = Counter(all_words)
vocab = sorted(word_counts, key=word_counts.get, reverse=True)
word2idx = {word: i for i, word in enumerate(vocab)}
V = len(vocab)

print(f"Building {V}x{V} co-occurrence matrix...")
co_matrix = lil_matrix((V, V))

for sent in sentences:
    for i, target_word in enumerate(sent):
        target_idx = word2idx[target_word]

        # define window boundaries
        start = max(0, i - window_size)
        end = min(len(sent), i + window_size + 1)

        for j in range(start, end):
            # skip the target word itself
            if i == j:
                continue

            context_word = sent[j]
            context_idx = word2idx[context_word]

            # distance weighting: 1 / distance
            distance = abs(i - j)
            co_matrix[target_idx, context_idx] += 1.0 / distance

print(f"Applying SVD to reduce to {k} dimensions...")

# convert to compressed sparse row format for efficient svd computation
co_matrix = co_matrix.tocsr()

# svds returns u, s, and vt. we only need u (the word vectors)
u, s, vt = svds(co_matrix, k=k)

# reverse the order of dimensions since svds returns them in ascending order
embeddings = u[:, ::-1]

print("Saving embeddings...")
torch.save(
    {"embeddings": torch.tensor(embeddings), "word2idx": word2idx}, "embeddings/svd.pt"
)
print("Done!")
