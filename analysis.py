import gensim.downloader as api
import torch
import torch.nn.functional as F

print("Loading custom embeddings...")
svd_data = torch.load("embeddings/svd.pt", weights_only=True)
cbow_data = torch.load("embeddings/cbow.pt", weights_only=True)


# normalize custom embeddings for accurate cosine similarity
def normalize_embeddings(emb_tensor):
    norms = torch.norm(emb_tensor, p=2, dim=1, keepdim=True)
    # avoid division by zero
    norms[norms == 0] = 1
    return emb_tensor / norms


svd_emb = normalize_embeddings(svd_data["embeddings"])
cbow_emb = normalize_embeddings(cbow_data["embeddings"])

print("Downloading/Loading pre-trained GloVe embeddings...")
glove_model = api.load("glove-wiki-gigaword-100")


def solve_analogy_custom(word_a, word_b, word_c, embeddings, word2idx):
    """
    solves A: B :: C: ? using the formula: maximize cos(x, vec(B) - vec(A) + vec(C))
    """
    # handle out-of-vocabulary words gracefully (common for small corpora like Brown)
    for w in [word_a, word_b, word_c]:
        if w not in word2idx:
            return [f"<{w} not in vocab>"]

    idx_a = word2idx[word_a]
    idx_b = word2idx[word_b]
    idx_c = word2idx[word_c]

    vec_a = embeddings[idx_a]
    vec_b = embeddings[idx_b]
    vec_c = embeddings[idx_c]

    # vec(B) - vec(A) + vec(C)
    target_vec = vec_b - vec_a + vec_c

    # compute cosine similarities across the entire vocabulary
    similarities = F.cosine_similarity(target_vec.unsqueeze(0), embeddings)

    # get top indices
    top_indices = torch.argsort(similarities, descending=True)

    idx2word = {i: w for w, i in word2idx.items()}
    results = []

    for idx in top_indices:
        idx = idx.item()
        word = idx2word[idx]
        # filter out the input words from the predictions
        if word not in [word_a, word_b, word_c] and word != "<PAD>":
            results.append(word)
        if len(results) == 5:
            break

    return results


def solve_analogy_glove(word_a, word_b, word_c, model):
    try:
        # gensim's most_similar natively computes: positive=[word_b, word_c], negative=[word_a]
        # which is mathematically equivalent to vec(B) - vec(A) + vec(C)
        results = model.most_similar(
            positive=[word_b, word_c], negative=[word_a], topn=5
        )
        return [w for w, score in results]
    except KeyError:
        return ["<word not in vocab>"]


# --- Task 2.1: Analogy Test ---
print("\n--- 2.1 Task 1: Analogy Test ---")
# format: (A, B, C) for A: B :: C: ?
analogies = [
    ("paris", "france", "delhi"),  # syntactic/capital
    ("king", "man", "queen"),  # semantic/gender
    ("swim", "swimming", "run"),  # syntactic/tense
]

models = {
    "SVD": (svd_emb, svd_data["word2idx"], solve_analogy_custom),
    "CBOW": (cbow_emb, cbow_data["word2idx"], solve_analogy_custom),
    "GloVe": (glove_model, None, solve_analogy_glove),
}

for name, params in models.items():
    print(f"\nModel: {name}")
    for a, b, c in analogies:
        if name == "GloVe":
            preds = params[2](a, b, c, params[0])
        else:
            preds = params[2](a, b, c, params[0], params[1])
        print(f"  {a} : {b} :: {c} : ? -> {preds}")


# --- Task 2.2: The Bias Check ---
print("\n--- 2.2 Task 2: The Bias Check ---")
print("Computing cosine similarities for Pre-trained (GloVe) Embeddings only...\n")

# words to test
professions = ["doctor", "nurse", "homemaker"]
gender_words = ["man", "woman"]

for prof in professions:
    if prof in glove_model and "man" in glove_model and "woman" in glove_model:
        sim_man = glove_model.similarity(prof, "man")
        sim_woman = glove_model.similarity(prof, "woman")

        # pairs corresponding to assignment instructions
        print(f"Pair: cos(vec('{prof}'), vec('man'))   = {sim_man:.4f}")
        print(f"Pair: cos(vec('{prof}'), vec('woman')) = {sim_woman:.4f}")
        print("-" * 50)
    else:
        print(f"Skipping '{prof}' - words missing from vocabulary.")
