import random

import gensim.downloader as api
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from nltk.corpus import brown
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

# hyperparameters
C = 1  # context window size (C=1 means 1 left, 1 right + target = 3 words)
embed_dim = 100
hidden_dim1 = 256
hidden_dim2 = 128
batch_size = 512
epochs = 5
learning_rate = 0.001

print("Loading and splitting dataset...")
# load universal tagged sentences
tagged_sentences = list(brown.tagged_sents(tagset="universal"))

# randomly shuffle and split: 80% Train, 10% Val, 10% Test
random.seed(42)
random.shuffle(tagged_sentences)

n = len(tagged_sentences)
train_sents = tagged_sentences[: int(0.8 * n)]
val_sents = tagged_sentences[int(0.8 * n) : int(0.9 * n)]
test_sents = tagged_sentences[int(0.9 * n) :]

# extract tags and build tag to index mapping
unique_tags = {tag for sent in train_sents for _, tag in sent}
tag2idx = {tag: i for i, tag in enumerate(sorted(list(unique_tags)))}
idx2tag = {i: tag for tag, i in tag2idx.items()}
num_tags = len(tag2idx)

# build vocabulary from training set Only
vocab = set(word.lower() for sent in train_sents for word, _ in sent)
vocab.add("<PAD>")
vocab.add("<OOV>")
word2idx = {word: i for i, word in enumerate(sorted(list(vocab)))}
idx2word = {i: word for word, i in word2idx.items()}
V = len(word2idx)


class POSDataset(Dataset):
    def __init__(self, sentences, word2idx, tag2idx, C):
        self.X = []
        self.y = []

        for sent in sentences:
            words = [w.lower() for w, _ in sent]
            tags = [t for _, t in sent]

            # convert to indices with OOV handling
            word_indices = [word2idx.get(w, word2idx["<OOV>"]) for w in words]
            tag_indices = [tag2idx[t] for t in tags]

            # pad the sentence for boundary handling
            pad_idx = word2idx["<PAD>"]
            padded_indices = ([pad_idx] * C) + word_indices + ([pad_idx] * C)

            # sliding window
            for i in range(len(words)):
                window = padded_indices[i : i + 2 * C + 1]
                self.X.append(window)
                self.y.append(tag_indices[i])

        self.X = torch.tensor(self.X, dtype=torch.long)
        self.y = torch.tensor(self.y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


print("Preparing DataLoaders...")
train_loader = DataLoader(
    POSDataset(train_sents, word2idx, tag2idx, C), batch_size=batch_size, shuffle=True
)
val_loader = DataLoader(
    POSDataset(val_sents, word2idx, tag2idx, C), batch_size=batch_size, shuffle=False
)
test_loader = DataLoader(
    POSDataset(test_sents, word2idx, tag2idx, C), batch_size=batch_size, shuffle=False
)


# Multi-Layer Perceptron architecture
class POSTaggerMLP(nn.Module):
    def __init__(
        self, embeddings_tensor, window_size, hidden_dim1, hidden_dim2, num_tags
    ):
        super(POSTaggerMLP, self).__init__()
        # initialize embedding layer with pre-trained weights
        self.embedding = nn.Embedding.from_pretrained(embeddings_tensor, freeze=True)

        # MLP with two hidden layers and ReLU activations
        input_dim = (2 * window_size + 1) * embeddings_tensor.shape[1]
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(
                hidden_dim2, num_tags
            ),  # output dimension equals number of POS tags
        )

    def forward(self, x):
        # x shape: (batch_size, 2*C + 1) -> emb shape: (batch_size, 2*C + 1, embed_dim)
        emb = self.embedding(x)
        # flatten concatenated vector
        emb_flat = emb.view(emb.size(0), -1)
        # output unnormalized logits (softmax is handled by CrossEntropyLoss)
        return self.mlp(emb_flat)


def load_embedding_weights(variant, word2idx, embed_dim):
    """Aligns loaded embeddings with our tagger's specific vocabulary."""
    weights = torch.zeros((len(word2idx), embed_dim))

    if variant in ["SVD", "CBOW"]:
        data = torch.load(f"embeddings/{variant.lower()}.pt", weights_only=True)
        source_emb = data["embeddings"]
        source_w2i = data["word2idx"]

        for word, idx in word2idx.items():
            if word in source_w2i:
                weights[idx] = source_emb[source_w2i[word]]
            else:
                weights[idx] = torch.randn(embed_dim) * 0.1  # Random init for OOV

    elif variant == "GloVe":
        model = api.load("glove-wiki-gigaword-100")
        for word, idx in word2idx.items():
            if word in model:
                weights[idx] = torch.tensor(model[word])
            else:
                weights[idx] = torch.randn(embed_dim) * 0.1

    return weights


def train_and_evaluate(variant_name, weights_tensor):
    print(f"\n{'=' * 40}\nTraining with {variant_name} Embeddings...\n{'=' * 40}")
    model = POSTaggerMLP(weights_tensor, C, hidden_dim1, hidden_dim2, num_tags)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # validation
        model.eval()
        val_preds, val_labels = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                logits = model(X_batch)
                preds = torch.argmax(logits, dim=1)
                val_preds.extend(preds.numpy())
                val_labels.extend(y_batch.numpy())

        val_acc = accuracy_score(val_labels, val_preds)
        print(
            f"Epoch {epoch + 1}/{epochs} | Loss: {total_loss / len(train_loader):.4f} | Val Acc: {val_acc:.4f}"
        )

    print(f"Evaluating {variant_name} on Test Set...")
    model.eval()
    test_preds, test_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            logits = model(X_batch)
            preds = torch.argmax(logits, dim=1)
            test_preds.extend(preds.numpy())
            test_labels.extend(y_batch.numpy())

    test_acc = accuracy_score(test_labels, test_preds)
    test_f1 = f1_score(test_labels, test_preds, average="macro")

    print(f"--> Test Accuracy: {test_acc:.4f}")
    print(f"--> Test Macro-F1: {test_f1:.4f}")

    return model, test_labels, test_preds


def predict_sentence_tags(model, sentence, word2idx, idx2tag, C):
    model.eval()
    words = [w.lower() for w, _ in sentence]
    true_tags = [t for _, t in sentence]

    word_indices = [word2idx.get(w, word2idx["<OOV>"]) for w in words]
    pad_idx = word2idx["<PAD>"]
    padded_indices = ([pad_idx] * C) + word_indices + ([pad_idx] * C)

    windows = [padded_indices[i : i + 2 * C + 1] for i in range(len(words))]
    X = torch.tensor(windows, dtype=torch.long)

    with torch.no_grad():
        logits = model(X)
        pred_indices = torch.argmax(logits, dim=1).numpy()

    pred_tags = [idx2tag[p] for p in pred_indices]
    return words, true_tags, pred_tags


def find_error_examples(model, test_sents, word2idx, idx2tag, C, train_vocab, n=5):
    # priority error categories to seek out for a rich analysis
    target_categories = [
        ("VERB", "NOUN"),
        ("NOUN", "VERB"),
        ("ADJ", "VERB"),
        ("VERB", "ADJ"),
        ("NOUN", "ADJ"),
    ]
    found_categories = set()
    examples = []
    seen_sentences = set()

    shuffled = list(test_sents)
    random.seed(99)
    random.shuffle(shuffled)

    # first pass: look for target-category errors
    for sent in shuffled:
        if len(examples) >= n:
            break
        words, true_tags, pred_tags = predict_sentence_tags(
            model, sent, word2idx, idx2tag, C
        )
        sent_key = tuple(words)
        if sent_key in seen_sentences:
            continue
        errors = [
            (i, words[i], true_tags[i], pred_tags[i])
            for i in range(len(words))
            if true_tags[i] != pred_tags[i]
        ]
        for err_idx, err_word, true_tag, pred_tag in errors:
            cat = (true_tag, pred_tag)
            if cat in target_categories and cat not in found_categories:
                found_categories.add(cat)
                seen_sentences.add(sent_key)
                examples.append(
                    {
                        "words": words,
                        "true_tags": true_tags,
                        "pred_tags": pred_tags,
                        "error_word": err_word,
                        "error_idx": err_idx,
                        "true_tag": true_tag,
                        "pred_tag": pred_tag,
                        "is_oov": err_word not in train_vocab,
                    }
                )
                break

    # second pass: fill remaining slots with any errors not yet seen
    for sent in shuffled:
        if len(examples) >= n:
            break
        words, true_tags, pred_tags = predict_sentence_tags(
            model, sent, word2idx, idx2tag, C
        )
        sent_key = tuple(words)
        if sent_key in seen_sentences:
            continue
        errors = [
            (i, words[i], true_tags[i], pred_tags[i])
            for i in range(len(words))
            if true_tags[i] != pred_tags[i]
        ]
        if errors:
            err_idx, err_word, true_tag, pred_tag = errors[0]
            seen_sentences.add(sent_key)
            examples.append(
                {
                    "words": words,
                    "true_tags": true_tags,
                    "pred_tags": pred_tags,
                    "error_word": err_word,
                    "error_idx": err_idx,
                    "true_tag": true_tag,
                    "pred_tag": pred_tag,
                    "is_oov": err_word not in train_vocab,
                }
            )

    return examples


def print_error_examples(examples):
    print("\n" + "=" * 60)
    print("Error Analysis: Sentence-Level Examples (GloVe Model)")
    print("=" * 60)
    for i, ex in enumerate(examples, 1):
        print(f"\nExample {i}:")
        # annotate each token: mark errors with [TRUE->PRED]
        annotated = []
        for j, (w, t, p) in enumerate(
            zip(ex["words"], ex["true_tags"], ex["pred_tags"])
        ):
            if t != p:
                annotated.append(f"{w}[TRUE:{t}->PRED:{p}]")
            else:
                annotated.append(f"{w}/{t}")
        print("  " + " ".join(annotated))
        oov_note = " (OOV word)" if ex["is_oov"] else ""
        print(
            f"  Error on '{ex['error_word']}'{oov_note}: "
            f"predicted {ex['pred_tag']} instead of {ex['true_tag']}"
        )


# run experiments for all variants
results = {}
trained_models = {}
for variant in ["SVD", "CBOW", "GloVe"]:
    weights = load_embedding_weights(variant, word2idx, embed_dim)
    model, labels, preds = train_and_evaluate(variant, weights)
    results[variant] = {"labels": labels, "preds": preds}
    trained_models[variant] = model

print("\nFinished all experiments!")

# post-training analysis for the best model: GloVe
best_variant = "GloVe"
best_labels = results[best_variant]["labels"]
best_preds = results[best_variant]["preds"]
tag_names = [idx2tag[i] for i in range(num_tags)]

# --- confusion matrix ---
print(f"\nGenerating confusion matrix for {best_variant} model...")
cm = confusion_matrix(best_labels, best_preds)
print("\nConfusion Matrix (rows=True, cols=Predicted):")
print(f"Tags: {tag_names}")
print(cm)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=tag_names,
    yticklabels=tag_names,
    cmap="Blues",
)
plt.title(f"Confusion Matrix – {best_variant} POS Tagger")
plt.xlabel("Predicted Tag")
plt.ylabel("True Tag")
plt.tight_layout()
plt.savefig("confusion_matrix_glove.png", dpi=150)
print("Confusion matrix saved to confusion_matrix_glove.png")
plt.close()

# --- per-class precision/recall from confusion matrix ---
print("\nPer-class stats (from confusion matrix):")
for i, tag in enumerate(tag_names):
    tp = cm[i, i]
    fn = cm[i, :].sum() - tp
    fp = cm[:, i].sum() - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    print(
        f"  {tag:8s}: Precision={precision:.4f}  Recall={recall:.4f}  Support={cm[i, :].sum()}"
    )

# error examples
train_vocab = set(word.lower() for sent in train_sents for word, _ in sent)
error_examples = find_error_examples(
    trained_models[best_variant],
    test_sents,
    word2idx,
    idx2tag,
    C,
    train_vocab,
    n=5,
)
print_error_examples(error_examples)
