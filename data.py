import torch
from collections import Counter
from torch.utils.data import Dataset
import kagglehub
from kagglehub import KaggleDatasetAdapter
from torch.nn.utils.rnn import pad_sequence

UNK_TOKEN = "<unk>"  # Unknown word
PAD_TOKEN = "<pad>"  # Padding
SOS_TOKEN = "<sos>"  # Start of Sequence
EOS_TOKEN = "<eos>"  # End of Sequence


class Vocabulary:
    def __init__(self, counter, specials, min_freq=1):
        self.word2idx = {token: i for i, token in enumerate(specials)}
        self.idx2word = {i: token for i, token in enumerate(specials)}

        for word, count in counter.items():
            if count >= min_freq:
                if word not in self.word2idx:
                    idx = len(self.word2idx)
                    self.word2idx[word] = idx
                    self.idx2word[idx] = word

    def __len__(self):
        return len(self.word2idx)

    def string_to_indices(self, s):
        tokens = s.lower().split()
        return [self.word2idx.get(token, self.word2idx[UNK_TOKEN]) for token in tokens]

    def indices_to_string(self, indices):
        return " ".join([self.idx2word.get(idx, UNK_TOKEN) for idx in indices])


class TranslationDataset(Dataset):
    def __init__(self, source_sentences, target_sentences, source_vocab, target_vocab):
        self.source_sentences = source_sentences
        self.target_sentences = target_sentences
        self.source_vocab = source_vocab
        self.target_vocab = target_vocab

    def __len__(self):
        return len(self.source_sentences)

    def __getitem__(self, idx):
        source_indices = (
            [self.source_vocab.word2idx[SOS_TOKEN]]
            + self.source_vocab.string_to_indices(self.source_sentences[idx])
            + [self.source_vocab.word2idx[EOS_TOKEN]]
        )

        target_indices = (
            [self.target_vocab.word2idx[SOS_TOKEN]]
            + self.target_vocab.string_to_indices(self.target_sentences[idx])
            + [self.target_vocab.word2idx[EOS_TOKEN]]
        )

        return torch.tensor(source_indices), torch.tensor(target_indices)


def get_collate_fn(source_vocab, target_vocab):
    def collate_fn(batch):
        source_tensors, target_tensors = zip(*batch)
        source_padded = pad_sequence(
            source_tensors,
            batch_first=True,
            padding_value=source_vocab.word2idx[PAD_TOKEN],
        )
        target_padded = pad_sequence(
            target_tensors,
            batch_first=True,
            padding_value=target_vocab.word2idx[PAD_TOKEN],
        )
        return source_padded, target_padded

    return collate_fn


def load_data(dataset_size=1_000):
    # Load dataset.
    print("Loading dataset...")
    ds = kagglehub.load_dataset(
        KaggleDatasetAdapter.HUGGING_FACE,
        "rajpulapakura/english-to-french-small-dataset",
        "english_french.csv",
    )
    source_sentences = [row for row in ds["English"][:dataset_size]]
    target_sentences = [row for row in ds["French"][:dataset_size]]
    print(f"Loaded {len(source_sentences)} sentence pairs.")

    # Build vocabularies.
    print("Building vocabularies...")
    source_counter = Counter(" ".join(source_sentences).lower().split())
    target_counter = Counter(" ".join(target_sentences).lower().split())

    specials = [PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN]

    source_vocab = Vocabulary(source_counter, specials)
    target_vocab = Vocabulary(target_counter, specials)

    print(f"Source vocabulary size: {len(source_vocab)}")
    print(f"Target vocabulary size: {len(target_vocab)}")

    # Create Dataset.
    dataset = TranslationDataset(
        source_sentences, target_sentences, source_vocab, target_vocab
    )

    return dataset, source_vocab, target_vocab
