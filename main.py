import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from data import load_data, get_collate_fn, PAD_TOKEN
from model import Encoder, Decoder, Seq2SeqMoE
from tqdm import tqdm


def train(model, dataloader, optimizer, criterion, clip, device):
    model.train()
    epoch_loss = 0

    for src, trg in tqdm(dataloader, desc="Training"):
        src = src.to(device)
        trg = trg.to(device)

        optimizer.zero_grad()

        output, l_importance = model(src, trg)

        # Reshape for CrossEntropyLoss, ignoring the <sos> token.
        output_dim = output.shape[-1]
        output = output[:, 1:].reshape(-1, output_dim)
        trg = trg[:, 1:].reshape(-1)

        # Calculate main translation loss.
        main_loss = criterion(output, trg)

        # Total loss is the sum of main loss and the auxiliary importance loss.
        total_loss = main_loss + l_importance

        total_loss.backward()

        # Clip gradients to prevent exploding gradients.
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)

        optimizer.step()

        epoch_loss += total_loss.item()

    return epoch_loss / len(dataloader)


def main():
    DATASET_SIZE = 20_000
    BATCH_SIZE = 64
    EMBED_DIM = 64  # 512
    HIDDEN_DIM = 256  # 512
    N_EXPERTS = 4  # 8  # number of experts
    K = 2  # Number of experts to use per input
    EXPERT_HIDDEN_DIM = 64  # 1024
    N_EPOCHS = 10
    CLIP = 1.0

    LEARNING_RATE = 0.001

    # Load data.
    dataset, source_vocab, target_vocab = load_data(DATASET_SIZE)
    collate_fn = get_collate_fn(source_vocab, target_vocab)
    dataloader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    INPUT_DIM = len(source_vocab)
    OUTPUT_DIM = len(target_vocab)

    encoder = Encoder(INPUT_DIM, EMBED_DIM, HIDDEN_DIM, N_EXPERTS, K, EXPERT_HIDDEN_DIM)
    decoder = Decoder(
        OUTPUT_DIM, EMBED_DIM, HIDDEN_DIM, N_EXPERTS, K, EXPERT_HIDDEN_DIM
    )
    model = Seq2SeqMoE(encoder, decoder, device).to(device)

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    PAD_IDX = target_vocab.word2idx[PAD_TOKEN]
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    print("Starting training...")
    for epoch in range(N_EPOCHS):
        train_loss = train(model, dataloader, optimizer, criterion, CLIP, device)
        print(f"Epoch: {epoch + 1:02} | Train Loss: {train_loss:.3f}")

    print("Training finished.")


if __name__ == "__main__":
    main()
