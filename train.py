import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from utils.prepare_data import prepare_pairs, load_tokenizer
from utils.dataset import TranslationDataset, get_collate_fn
from utils.masks import create_masks
from model.transformer import Transformer


def main():
    print(f"У меня {config.DEVICE}")

    # Тут грузим данные и сохраненный токенайзер
    src_data, tgt_data = prepare_pairs(config.CSV_PATH)
    tokenizer = load_tokenizer(config.VOCAB_SIZE, config.TOKENIZER_PATH)

    pad_idx = tokenizer.vocab["<PAD>"]

    # Тут создаем датасет и даталоадер, это будет пздц как долго
    dataset = TranslationDataset(
        src_texts=src_data,
        tgt_texts=tgt_data,
        src_tokenizer=tokenizer,
        tgt_tokenizer=tokenizer,
    )

    collate_fn = get_collate_fn(src_pad_idx=pad_idx, tgt_pad_idx=pad_idx)
    dataloader = DataLoader(
        dataset, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=collate_fn
    )

    model = Transformer(
        src_vocab_size=config.VOCAB_SIZE,
        tgt_vocab_size=config.VOCAB_SIZE,
        max_seq_len=config.MAX_SEQ_LEN,
        d_model=config.D_MODEL,
        num_layers=config.NUM_LAYERS,
        num_heads=config.NUM_HEADS,
        d_ff=config.D_FF,
        dropout=config.DROPOUT,
    ).to(config.DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

    print("Начинаем обучение!!!")
    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        epoch_loss = 0

        for src, tgt in dataloader:
            src = src.to(config.DEVICE)
            tgt = tgt.to(config.DEVICE)

            # в декодер подаем на вход все кроме последнего токена
            # так как EOS он должен предсказать сам
            tgt_input = tgt[:, :-1]
            tgt_y = tgt[:, 1:]

            src_mask, tgt_mask = create_masks(src, tgt_input, pad_idx=pad_idx)

            logits = model(src, tgt_input, src_mask, tgt_mask)

            # (batch * seq_len, vocab_size)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_y.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        mean_loss = epoch_loss / len(dataloader)
        print(f"Эпоха [{epoch}/{config.EPOCHS}] | Лосс: {mean_loss:.4f}")

    torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
    print(f"Модельку сохраняем в {config.MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()
