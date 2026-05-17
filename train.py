import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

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

    src_train, src_val, tgt_train, tgt_val = train_test_split(
        src_data, tgt_data, test_size=0.1, random_state=config.SEED
    )

    collate_fn = get_collate_fn(src_pad_idx=pad_idx, tgt_pad_idx=pad_idx)

    # Тут создаем датасет и даталоадер, это будет пздц как долго
    train_dataset = TranslationDataset(src_train, tgt_train, tokenizer, tokenizer)
    train_dataloader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=collate_fn
    )

    val_dataset = TranslationDataset(src_val, tgt_val, tokenizer, tokenizer)
    val_dataloader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=collate_fn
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
        train_loss = 0

        train_pbar = tqdm(
            train_dataloader, desc=f"Эпоха [{epoch}/{config.EPOCHS}] [Train]"
        )
        for src, tgt in train_pbar:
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

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            train_loss += loss.item()

            train_pbar.set_postfix(loss=f"{loss.item():.4f}")
        mean_tr_loss = train_loss / len(train_dataloader)

        model.eval()
        val_loss = 0

        val_pbar = tqdm(
            val_dataloader, desc=f"Эпоха [{epoch}/{config.EPOCHS}] [Val]", leave=False
        )

        with torch.no_grad():
            for src, tgt in val_pbar:
                src = src.to(config.DEVICE)
                tgt = tgt.to(config.DEVICE)

                tgt_input = tgt[:, :-1]
                tgt_y = tgt[:, 1:]

                src_mask, tgt_mask = create_masks(src, tgt_input, pad_idx=pad_idx)

                logits = model(src, tgt_input, src_mask, tgt_mask)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_y.reshape(-1))

                val_loss += loss.item()
                val_pbar.set_postfix(loss=f"{loss.item():.4f}")
        mean_val_loss = val_loss / len(val_dataloader)
        print(
            f"Итог эпохи {epoch} | Train Лосс: {mean_tr_loss:.4f} | Val Лосс: {mean_val_loss:.4f}"
        )

    torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
    print(f"Модельку сохраняем в {config.MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()
