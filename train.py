import random
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import config
from utils.prepare_data import prepare_pairs, load_tokenizer
from utils.dataset import TranslationDataset, get_collate_fn
from utils.masks import create_masks
from model.transformer import Transformer


def linear_warmup_sched(opt, warmup_steps, total_steps):
    def mult(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return LambdaLR(opt, mult)


def generate_sample(model, src_text, tokenizer, device, max_len=64):
    model.eval()
    with torch.no_grad():
        src_ids = tokenizer.encode(src_text) + [tokenizer.vocab["<EOS>"]]
        src_tensor = torch.tensor([src_ids]).to(device)

        tgt_ids = [tokenizer.vocab["<SOS>"]]
        pad_idx = tokenizer.vocab["<PAD>"]

        for _ in range(max_len):
            tgt_tensor = torch.tensor([tgt_ids]).to(device)

            src_mask, tgt_mask = create_masks(src_tensor, tgt_tensor, pad_idx=pad_idx)

            logits = model(src_tensor, tgt_tensor, src_mask, tgt_mask)

            next_token = logits.argmax(dim=-1)[:, -1].item()

            tgt_ids.append(next_token)

            if next_token == tokenizer.vocab["<EOS>"]:
                break

    if tgt_ids[-1] == tokenizer.vocab["<EOS>"]:
        decoded_text = tokenizer.decode(tgt_ids[1:-1])
    else:
        decoded_text = tokenizer.decode(tgt_ids[1:])

    return decoded_text


def main():
    print(f"У меня {config.DEVICE}")

    # Тут грузим данные и сохраненный токенайзер
    src_data, tgt_data = prepare_pairs(config.CSV_PATH, max_pairs=config.MAX_PAIRS)  # type: ignore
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

    tot_steps = len(train_dataloader) * config.EPOCHS
    warmup_steps = int(tot_steps * config.WARMUP)
    scheduler = linear_warmup_sched(optimizer, warmup_steps, tot_steps)

    best_val_loss = float("inf")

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

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(src, tgt_input, src_mask, tgt_mask)
                # (batch * seq_len, vocab_size)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_y.reshape(-1))

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

            train_loss += loss.item()

            cur_lr = scheduler.get_last_lr()[0]
            train_pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{cur_lr:.6f}")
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

                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(src, tgt_input, src_mask, tgt_mask)
                    loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_y.reshape(-1))

                val_loss += loss.item()
                val_pbar.set_postfix(loss=f"{loss.item():.4f}")
        mean_val_loss = val_loss / len(val_dataloader)
        print(
            f"Итог эпохи {epoch} | Train Лосс: {mean_tr_loss:.4f} | Val Лосс: {mean_val_loss:.4f}"
        )

        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            torch.save(model.state_dict(), config.BEST_MODEL)
            print(
                f"Сохранена лучшая моделька в {config.BEST_MODEL} | Val Loss: {mean_val_loss:.4f}"
            )

        print("\n--- Примеры генерации после этой эпохи ---")
        sample_indices = random.sample(range(len(src_val)), 3)
        for i in sample_indices:
            sample_src = src_val[i]
            sample_tgt_true = tgt_val[i]

            sample_tgt_pred = generate_sample(
                model=model,
                src_text=sample_src,
                tokenizer=tokenizer,
                device=config.DEVICE,
                max_len=config.MAX_SEQ_LEN,
            )

            print(f"Вход:   {sample_src}")
            print(f"Ожид:   {sample_tgt_true}")
            print(f"Предск: {sample_tgt_pred}")
            print("-" * 40)
        print("\n")

    torch.save(model.state_dict(), config.MODEL_LAST)
    print(f"Модельку сохраняем в {config.MODEL_LAST}")


if __name__ == "__main__":
    main()
