import torch
from torch.utils.data import Dataset, DataLoader


class CopyDS(Dataset):
    def __init__(self, seq_len, vocab_size=8, is_selective=True):
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.is_selective = is_selective

    def __len__(self):
        return 10000  # infinite theoretically..

    def __getitem__(self, i):
        num_tokens = torch.randint(low=1, high=self.seq_len // 2 + 1, size=(1,)).item()
        inputs = torch.zeros(self.seq_len).long()
        targets = torch.zeros(self.seq_len).long()
        tokens = torch.randint(1, self.vocab_size + 1, (num_tokens,))

        if self.is_selective:
            # Tokens scattered at random positions, model must selectively remember them
            positions = torch.randperm(self.seq_len - num_tokens)[:num_tokens].sort().values
            inputs[positions] = tokens
        else:
            # Tokens grouped at the start, model just copies the block to the end
            inputs[:num_tokens] = tokens

        targets[-num_tokens:] = tokens

        return inputs, targets


if __name__ == "__main__":
    seq_len = 10
    vocab_size = 8

    dataset = CopyDS(seq_len=seq_len, vocab_size=vocab_size - 1, is_selective=True)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    while True:
        x, y = dataset[0]
        print(x)
        print(y)
        print("==")
