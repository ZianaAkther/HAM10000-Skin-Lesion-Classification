"""Unit tests for training/engine.py, using tiny fake models and fake data (no images)."""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from training.engine import evaluate, train_one_epoch

DEVICE = torch.device("cpu")


class PassThrough(nn.Module):
    """A fake 'model' whose output scores are simply its input."""

    def forward(self, scores):
        return scores


class TwoInputModel(nn.Module):
    """A fake Model 3: takes an image AND metadata, like the multimodal model."""

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4 + 20, 7)

    def forward(self, image, metadata):
        return self.layer(torch.cat([image.flatten(1), metadata], dim=1))


def test_perfect_predictions_give_perfect_metrics():
    labels = torch.tensor([0, 1, 2, 3, 4, 5, 6, 6])
    scores = nn.functional.one_hot(labels, 7).float() * 10
    loader = DataLoader(TensorDataset(scores, labels), batch_size=3)
    result = evaluate(PassThrough(), loader, nn.CrossEntropyLoss(), DEVICE)
    assert result["accuracy"] == 1.0
    assert result["macro_f1"] == 1.0
    assert result["balanced_accuracy"] == 1.0
    assert result["per_class_recall"] == [1.0] * 7
    assert list(result["y_pred"]) == labels.tolist()


def test_always_predicting_one_class_gets_low_macro_f1():
    labels = torch.tensor([5] * 6 + [0, 1, 2, 3, 4, 6])
    scores = nn.functional.one_hot(torch.full_like(labels, 5), 7).float()
    loader = DataLoader(TensorDataset(scores, labels), batch_size=4)
    result = evaluate(PassThrough(), loader, nn.CrossEntropyLoss(), DEVICE)
    assert result["accuracy"] == 0.5
    assert result["macro_f1"] < 0.2


def test_training_lowers_the_loss():
    torch.manual_seed(0)
    images = torch.randn(64, 3, 4, 4)
    labels = images[:, 0, 0, 0].gt(0).long()
    model = nn.Sequential(nn.Flatten(), nn.Linear(48, 7))
    loader = DataLoader(TensorDataset(images, labels), batch_size=16, shuffle=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    first = train_one_epoch(model, loader, nn.CrossEntropyLoss(), optimizer, DEVICE)
    for _ in range(20):
        last = train_one_epoch(model, loader, nn.CrossEntropyLoss(), optimizer, DEVICE)
    assert last < first / 2


def test_evaluate_does_not_change_the_model():
    model = nn.Sequential(nn.Flatten(), nn.Linear(48, 7))
    before = [p.clone() for p in model.parameters()]
    loader = DataLoader(TensorDataset(torch.randn(8, 3, 4, 4), torch.randint(0, 7, (8,))), batch_size=4)
    evaluate(model, loader, nn.CrossEntropyLoss(), DEVICE)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_batches_with_metadata_work():
    images, metadata, labels = torch.randn(6, 1, 2, 2), torch.randn(6, 20), torch.randint(0, 7, (6,))
    loader = DataLoader(TensorDataset(images, metadata, labels), batch_size=3)
    model = TwoInputModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = train_one_epoch(model, loader, nn.CrossEntropyLoss(), optimizer, DEVICE)
    result = evaluate(model, loader, nn.CrossEntropyLoss(), DEVICE)
    assert loss > 0 and result["probs"].shape == (6, 7)


if __name__ == "__main__":
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"All {len(tests)} tests passed.")

    