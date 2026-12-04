"""A2: ResNet-18 classifier model and checkpoints (needs PyTorch and torchvision).

- No weights are ever downloaded. Initial weights come from a local state-dict file named in the config
  (ImageNet pretraining is [Proposed]), or the network starts from random initialisation.
- The output layer has one unit per category-list row, in file order (logits column order, FZ-11).
- Fine-tuning depth (PV-9) is a config value: full, last_block (layer4 + fc) or head_only (fc).
- Checkpoints are created exclusively (never overwritten) and loaded with weights_only=True."""
import torch
import torchvision

FINE_TUNE_TRAINABLE = {"full": None, "last_block": ("layer4.", "fc."), "head_only": ("fc.",)}
FEATURE_DIM = 512                                       # ResNet-18 penultimate width


def build_model(num_classes, fine_tune, initial_state_dict=None):
    """ResNet-18 with a `num_classes` output layer. `initial_state_dict` (optional) is a full ImageNet-shaped
    state dict loaded strictly before the output layer is replaced."""
    if fine_tune not in FINE_TUNE_TRAINABLE:
        raise ValueError(f"fine_tune must be one of {list(FINE_TUNE_TRAINABLE)}")
    model = torchvision.models.resnet18(weights=None)
    if initial_state_dict is not None:
        model.load_state_dict(initial_state_dict, strict=True)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    prefixes = FINE_TUNE_TRAINABLE[fine_tune]
    for name, p in model.named_parameters():
        p.requires_grad = prefixes is None or name.startswith(prefixes)
    return model


def set_train_mode(model, fine_tune):
    """Training mode for the trainable part only. Frozen modules stay in eval mode, so their BatchNorm running
    statistics do not change either (frozen means frozen, not just "no gradient")."""
    model.train()
    prefixes = FINE_TUNE_TRAINABLE[fine_tune]
    if prefixes is None:
        return model
    for name, module in model.named_modules():
        if name and not (name + ".").startswith(prefixes):
            module.eval()
    return model


def logits_and_features(model, x):
    """Return (logits, penultimate features) for a batch, as contract 1 needs both."""
    m = model
    x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    x = m.layer4(m.layer3(m.layer2(m.layer1(x))))
    features = torch.flatten(m.avgpool(x), 1)
    return m.fc(features), features


def save_checkpoint(path, model, meta):
    """Write {"state_dict", "meta"} to `path`, refusing to replace an existing file."""
    with open(path, "xb") as fh:
        write_checkpoint(fh, model, meta)


def write_checkpoint(fh, model, meta):
    """Write {"state_dict", "meta"} into an open binary file (the caller opens it exclusively)."""
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "meta": dict(meta)}, fh)


def load_checkpoint(path):
    """Return (model, meta) from a checkpoint written by save_checkpoint (safe weights_only load)."""
    obj = torch.load(path, map_location="cpu", weights_only=True)
    meta = obj["meta"]
    model = build_model(len(meta["category_names"]), meta["fine_tune"])
    model.load_state_dict(obj["state_dict"], strict=True)
    model.eval()
    return model, meta
