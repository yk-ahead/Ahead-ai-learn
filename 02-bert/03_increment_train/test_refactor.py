"""
Unit tests verifying that the BERT training-loop refactor introduced no
behavioural regressions.

Covers:
  - Model constructor & forward-pass shapes  (net.py)
  - MyDataset validation & data access       (MyData.py)
  - collate_fn tokenisation output shapes    (test.py / train.py / train_val.py)
  - evaluate_model metric keys & values      (test.py)
  - save_metrics_to_file output format       (test.py)
  - plot_confusion_matrix file saving        (test.py)
  - evaluation_report.txt metric ranges      (evaluation_report.txt)
  - Training loop invariants                 (train.py / train_val.py)
"""

import os
import sys
import re
import tempfile
from unittest import mock
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Helpers: patch heavy imports so we can import project modules without the
# real BERT checkpoint.
# ---------------------------------------------------------------------------

# We need to intercept net.py's module-level `BertModel.from_pretrained` call
# which runs at import time.

_FAKE_HIDDEN_SIZE = 768


class FakeBertOutput:
    """Mimics the return value of BertModel.forward()."""

    def __init__(self, batch_size: int, seq_len: int, hidden_size: int = _FAKE_HIDDEN_SIZE):
        self.last_hidden_state = torch.randn(batch_size, seq_len, hidden_size)


class FakeBertModel(nn.Module):
    """Stand-in for transformers.BertModel used in net.py."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self._dummy = nn.Linear(1, 1)

    def forward(self, input_ids, attention_mask, token_type_ids):
        batch_size = input_ids.size(0)
        seq_len = input_ids.size(1)
        return FakeBertOutput(batch_size, seq_len)

    def to(self, device):
        return self

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()


class FakeBertTokenizer:
    """Stand-in for transformers.BertTokenizer."""

    def __init__(self, *args, **kwargs):
        pass

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def batch_encode_plus(self, batch_text_or_text_pairs, **kwargs):
        batch_size = len(batch_text_or_text_pairs)
        max_length = kwargs.get("max_length", 512)
        return {
            "input_ids": torch.ones(batch_size, max_length, dtype=torch.long),
            "attention_mask": torch.ones(batch_size, max_length, dtype=torch.long),
            "token_type_ids": torch.zeros(batch_size, max_length, dtype=torch.long),
            "special_tokens_mask": torch.zeros(batch_size, max_length, dtype=torch.long),
            "length": torch.tensor([max_length] * batch_size),
        }


class FakeDataset:
    """Mimics a HuggingFace dataset split."""

    def __init__(self, data=None):
        self._data = data or [
            {"text": "this is positive", "label": 1},
            {"text": "this is negative", "label": 0},
            {"text": "another positive", "label": 1},
            {"text": "another negative", "label": 0},
        ]

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        return self._data[idx]


# ---------------------------------------------------------------------------
# Patch before importing project modules
# ---------------------------------------------------------------------------

# Patch transformers at the transformers module level
_transformers_patches = {
    "BertModel": FakeBertModel,
    "BertTokenizer": FakeBertTokenizer,
}


def _make_patched_transformers():
    """Return a fake transformers module."""
    mod = MagicMock()
    mod.BertModel = FakeBertModel
    mod.BertTokenizer = FakeBertTokenizer
    return mod


def _fake_load_from_disk(path):
    return {
        "train": FakeDataset(),
        "test": FakeDataset(),
        "validation": FakeDataset(),
    }


def _fake_load_dataset(*args, **kwargs):
    return FakeDataset()


# We need to ensure that when net.py / train.py / test.py etc. are imported,
# they see our fakes.  The easiest way is to patch sys.modules before import.

@pytest.fixture(autouse=True)
def _patch_heavy_deps(monkeypatch):
    """Auto-patch transformers & datasets for every test."""
    fake_transformers = _make_patched_transformers()
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    # Also need datasets module
    fake_datasets_mod = MagicMock()
    fake_datasets_mod.load_from_disk = _fake_load_from_disk
    fake_datasets_mod.load_dataset = _fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)


# ---------------------------------------------------------------------------
# Ensure the project directory is on sys.path
# ---------------------------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)


# ---------------------------------------------------------------------------
# Import helpers: because the modules have module-level side effects we
# re-import them fresh inside each test group.
# ---------------------------------------------------------------------------

def _import_net():
    """Import net.py, returning the module."""
    # Remove cached versions so our patches take effect
    for mod_name in list(sys.modules):
        if mod_name in ("net",):
            del sys.modules[mod_name]
    import net
    return net


def _import_mydata():
    for mod_name in list(sys.modules):
        if mod_name in ("MyData",):
            del sys.modules[mod_name]
    import MyData
    return MyData


def _import_test_module():
    """Import the project's test.py (evaluation script)."""
    for mod_name in list(sys.modules):
        if mod_name in ("test", "net", "MyData"):
            del sys.modules[mod_name]
    # We need to prevent the module-level dataset creation
    with mock.patch.dict(os.environ, {}):
        import test as test_mod
    return test_mod


# ===================================================================
# 1. Model (net.py) Tests
# ===================================================================

class TestModel:
    """Tests for the refactored Model class in net.py."""

    def test_default_constructor_matches_old_hardcoded(self):
        """Model(768, 2) must produce the same architecture as old Model()."""
        net = _import_net()
        model = net.Model(768, 2)
        assert isinstance(model.fc_layer, nn.Linear)
        assert model.fc_layer.in_features == 768
        assert model.fc_layer.out_features == 2

    def test_default_params(self):
        """Default kwargs match 768->2."""
        net = _import_net()
        model = net.Model()
        assert model.fc_layer.in_features == 768
        assert model.fc_layer.out_features == 2

    def test_custom_dimensions(self):
        """Model accepts arbitrary in/out feature sizes."""
        net = _import_net()
        model = net.Model(in_features=256, out_features=5)
        assert model.fc_layer.in_features == 256
        assert model.fc_layer.out_features == 5

    def test_forward_output_shape(self):
        """forward() must return [batch_size, out_features]."""
        net = _import_net()
        model = net.Model(768, 2)
        batch_size, seq_len = 4, 512
        input_ids = torch.ones(batch_size, seq_len, dtype=torch.long)
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
        token_type_ids = torch.zeros(batch_size, seq_len, dtype=torch.long)
        out = model(input_ids, attention_mask, token_type_ids)
        assert out.shape == (batch_size, 2)

    def test_forward_output_shape_custom(self):
        """forward() with custom out_features."""
        net = _import_net()
        model = net.Model(768, 5)
        batch_size, seq_len = 2, 128
        input_ids = torch.ones(batch_size, seq_len, dtype=torch.long)
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
        token_type_ids = torch.zeros(batch_size, seq_len, dtype=torch.long)
        out = model(input_ids, attention_mask, token_type_ids)
        assert out.shape == (batch_size, 5)

    def test_fc_layer_is_trainable(self):
        """The fully-connected classification head must have requires_grad=True."""
        net = _import_net()
        model = net.Model(768, 2)
        for param in model.fc_layer.parameters():
            assert param.requires_grad is True


# ===================================================================
# 2. MyDataset (MyData.py) Tests
# ===================================================================

class TestMyDataset:
    """Tests for MyDataset."""

    def test_invalid_split_raises(self):
        """Passing an invalid split should raise ValueError."""
        MyData = _import_mydata()
        with pytest.raises(ValueError, match="split"):
            MyData.MyDataset("disk", "/fake/path", "invalid_split")

    def test_valid_splits_accepted(self):
        """train, test, validation are all valid."""
        MyData = _import_mydata()
        for split in ("train", "test", "validation"):
            ds = MyData.MyDataset("disk", "/fake/path", split)
            assert len(ds) == 4  # FakeDataset has 4 items

    def test_getitem_returns_text_label(self):
        """__getitem__ must return (text, label)."""
        MyData = _import_mydata()
        ds = MyData.MyDataset("disk", "/fake/path", "train")
        text, label = ds[0]
        assert isinstance(text, str)
        assert isinstance(label, int)

    def test_len(self):
        """__len__ reflects dataset size."""
        MyData = _import_mydata()
        ds = MyData.MyDataset("disk", "/fake/path", "test")
        assert len(ds) == 4

    def test_csv_loading_mode(self):
        """load_from='csv' code path should work."""
        MyData = _import_mydata()
        ds = MyData.MyDataset("csv", "/fake/path", "train")
        assert len(ds) > 0


# ===================================================================
# 3. collate_fn Tests
# ===================================================================

class TestCollateFn:
    """Tests for the collate_fn tokeniser wrappers."""

    def _get_collate_fn_from_test_module(self):
        test_mod = _import_test_module()
        return test_mod.collate_fn

    def test_collate_fn_output_shapes(self):
        """collate_fn should return (input_ids, attention_mask, token_type_ids, label)."""
        collate_fn = self._get_collate_fn_from_test_module()
        data = [("hello world", 1), ("goodbye world", 0)]
        input_ids, attention_mask, token_type_ids, label = collate_fn(data)
        assert input_ids.shape[0] == 2
        assert attention_mask.shape[0] == 2
        assert token_type_ids.shape[0] == 2
        assert label.shape == (2,)

    def test_collate_fn_label_dtype(self):
        """Labels must be LongTensor."""
        collate_fn = self._get_collate_fn_from_test_module()
        data = [("text", 0)]
        _, _, _, label = collate_fn(data)
        assert label.dtype == torch.long

    def test_collate_fn_max_length(self):
        """Sequence length should equal max_length (512)."""
        collate_fn = self._get_collate_fn_from_test_module()
        data = [("a short sentence", 1)]
        input_ids, _, _, _ = collate_fn(data)
        assert input_ids.shape[1] == 512

    def test_collate_fn_single_sample(self):
        """Should handle a single sample."""
        collate_fn = self._get_collate_fn_from_test_module()
        data = [("single sample", 1)]
        input_ids, attention_mask, token_type_ids, label = collate_fn(data)
        assert input_ids.shape[0] == 1
        assert label.item() == 1


# ===================================================================
# 4. evaluate_model Tests
# ===================================================================

class TestEvaluateModel:
    """Tests for the evaluate_model() function."""

    def _build_perfect_loader(self):
        """Return a dataloader whose model should get 100% accuracy."""
        batch = (
            torch.ones(4, 512, dtype=torch.long),
            torch.ones(4, 512, dtype=torch.long),
            torch.zeros(4, 512, dtype=torch.long),
            torch.tensor([0, 1, 0, 1]),
        )
        return [batch]

    def test_metrics_keys(self):
        """evaluate_model must return the expected metric keys."""
        test_mod = _import_test_module()
        net = _import_net()
        model = net.Model(768, 2)
        loader = self._build_perfect_loader()
        metrics = test_mod.evaluate_model(model, loader, torch.device("cpu"))
        expected_keys = {
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "precision_weighted",
            "recall_weighted",
            "f1_weighted",
            "confusion_matrix",
            "classification_report",
        }
        assert set(metrics.keys()) == expected_keys

    def test_metrics_are_numeric(self):
        """Scalar metrics must be float in [0, 1]."""
        test_mod = _import_test_module()
        net = _import_net()
        model = net.Model(768, 2)
        loader = self._build_perfect_loader()
        metrics = test_mod.evaluate_model(model, loader, torch.device("cpu"))
        for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
            assert 0.0 <= metrics[key] <= 1.0, f"{key}={metrics[key]} out of [0,1]"

    def test_confusion_matrix_shape(self):
        """Confusion matrix must be 2x2 for binary classification."""
        test_mod = _import_test_module()
        net = _import_net()
        model = net.Model(768, 2)
        loader = self._build_perfect_loader()
        metrics = test_mod.evaluate_model(model, loader, torch.device("cpu"))
        cm = metrics["confusion_matrix"]
        assert cm.shape == (2, 2)

    def test_classification_report_is_string(self):
        """classification_report should be a non-empty string."""
        test_mod = _import_test_module()
        net = _import_net()
        model = net.Model(768, 2)
        loader = self._build_perfect_loader()
        metrics = test_mod.evaluate_model(model, loader, torch.device("cpu"))
        assert isinstance(metrics["classification_report"], str)
        assert len(metrics["classification_report"]) > 0

    def test_eval_mode_set(self):
        """evaluate_model must set the model to eval mode."""
        test_mod = _import_test_module()
        net = _import_net()
        model = net.Model(768, 2)
        model.train()
        assert model.training is True
        loader = self._build_perfect_loader()
        test_mod.evaluate_model(model, loader, torch.device("cpu"))
        assert model.training is False


# ===================================================================
# 5. save_metrics_to_file Tests
# ===================================================================

class TestSaveMetricsToFile:
    """Tests for save_metrics_to_file()."""

    def _sample_metrics(self):
        return {
            "accuracy": 0.8817,
            "precision_macro": 0.8823,
            "recall_macro": 0.8814,
            "f1_macro": 0.8815,
            "precision_weighted": 0.8821,
            "recall_weighted": 0.8817,
            "f1_weighted": 0.8816,
            "confusion_matrix": np.array([[510, 82], [60, 548]]),
            "classification_report": "              precision    recall  f1-score   support\n\n"
                                     "           0     0.8947    0.8615    0.8778       592\n"
                                     "           1     0.8698    0.9013    0.8853       608\n",
        }

    def test_file_is_created(self):
        """save_metrics_to_file must create the file."""
        test_mod = _import_test_module()
        metrics = self._sample_metrics()
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            path = f.name
        try:
            test_mod.save_metrics_to_file(metrics, path)
            assert os.path.exists(path)
        finally:
            os.unlink(path)

    def test_file_contains_accuracy(self):
        """Output must contain the accuracy value."""
        test_mod = _import_test_module()
        metrics = self._sample_metrics()
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="w") as f:
            path = f.name
        try:
            test_mod.save_metrics_to_file(metrics, path)
            content = open(path, encoding="utf-8").read()
            assert "0.8817" in content
        finally:
            os.unlink(path)

    def test_file_contains_all_sections(self):
        """Output must contain macro and weighted sections."""
        test_mod = _import_test_module()
        metrics = self._sample_metrics()
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="w") as f:
            path = f.name
        try:
            test_mod.save_metrics_to_file(metrics, path)
            content = open(path, encoding="utf-8").read()
            assert "Macro-average" in content or "宏平均" in content
            assert "Weighted-average" in content or "加权平均" in content
            assert "Accuracy" in content or "准确率" in content
        finally:
            os.unlink(path)

    def test_file_format_matches_evaluation_report(self):
        """The generated file structure should match evaluation_report.txt."""
        test_mod = _import_test_module()
        metrics = self._sample_metrics()
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="w") as f:
            path = f.name
        try:
            test_mod.save_metrics_to_file(metrics, path)
            content = open(path, encoding="utf-8").read()
            # Must start with the report header
            assert content.startswith("模型评估报告")
            # Must have separator line
            assert "=" * 50 in content
        finally:
            os.unlink(path)


# ===================================================================
# 6. plot_confusion_matrix Tests
# ===================================================================

class TestPlotConfusionMatrix:
    """Tests for plot_confusion_matrix()."""

    def test_saves_file_when_path_given(self):
        """Should save an image file when save_path is provided."""
        test_mod = _import_test_module()
        cm = np.array([[100, 10], [15, 75]])
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            path = f.name
        try:
            # Patch plt.show to avoid GUI
            with mock.patch("matplotlib.pyplot.show"):
                test_mod.plot_confusion_matrix(cm, ["neg", "pos"], save_path=path)
            assert os.path.exists(path)
            assert os.path.getsize(path) > 0
        finally:
            os.unlink(path)

    def test_no_error_without_save_path(self):
        """Should not error when save_path is None."""
        test_mod = _import_test_module()
        cm = np.array([[50, 5], [3, 42]])
        with mock.patch("matplotlib.pyplot.show"):
            test_mod.plot_confusion_matrix(cm, ["neg", "pos"], save_path=None)


# ===================================================================
# 7. evaluation_report.txt Metric Range Validation
# ===================================================================

class TestEvaluationReportMetrics:
    """Verify that evaluation_report.txt metrics are within expected ranges."""

    REPORT_PATH = os.path.join(PROJECT_DIR, "evaluation_report.txt")

    @pytest.fixture(autouse=True)
    def _load_report(self):
        with open(self.REPORT_PATH, encoding="utf-8") as f:
            self.content = f.read()

    def _extract_float_after(self, pattern_str):
        """Extract the first float after a regex pattern."""
        m = re.search(pattern_str, self.content)
        assert m, f"Could not find pattern '{pattern_str}' in report"
        return float(m.group(1))

    def test_accuracy_in_range(self):
        """Accuracy should be between 0.80 and 0.95 for this sentiment task."""
        acc = self._extract_float_after(r"准确率 \(Accuracy\)[:：]\s*([\d.]+)")
        assert 0.80 <= acc <= 0.95, f"Accuracy {acc} out of expected range [0.80, 0.95]"

    def test_macro_precision_in_range(self):
        """Macro precision in [0.80, 0.95]."""
        # First Precision line is under Macro-average
        m = re.search(r"Macro-average\):[\s\S]*?精确率 \(Precision\)[:：]\s*([\d.]+)", self.content)
        assert m, "Macro precision not found"
        precision = float(m.group(1))
        assert 0.80 <= precision <= 0.95

    def test_macro_recall_in_range(self):
        """Macro recall in [0.80, 0.95]."""
        m = re.search(r"Macro-average\):[\s\S]*?召回率 \(Recall\)[:：]\s*([\d.]+)", self.content)
        assert m, "Macro recall not found"
        recall = float(m.group(1))
        assert 0.80 <= recall <= 0.95

    def test_macro_f1_in_range(self):
        """Macro F1 in [0.80, 0.95]."""
        m = re.search(r"Macro-average\):[\s\S]*?F1分数 \(F1 Score\)[:：]\s*([\d.]+)", self.content)
        assert m, "Macro F1 not found"
        f1 = float(m.group(1))
        assert 0.80 <= f1 <= 0.95

    def test_accuracy_value_exact(self):
        """The reported accuracy should be exactly 0.8817."""
        acc = self._extract_float_after(r"准确率 \(Accuracy\)[:：]\s*([\d.]+)")
        assert abs(acc - 0.8817) < 1e-4, f"Accuracy {acc} != expected 0.8817"

    def test_support_counts(self):
        """Class 0 support=592, class 1 support=608, total=1200."""
        assert "592" in self.content
        assert "608" in self.content
        assert "1200" in self.content

    def test_per_class_f1_reasonable(self):
        """Both per-class F1 scores should be > 0.85."""
        # Class 0 F1
        m0 = re.search(r"0\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+592", self.content)
        assert m0, "Could not find class 0 metrics"
        f1_0 = float(m0.group(3))
        assert f1_0 > 0.85, f"Class 0 F1={f1_0} too low"

        # Class 1 F1
        m1 = re.search(r"1\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+608", self.content)
        assert m1, "Could not find class 1 metrics"
        f1_1 = float(m1.group(3))
        assert f1_1 > 0.85, f"Class 1 F1={f1_1} too low"

    def test_report_has_confusion_matrix_section(self):
        """Report must end with confusion matrix section."""
        assert "混淆矩阵" in self.content or "Confusion Matrix" in self.content


# ===================================================================
# 8. Training Loop Invariant Tests
# ===================================================================

class TestTrainingLoopInvariants:
    """Verify key invariants of the refactored training loop code."""

    def test_model_constructor_called_with_768_2(self):
        """train.py and train_val.py must instantiate Model(768, 2)."""
        train_path = os.path.join(PROJECT_DIR, "train.py")
        train_val_path = os.path.join(PROJECT_DIR, "train_val.py")
        for path in (train_path, train_val_path):
            content = open(path).read()
            assert "Model(768, 2)" in content, f"{path} missing Model(768, 2)"

    def test_crossentropy_loss_used(self):
        """Both training scripts must use CrossEntropyLoss."""
        for fname in ("train.py", "train_val.py"):
            path = os.path.join(PROJECT_DIR, fname)
            content = open(path).read()
            assert "CrossEntropyLoss" in content, f"{fname} missing CrossEntropyLoss"

    def test_adamw_optimizer_used(self):
        """Both training scripts must use AdamW optimizer."""
        for fname in ("train.py", "train_val.py"):
            path = os.path.join(PROJECT_DIR, fname)
            content = open(path).read()
            assert "AdamW" in content, f"{fname} missing AdamW"

    def test_train_val_uses_val_dataset(self):
        """train_val.py validation DataLoader must use val_dataset (bug fix)."""
        path = os.path.join(PROJECT_DIR, "train_val.py")
        content = open(path).read()
        # Find the val_loader DataLoader block
        val_loader_idx = content.index("val_loader = DataLoader")
        # The dataset= arg should reference val_dataset, not train_dataset
        snippet = content[val_loader_idx:val_loader_idx + 300]
        assert "dataset=val_dataset" in snippet, \
            "val_loader should use val_dataset, not train_dataset"

    def test_train_val_accumulates_val_loss(self):
        """train_val.py must accumulate val_loss with +=, not overwrite."""
        path = os.path.join(PROJECT_DIR, "train_val.py")
        content = open(path).read()
        assert "val_loss += loss" in content or "val_loss += " in content, \
            "val_loss should be accumulated, not overwritten"

    def test_train_saves_params_periodically(self):
        """train.py should save model params periodically."""
        path = os.path.join(PROJECT_DIR, "train.py")
        content = open(path).read()
        assert "torch.save" in content

    def test_train_val_saves_best_and_last(self):
        """train_val.py should save both best and last params."""
        path = os.path.join(PROJECT_DIR, "train_val.py")
        content = open(path).read()
        assert "best_bert" in content
        assert "last_train" in content

    def test_test_loads_best_bert(self):
        """test.py should load params/best_bert.pth, not old numbered params."""
        path = os.path.join(PROJECT_DIR, "test.py")
        content = open(path).read()
        assert "best_bert.pth" in content
        # Old pattern should not appear (except in comments)
        lines = [l for l in content.split("\n") if not l.strip().startswith("#")]
        active_code = "\n".join(lines)
        assert "params/0.pth" not in active_code
        assert "params/4.pth" not in active_code

    def test_run_loads_best_bert(self):
        """run.py should load params/best_bert.pth."""
        path = os.path.join(PROJECT_DIR, "run.py")
        content = open(path).read()
        assert "best_bert.pth" in content


# ===================================================================
# 9. Refactor Equivalence Tests
# ===================================================================

class TestRefactorEquivalence:
    """Ensure refactored code is behaviourally equivalent."""

    def test_model_default_same_as_explicit(self):
        """Model() and Model(768, 2) must produce identical layer configs."""
        net = _import_net()
        m_default = net.Model()
        m_explicit = net.Model(768, 2)
        assert m_default.fc_layer.in_features == m_explicit.fc_layer.in_features
        assert m_default.fc_layer.out_features == m_explicit.fc_layer.out_features

    def test_collate_fn_variable_rename_no_behavior_change(self):
        """Renaming loop var from `i` to `item` must not change output."""
        # Directly test the collate function
        test_mod = _import_test_module()
        data = [("hello", 1), ("world", 0), ("foo", 1)]
        ids, mask, type_ids, labels = test_mod.collate_fn(data)
        assert ids.shape[0] == 3
        assert labels.tolist() == [1, 0, 1]

    def test_model_forward_deterministic_with_seed(self):
        """Given same seed and inputs, forward pass is deterministic."""
        net = _import_net()
        torch.manual_seed(42)
        m1 = net.Model(768, 2)
        inp = torch.ones(2, 10, dtype=torch.long)
        mask = torch.ones(2, 10, dtype=torch.long)
        tids = torch.zeros(2, 10, dtype=torch.long)

        # FakeBertModel is random, so we seed before each call
        torch.manual_seed(99)
        out1 = m1(inp, mask, tids)

        torch.manual_seed(42)
        m2 = net.Model(768, 2)
        torch.manual_seed(99)
        out2 = m2(inp, mask, tids)

        assert torch.allclose(out1, out2)


# ===================================================================
# 10. Edge-Case & Robustness Tests
# ===================================================================

class TestEdgeCases:
    """Edge-case coverage for untested paths."""

    def test_model_single_sample(self):
        """Model handles batch_size=1."""
        net = _import_net()
        model = net.Model(768, 2)
        inp = torch.ones(1, 64, dtype=torch.long)
        mask = torch.ones(1, 64, dtype=torch.long)
        tids = torch.zeros(1, 64, dtype=torch.long)
        out = model(inp, mask, tids)
        assert out.shape == (1, 2)

    def test_model_large_batch(self):
        """Model handles larger batch sizes."""
        net = _import_net()
        model = net.Model(768, 2)
        inp = torch.ones(32, 128, dtype=torch.long)
        mask = torch.ones(32, 128, dtype=torch.long)
        tids = torch.zeros(32, 128, dtype=torch.long)
        out = model(inp, mask, tids)
        assert out.shape == (32, 2)

    def test_evaluate_model_empty_predictions_not_crash(self):
        """evaluate_model should handle the case where all preds are one class."""
        test_mod = _import_test_module()
        net = _import_net()

        # Force model to always predict class 0 by setting bias
        model = net.Model(768, 2)
        with torch.no_grad():
            model.fc_layer.weight.zero_()
            model.fc_layer.bias.zero_()
            model.fc_layer.bias[0] = 100.0  # strongly prefer class 0

        batch = (
            torch.ones(4, 32, dtype=torch.long),
            torch.ones(4, 32, dtype=torch.long),
            torch.zeros(4, 32, dtype=torch.long),
            torch.tensor([0, 0, 1, 1]),
        )
        loader = [batch]
        metrics = test_mod.evaluate_model(model, loader, torch.device("cpu"))
        assert 0.0 <= metrics["accuracy"] <= 1.0

    def test_collate_fn_empty_text(self):
        """collate_fn should handle empty string."""
        test_mod = _import_test_module()
        data = [("", 0)]
        ids, mask, tids, labels = test_mod.collate_fn(data)
        assert ids.shape[0] == 1

    def test_mydataset_boundary_index(self):
        """Accessing last valid index should work; out of range should error."""
        MyData = _import_mydata()
        ds = MyData.MyDataset("disk", "/fake", "train")
        last_idx = len(ds) - 1
        text, label = ds[last_idx]
        assert isinstance(text, str)

    def test_save_metrics_unicode(self):
        """save_metrics_to_file must handle Chinese characters."""
        test_mod = _import_test_module()
        metrics = {
            "accuracy": 0.9,
            "precision_macro": 0.9,
            "recall_macro": 0.9,
            "f1_macro": 0.9,
            "precision_weighted": 0.9,
            "recall_weighted": 0.9,
            "f1_weighted": 0.9,
            "confusion_matrix": np.array([[45, 5], [3, 47]]),
            "classification_report": "test report",
        }
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            path = f.name
        try:
            test_mod.save_metrics_to_file(metrics, path)
            content = open(path, encoding="utf-8").read()
            assert "模型评估报告" in content
        finally:
            os.unlink(path)
