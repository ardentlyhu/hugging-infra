"""Check next-token supervision in the LLaMA3 notebook's real training code."""

import ast
import json
from pathlib import Path
import unittest
from unittest.mock import patch

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:
    torch = None


NOTEBOOK = (
    Path(__file__).resolve().parents[2]
    / "02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.ipynb"
)


@unittest.skipIf(torch is None, "requires CPU PyTorch for the training calculation")
class Llama3TrainingAlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Load source functions without running exercises or the demo loop."""
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        names = {"build_toy_batch", "train_one_step"}
        definitions = []
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            tree = ast.parse("".join(cell["source"]))
            definitions.extend(
                node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name in names
            )
        if len(definitions) != len(names) or {node.name for node in definitions} != names:
            raise AssertionError("Expected one definition for each LLaMA3 training function")
        cls.training = {"torch": torch, "nn": nn, "F": F}
        exec(
            compile(ast.Module(body=definitions, type_ignores=[]), str(NOTEBOOK), "exec"),
            cls.training,
        )

    def setUp(self):
        self.input_ids = torch.tensor([[1, 2, 3, 4], [7, 6, 5, 4]], device="cpu")
        with patch.object(torch, "randint", return_value=self.input_ids.clone()):
            self.batch = self.training["build_toy_batch"](
                batch_size=2, seq_len=4, vocab_size=8, device=torch.device("cpu")
            )

    def test_toy_batch_keeps_labels_unshifted(self):
        input_ids, labels = self.batch
        torch.testing.assert_close(input_ids, self.input_ids, atol=0, rtol=0)
        torch.testing.assert_close(labels, self.input_ids, atol=0, rtol=0)

    def test_train_step_uses_next_token_targets_and_matching_logits(self):
        class PerfectNextTokenModel(nn.Module):
            def __init__(self):
                super().__init__()
                logits = torch.full((2, 4, 8), -20.0, device="cpu")
                for batch_index, targets in enumerate(((2, 3, 4), (6, 5, 4))):
                    for position, target in enumerate(targets):
                        logits[batch_index, position, target] = 20.0
                self.logits = nn.Parameter(logits)

            def forward(self, input_ids):
                return self.logits

        model = PerfectNextTokenModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0)
        with patch.object(F, "cross_entropy", wraps=F.cross_entropy) as cross_entropy:
            loss, _ = self.training["train_one_step"](model, self.batch, optimizer)

        cross_entropy.assert_called_once()
        targets = cross_entropy.call_args.args[1]
        expected_targets = torch.tensor([2, 3, 4, 6, 5, 4])
        torch.testing.assert_close(targets, expected_targets, atol=0, rtol=0)
        self.assertLess(loss.detach().item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
