"""Exercise the full inference pipeline in CI without competition checkpoints."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from medical_question_classifier import Classifier
from medical_question_classifier.classifier import LABELS, MODELS


class OfflineInferenceTests(unittest.TestCase):
    def test_three_local_checkpoints(self):
        import torch
        from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

        with TemporaryDirectory() as folder:
            root = Path(folder)
            vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "عين"]
            config = BertConfig(vocab_size=len(vocab), hidden_size=8, num_hidden_layers=1,
                                num_attention_heads=2, intermediate_size=16, num_labels=len(LABELS))
            tokenizer = BertTokenizer(vocab={word: i for i, word in enumerate(vocab)})
            for spec, index in zip(MODELS, (0, 7, 7)):
                local = root / spec.tag
                config.save_pretrained(local)
                tokenizer.save_pretrained(local)
                (local / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
                (local / "special_tokens_map.json").write_text(
                    json.dumps(tokenizer.special_tokens_map), encoding="utf-8")
                model = BertForSequenceClassification(config)
                with torch.no_grad():
                    model.classifier.weight.zero_()
                    model.classifier.bias.zero_()
                    model.classifier.bias[index] = 5
                torch.save(model.state_dict(), root / f"{spec.tag}_best.pt")
            classifier = Classifier(root)
            result = classifier.predict("عين")
            self.assertEqual(result.top.category_id, 7)
            self.assertEqual(result.scores[1].category_id, 0)
            self.assertAlmostEqual(sum(s.probability for s in result.scores), 1, places=5)
            self.assertEqual(classifier.predict("عين"), result)
