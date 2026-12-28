# Model and data notices

The three checkpoints adapt the following pretrained models for ten-class
Arabic medical question classification. The tokenizer assets come from their
respective repositories. The original training and evaluation datasets are
excluded from the application archive.

- [AraBERT v0.2](https://huggingface.co/aubmindlab/bert-base-arabertv02).
  AraBERT copyright 2020 American University of Beirut. The AraBERT modifications
  are subject to the same [AraBERT terms](licenses/AraBERT.txt).
  Wissam Antoun, Fady Baly and Hazem Hajj, *AraBERT: Transformer-based Model for
  Arabic Language Understanding*, 2020.
- [CAMeLBERT-Mix](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-mix).
  CAMeL Lab, [Apache License 2.0](licenses/Apache-2.0.txt). The weights were
  modified by fine-tuning and adding a classification head.
- [MARBERTv2](https://huggingface.co/UBC-NLP/MARBERTv2).
  UBC Deep Learning & NLP Lab. A redistribution license for the weights has
  not been verified.
- [Competition rules](https://www.kaggle.com/competitions/arabic-medical-question-classification-fite-nlp-2026/rules).
  Confirm the terms governing publication of trained models before public distribution.

The application installer obtains Python dependencies separately. Their
respective licenses apply. This archive is for local evaluation pending
confirmation of the outstanding redistribution terms.
