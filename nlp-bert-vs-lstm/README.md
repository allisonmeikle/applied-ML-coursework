# LSTM vs. Fine-Tuned BERT for Scientific Text Classification

## Overview

This project compares a Long Short-Term Memory (LSTM) network trained from scratch with a fine-tuned BERT model on the WOS-11967 dataset of scientific abstracts. The goal is to understand how preprocessing, embedding initialization and sequence length affect a recurrent model, and to contrast that with a pretrained transformer. It also looks inside BERT to see which words drive its predictions, including when it gets them wrong.

## Dataset

WOS-11967 (Web of Science) contains 11,967 scientific abstracts with two hierarchical labels: a parent category (7 classes) and a child subfield (34 classes). Both label sets are reasonably balanced, so the models are not biased toward any one category.

- **LSTM preprocessing:** lowercasing, removal of non-alphanumeric characters (except hyphens), and a vocabulary built with a minimum word frequency of three. The embedding layer is initialized with pretrained fastText vectors.
- **BERT preprocessing:** the `bert-base-uncased` WordPiece tokenizer, `[CLS]` and `[SEP]` tokens, padding or truncation to 512 tokens, and attention masks.

## Methods

- **LSTM:** an LSTM classifier in PyTorch with a hidden size of 64, trained for three epochs.
- **BERT:** the pretrained `bert-base-uncased` model from HuggingFace Transformers, fine-tuned with a classification head on each label set.

## Experiments and Results

**BERT fine-tuning.** I swept learning rate and number of epochs. The best configuration was a learning rate of 2e-5 for two epochs, giving **94.1% accuracy on the 7-class labels and 86.4% on the 34-class labels**. BERT's performance was relatively insensitive to these hyperparameters, and it clearly outperformed the LSTM on both label sets.

**Embedding initialization.** I compared five LSTM configurations: random embeddings, fastText `crawl_word` and `crawl_subword`, and WikiNews `wiki_word` and `wiki_subword`. Pretrained embeddings converged faster and reached lower training loss than random initialization, with fastText `crawl_word` performing best. This lines up with vocabulary coverage: the crawl vectors cover about 88% of the dataset's vocabulary, against about 84% for WikiNews.

**Sequence length.** I trained LSTMs with maximum lengths of 100, 128, 256 and 512 tokens. Accuracy fell as sequences got longer while training time rose sharply, which illustrates how recurrent models struggle to carry information across long inputs.

**Attention analysis.** I extracted the attention weights from a single BERT layer and head (layer 8, head 3), focusing on how the `[CLS]` token attends to each input token, and visualized them as heatmaps.

- In correctly classified abstracts, attention concentrated on domain-specific words. A psychology abstract, for example, drew attention to "language", "identity" and "social".
- In misclassified abstracts, attention was more diffuse and landed on ambiguous words. A medical science abstract was labeled Psychology after BERT over-weighted "fear" and "pain".

## Key Takeaways

- Pretraining and attention give transformers a large advantage over a from-scratch LSTM on long, information-dense scientific text.
- LSTM quality depends heavily on embedding quality and degrades with input length.
- Attention heatmaps are a useful, if partial, way to debug a model: they show what it relied on and why it failed.

## My Contributions

- Implemented and fine-tuned the BERT classifier.
- Implemented the LSTM model.
- Wrote the data pipeline code for the first task and started the code for the LSTM and BERT comparison experiments.
