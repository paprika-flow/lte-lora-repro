# Attribution

This repository contains standalone reproduction code. It does not vendor the
authors' repository.

Parts of the tokenization/preprocessing and evaluation logic are adapted from:

- **LTE** — *Learning to Edit: Aligning LLMs with Knowledge Editing*
  https://github.com/YJiangcm/LTE
  License: Apache License 2.0

- **EasyEdit** — knowledge-editing evaluation toolkit
  https://github.com/zjunlp/EasyEdit
  License: MIT

The 60k alignment data are downloaded from:
https://huggingface.co/datasets/YuxinJiang/LTE_train_data

The KnowEdit test JSONs are downloaded from the authors' LTE repository at
runtime. They are not committed to this repository.

LTE paper authors:

Yuxin Jiang, Yufei Wang, Chuhan Wu, Wanjun Zhong, Xingshan Zeng, Jiahui Gao,
Liangyou Li, Xin Jiang, Lifeng Shang, Ruiming Tang, Qun Liu, and Wei Wang.
2024. *Learning to Edit: Aligning LLMs with Knowledge Editing.* ACL 2024.
