# External data

The annotated dataset is not part of this code repository. The default input is
`data/raw/citation_consensus.csv`, with these required columns:

```text
Source_Paper,Target_Paper,Sentiment,Citation_Text,CCRO_Class
```

`CCRO_Class` must be one of Incorporate, Extend, Based on, Negate, Criticize,
Contrast, Compare, or Discuss. Sentiment is retained as source metadata and is
excluded from model inputs and target construction. Preparation preserves the
supplied intent labels, removes only complete duplicate source records, and
keeps repeated citation text grouped during evaluation.

`prepare-data` writes the processed dataset and its manifest under `data/processed/`;
`make-splits` writes grouped partitions under `data/splits/`. These are generated
inputs/outputs and are ignored by Git. Exact reproduction of the study also
requires its original annotated source, split identities, and recorded artifacts.
