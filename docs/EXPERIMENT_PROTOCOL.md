# Evaluation protocol

Four conditions share a SciBERT encoder: text only, CCRO concatenation, gated
CCRO, and architecture-matched gated lexical cues. The eight class definitions
and fixed same-polarity feature propagation are in `resources/ccro/` and `src/`.

Seeds 42 and 123 each use five outer folds. Each outer seed/fold performs six
inner-validation-only pilot trainings: two architectures by three losses.
The mean validation macro-F1 selects a loss shared by all four conditions.
Each condition selects its epoch on inner validation, reinitializes, refits on
the complete outer-training partition, and evaluates its outer test once.
The full protocol comprises 60 pilot trainings and 40 primary model-fold runs.

Citing-paper identifiers and canonical citation text define connected split
components. Labels are never inferred from dictionary matches or sentiment.
Lexical cues, priors and class weights are fitted on the relevant training data.
The reporting code validates protocol identities and reproduces saved metrics.
The three planned contrasts use the resampled dependence correction and Holm
adjustment; post hoc measurement diagnostics remain exploratory.

All 611 dictionary provenance rows currently have incomplete historical fields.
Fixed computational inputs do not establish independent resource construction
or annotation reliability. The supplied labels and dictionary require their own
provenance evidence. Source/configuration edits during a run change its identity;
use a new output root instead of overwriting a completed experiment.
