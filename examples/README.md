# Every Presk program of the repository

Every `.psk` file of the compiler's repository is under this directory,
with the files the programs read beside them (D198, plan 0.17.2 step 1).
Each directory keeps the place its programs' `import "…"` and
`stream "…"` lines rely on.

- `make check-examples` runs `presk check` on every program here but the
  diagnostics (`tests/diag/`, `tutorial/errors/`) and the parser's ASCII
  spellings (`tests/ascii/`). It takes them by wildcard, not from a list.
- The test `the_manual_quotes_the_examples`
  (`crates/presk-cli/tests/manual_quotes.rs`, D199) holds every listing of
  Presk in the manual equal to the program, part or declaration here that
  the line `<!-- psk: … -->` before it names, and the diagnostics it quotes
  (those of `tutorial/errors/` among them) equal to what `presk check`
  prints; `make manual-quotes` writes them again.
- The test `every_program_is_in_examples`
  (`crates/presk-print-math/tests/listings.rs`) fails on a `.psk` file
  outside this directory, and on a file here that this index does not name
  between backquotes, by its path from here or by a pattern with `*`.
- Paths in commands, scripts and the manual are written from the
  repository's root (`presk check examples/spec/mlp/mlp.psk`).

## `spec/`: the language's programs

The specification's example programs, the syntax's source of truth, and the
compiler's acceptance tests. They came from presk-specs' `examples/` at its
commit `68a9dc3` (2026-10-28), byte for byte; their history up to it is
there. From D198 on they change only by a merge request here paired with one
in presk-specs that states the language change. presk-specs' report prints
them from here, from the sibling checkout `../presk` or from `PRESK_DIR`
(plan 0.17.2 step 3).

- `spec/README.md`: the index of the specification's examples.
- `spec/mlp/mlp.psk`, `spec/mlp/README.md`: the multilayer perceptron.
- `spec/layernorm/layernorm.psk`, `spec/layernorm/README.md`: the layer
  norm and RMSNorm.
- `spec/minigpt/minigpt.psk`, `spec/minigpt/train_minigpt.psk`,
  `spec/minigpt/serve_minigpt.psk`, `spec/minigpt/README.md`: MiniGPT, its
  training run and its serving; `spec/minigpt/data/tokens.txt` and
  `spec/minigpt/data/tokens.psk.d` the training stream;
  `spec/minigpt/target/jetson-agx.pskt` a target description the compiler
  does not read.
- `spec/concat/concat.psk`, `spec/concat/README.md`: slices that keep their
  axis, `concat`, `min`, `max`, `clamp`.
- `spec/rope/rope.psk`, `spec/rope/README.md`: rotary position embeddings.

Read by most crates' tests (the parser's snapshots, typing, AD, lowering,
the interpreter's golden outputs in `tests/run/`, the backends, the exports,
the explain documents), by `make run-examples`, `export-examples`,
`conformance`, `train-examples`, `serve-examples`, `opt-examples`, `bench`
and `math-check`, and by `tests/plan/entries.txt`.

## `tutorial/`: the manual's tutorial chapter

`tutorial/01_linear.psk`, `tutorial/02_norm.psk`, `tutorial/03_attention.psk`,
`tutorial/04_grad.psk`, `tutorial/05_sample.psk`, `tutorial/06_tower.psk`,
`tutorial/07_train.psk`, and `tutorial/data/pairs.txt` with
`tutorial/data/pairs.psk.d`, the training pairs of its step 11. The chapter
(`crates/presk-manual/manual/tutorial.md`) quotes them and `make tutorial`
runs its commands. `tutorial/errors/bad_axis.psk`, `tutorial/errors/bad_ret.psk`,
`tutorial/errors/bad_unbound.psk`, `tutorial/errors/bad_syntax.psk` (step 2),
`tutorial/errors/bad_argmax.psk` (step 4) and `tutorial/errors/bad_rand.psk`
(step 5) are the programs whose diagnostics the chapter prints (D199). Also read by `make explain` and `explain-manual` (the
chapter `explain_loss`), `math-check`, RA4's small sweep, and the tests of
the CLI, the explain documents, the printer of the denotation and the
backends.

## `corpus/nlp/`: the corpus of an NLP course

The ladder of the course on the Code civil (D26: benchmark material, not the
specification's): `corpus/nlp/01_bigram_count.psk`,
`corpus/nlp/02_bigram_neural.psk`, `corpus/nlp/03_mlp.psk`,
`corpus/nlp/05_gpt.psk` (the course GPT), with `corpus/nlp/README.md`,
`corpus/nlp/EXPECTED.md` (what each rung must give) and
`corpus/nlp/data/prepare.py`, which fetches the text and writes the rest of
`corpus/nlp/data/` (`make corpus`); `corpus/nlp/data/civil_mots.txt` is
committed. Read by `make corpus`, `corpus-gpt`, `gpt-trained`, `precision`,
`realize`, `network-figure`, `math-check`, most scripts of `experiments/`,
and the tests of the backends, the exports, the memory count, the explain
documents and `tests/plan/entries.txt`.

Generated there and git-ignored, never committed: `corpus/nlp/data/*.md`
(the texts as fetched and mapped), `corpus/nlp/data/*.txt` (token streams,
vocabularies, pairs), `corpus/nlp/data/*.json` (the vocabulary) and
`corpus/nlp/data/*.psk.d` (the windows).

## `coverage/`: the MLPerf architectures

`coverage/bert.psk` (BERT-large), `coverage/llama.psk` (the Llama 2
decoder), `coverage/llama3.psk` (Llama 3.2 1B), `coverage/resnet20.psk`
(ResNet-20 on CIFAR-10, BatchNorm's running statistics as states, trained
by `optimizer sgd`; plan 0.19.0 step 3, its step of record by
`experiments/vision/resnet20_step.py`) and `coverage/resnet50.psk`
(ResNet-50 v1.5, MLPerf's inference model with its BatchNorm folded, on
the weights `experiments/vision/onnx_to_pskd.py` converts; plan 0.19.0
step 4, its checks by `experiments/vision/resnet50_check.py` and
`experiments/vision/cb7.sh`), `coverage/yolo11.psk` (YOLO11-L, Ultralytics'
model at scale `l`, its BatchNorm's running statistics as states, the
image's grid the constants `HN` and `WN`; plan 0.19.0 step 5, its weights
and checks by `experiments/vision/yolo11_check.py` in `.venv-yolo`) and
`coverage/whisper.psk` (Whisper Large v3, encoder and decoder, its logits
read with teacher forcing; plan 0.19.0 step 5, its weights by
`experiments/llama/hf_to_pskd.py --map whisper`, its features by
`experiments/speech/whisper_to_pskd.py`, its checks by
`experiments/speech/whisper_check.py`; its entries `Encoder.apply` and
`decode`, the decoder on given encoder states, run the two halves apart
through the exact reference, plan 0.19.0 step 7's `experiments/cb5.sh`),
`coverage/bert_squad.psk`
(BERT-large on SQuAD 1.1, bert.psk's network imported, its entries and its
fine-tuning's `training run`; plan 0.19.0 step 6, its weights by
`experiments/squad/bert_to_pskd.py`, its features by
`experiments/squad/squad_to_pskd.py`, its checks by
`experiments/squad/bert_check.py`) and `coverage/llama31.psk` (Llama 3.1 8B
Instruct, llama3.psk's architecture at 8B's configuration with its own head;
plan 0.19.0 step 6, its weights by `experiments/llama/hf_to_pskd.py --map
llama31`, its checks by `experiments/llama/llama31_check.py`; its entry
`block`, one decoder block, runs block 0 through the exact reference, plan
0.19.0 step 7's `experiments/cb5.sh`). Read by `make coverage`, `cb5`, `cb6`,
`bert`, `llama`, `llama3`, `llama3-budget`, `pytorch-decoder`, the scripts
of `experiments/` and `experiments/llama/`, and the tests of the native
backend, the parameters, the memory count, the explain documents and the C
export's serving.

## `experiments/`: the experiments' programs

The scripts that run them stay in `../experiments/`.
- `experiments/gemm.psk`, `experiments/matmul.psk`: a square product and a
  product of any shape, the layout cost model's calibration (`make
  calibrate-ra4`) and its recost (`presk refit --recost`).
- `experiments/ra4_attention.psk`: the course GPT's attention as the RA4
  sweeps measured it, frozen at plan 0.10.0 step 7b (D99; `make ra4-f1`,
  `ra4-f2`).
- `experiments/gpt_grad.psk`: the gradient of the course GPT's training loss
  as an entry (D87, `make pytorch-baseline`; T3, J′, the host profile, the
  step's plans).
- `experiments/margins.psk`: the course GPT's logits as an entry (D118; `make
  margins` and the runs on its rows).
- `experiments/widening.psk`: three pairs of small programs (D128, `make
  widening`).
- `experiments/gappa_layernorm.psk`, `experiments/gappa_dot.psk`: the layer
  norm and the contraction Gappa proves bounds on (`make gappa`, D108; `make
  gappa-dot`, D131).
- `experiments/gemm_1024.psk`: the 1024³ product `make realize` times at one
  thread and at all cores (D199; the Makefile wrote it into `out/gemm.psk`
  before).
- `experiments/delta_p_entries.psk-part`: not a program, the two entries
  `experiments/delta_p.sh` appends to a copy of the course GPT (D98, D199;
  a heredoc of the script before).

## `tests/`: the test suites' programs

- `tests/diag/*.psk`, with `tests/diag/helpers/*.psk`: one erroneous program
  per diagnostic, each with an insta snapshot of its report (the parser's,
  the types', the analyses' tests); `tests/diag/run_*.psk` and
  `tests/diag/export_c_*.psk` name in their header the commands that
  `crates/presk-cli/tests/run_diag.rs` and `export_c.rs` run.
- `tests/data/`: the data tests' token stream `tests/data/tokens.txt` and
  windows `tests/data/windows.psk.d`, a valid training program
  `tests/data/train_ok.psk`, and small programs checked against finite
  differences or bit for bit: `tests/data/closure_grad.psk`,
  `tests/data/concat_grad.psk`, `tests/data/defined.psk`,
  `tests/data/dropout_grad.psk`, `tests/data/gemm_exact.psk`,
  `tests/data/logits.psk`, `tests/data/masked_softmax.psk`,
  `tests/data/masks.psk`, `tests/data/merge_grad.psk`,
  `tests/data/overflow.psk`, `tests/data/serve_generate.psk`,
  `tests/data/split_grad.psk`, `tests/data/stack_dropout_grad.psk`,
  `tests/data/stack_grad.psk`, `tests/data/stack_keys.psk`,
  `tests/data/stack_none.psk`, `tests/data/stack_prefix_grad.psk`,
  `tests/data/terms.psk`, `tests/data/window_grad.psk` (plan 0.19.0
  step 1: `window`'s one- and two-dimensional convolutions and their
  adjoints, also in the test set of `tests/plan/entries.txt`), and
  `tests/data/assumed_facts.psk` (the same step: static assertions the
  other facts do not entail, taken as facts of their file), and
  `tests/data/pool_grad.psk` (plan 0.19.0 step 2: `max` and `min` over an
  axis, ResNet-50's and YOLO11's pools, a dilated one, YOLO's upsampling
  by `repeat` and a running max over a causal mask, with their adjoints,
  also in the test set).
- `tests/plan/`: realization plans (`tests/plan/default.json`,
  `tests/plan/attention.json`, `tests/plan/tutorial-typed.json`,
  `tests/plan/two_dots.json`, and `tests/plan/mixed-realization.json`, under
  which the C export's tests run MiniGPT, with
  `tests/plan/mixed-codes-realization.json` and
  `tests/plan/mixed-f16-realization.json`, its sites and some of its
  parameters in binary16 and `e8m15` beside `f32`, `bf16` and `f64`, since
  plan 0.18.2 step 3), the entries `make plan-check`
  and the C export's tests compare (`tests/plan/entries.txt`), and the
  programs they need: `tests/plan/minigpt_grad.psk`,
  `tests/plan/contractions.psk`, `tests/plan/epilogue.psk`,
  `tests/plan/two_dots.psk`.
- `tests/train/`: regressions for `presk train`,
  `tests/train/mlp_regression.psk`, `tests/train/dropout_reg.psk` and its
  gradient `tests/train/dropout_reg_grad.psk`, and `tests/train/bn_sgd.psk`
  (plan 0.19.0 step 3: `batch_norm` and its states, `optimizer sgd`, also
  in the test set of `tests/plan/entries.txt`), on `tests/train/reg.txt` and
  `tests/train/reg.psk.d`.
- `tests/quant/odd.psk`, `tests/quant/split.psk`: odd widths for the `int4`
  kernels, and a quantised parameter read through `split`.
- `tests/export_c/`: what the C export's tests need beyond the test set,
  `tests/export_c/fold_value.psk`, `tests/export_c/serve_untied.psk` and a
  plan of splits for MiniGPT, `tests/export_c/minigpt-splits.json`.
- `tests/ascii/mlp_ascii.psk`, `tests/ascii/symbols.psk`,
  `tests/ascii/symbols_unicode.psk`: ASCII spellings the parser must read as
  their Unicode forms (`crates/presk-syntax/tests/snapshots.rs`).
- `tests/analysis_ok_relu.psk`: a program the analyses accept
  (`crates/presk-core/tests/analysis.rs`).
- `tests/formats/`: what a nest computes in (plan 0.18.0 step 3),
  `tests/formats/tile.psk`, one product of two matrices, and
  `tests/formats/e4m3-f16-chunked.json`, a realization storing its
  operands in a saturating E4M3 and summing the product in binary16 in
  chunks of 32 terms (`crates/presk-cli/tests/formats.rs`); and quantized
  activations (step 4), `tests/formats/w8a8.psk`, one dense layer, and
  `tests/formats/w8a8.json`, a realization storing its activation and its
  result in affine formats of eight bits whose scales `presk scales`
  computes from an envelope, its weights in eight bits, and summing their
  products in a 32-bit integer (`crates/presk-cli/tests/scaled.rs`); and
  `tests/formats/systolic.psk` (step 6), the tiles of a systolic array (a
  32 × 32 × 32 product, with an addend, three along k) and the conversions
  beside it, a batch of them read from a data file, which `presk run
  --codes` prints as their formats' codes to compare with a machine's
  simulator (`crates/presk-cli/tests/formats.rs`; the comparison itself is
  kept with the machine's description, outside this tree); and
  `tests/formats/constant.psk` (plan 0.18.2 step 6), AdamW's update in
  small, whose binary16 nests read ε = 10⁻⁸, a constant binary16 does not
  hold, in `f32` instead of converted at their edge
  (`crates/presk-cli/tests/constant.rs`).
- `tests/targets/accelerator.json`: a target description of presk's own
  (plan 0.18.0 step 5), a machine whose matrix unit multiplies saturating
  E4M3 values into binary16 sums or 8-bit integer codes into a wrapping
  32-bit sum, in chunks of 32 terms, and whose vector unit computes in
  binary16, for `presk solve --target` (`crates/presk-cli/tests/target.rs`).
- `tests/guard/guard.psk`: the overflow guard (plan 0.18.2 step 4, statement
  FC6), one product whose store into binary16 overflows on an input off the
  envelope it was solved on, which every executor and the exported C refuse
  with `E7007` (`crates/presk-cli/tests/guard.rs`).
- `tests/precision/heads.psk`: a parameter per way its readers contract it
  (`crates/presk-precision/tests/menu.rs`; a string in the test before
  D199).
- `tests/precision/batch.psk`: an entry over a batch axis, calibrated with
  `--dim B=4` beside `--samples 4`, whose count of one sample's elements and
  whose held-out samples bind the batch's dimension to their own slice
  (D228, `crates/presk-cli/tests/calibrate_batch.rs`).

One test builds its program instead of reading it: `chain_source(n)` in
`crates/presk-interp/tests/run.rs` writes a chain of `n` links for each `n`
it measures the peak of, a generator rather than a program.

## `snippets/`: the documents' listings

Programs whose parts a document prints, when no other program here holds
the listing. A part is the lines between a line `-- quote: NAME` and the
next `-- end quote`, or a declaration the document names; the lines outside
it declare what it presupposes, so that each file is a program `make
check-examples` checks.

- `snippets/spec/types.psk` (the parts `shapes`, `axes`, `idx`) and
  `snippets/spec/modules.psk` (`module`, `composition`, `transformer`): the
  listings of the specification's sections 3 and 4, which presk-specs'
  report prints from here (`report/chapters/02-spec.tex`, plan 0.17.2
  step 3). A part changed changes the report: like `spec/`, they change
  only by a merge request here paired with one in presk-specs.
- `snippets/tutorial/linear_ascii.psk`: the tutorial's `Linear` in the ASCII
  spelling (step 1, the declaration `Linear`).
- `snippets/language/split_key.psk` (the declaration `block`) and
  `snippets/language/stack_key.psk` (the part `acc`): the `language`
  chapter's two keys split from one, and the key carried through
  `stack{L}`.

## Where each file was before D198

The records (the decisions before D198, the reports of `docs/`, the
envelopes' JSON, the CHANGELOG's released sections, the manual's `status`
chapter up to 0.17.1) keep the paths of their version.

| Before (v0.17.1) | Since D198 |
|---|---|
| `tests/examples/` (a copy of presk-specs' `examples/`, `make sync-examples`) | `examples/spec/` |
| `tutorial/` | `examples/tutorial/` |
| `corpus/nlp/` | `examples/corpus/nlp/` |
| `coverage/` | `examples/coverage/` |
| `experiments/*.psk` | `examples/experiments/*.psk` |
| `tests/diag/`, `tests/data/`, `tests/plan/`, `tests/train/`, `tests/quant/`, `tests/export_c/` | `examples/tests/…` under the same names |
| `tests/analysis_ok_relu.psk` | `examples/tests/analysis_ok_relu.psk` |
| `crates/presk-syntax/tests/ascii/` | `examples/tests/ascii/` |
