# Experiment review record

Reviewed against the official PDF's method correctness, justification, comparison, evaluation and error-analysis requirements. This is implementation/artifact review, not an independent teammate review or a guarantee of marks.

| Check | Evidence | Result and limits |
|---|---|---|
| Input completeness/order | Input validation; features, IDs, folds and Ridge OOF | Passed |
| Outer/inner duplicate boundaries | Fixed folds and inner_assignments.csv; verifier | Passed |
| Training-only preprocessing | Each checkpoint's scaler count/mean and target mean/SD recalculated from training data | Passed |
| Selection without outer labels | Inner curves, best scores and median epochs independently recalculated; no validation scoring during outer refits | Passed |
| Configuration/seeds | Initial protocol/config and explicit amendment; all three seeds reported | Passed; amendment followed observation of initial outer scores |
| Original-unit evaluation/fairness | Shared features/folds; OOF/fold scores recalculated | Passed; tuning budgets differ |
| Real finite predictions/results | Summary, OOF and 15 restored checkpoints | Passed; lack of improvement reported |
| Actual reproduction | Four original protocol tests; 15 checkpoint predictions; fold-zero primary-seed refit | Passed; expanded-grid rerun also reproduces all three OOF vectors, but is not a second identical-protocol run |
| Original artifact protection | Run-time source hashes and original numerical artifacts | Passed; later translations preserve exact historical sources separately |
| Resource/test boundaries | Randomly initialized MLP reads only training features/labels | Passed for this experiment; original weight provenance is not independently established |
| Stability | Three seeds with fixed selected configurations | Completed; excludes changed folds/full retuning |
| Error analysis | Price-band/paired statistics and deterministically ranked validation images | Completed; no dataset-wide image-condition annotation |
| Reproduction files | README, dependencies, input/code/model hashes and logs | Completed; feature/model files shared separately |
| Conclusion scope | Interior alpha after expansion; epoch-transfer, search-budget, development and bootstrap limitations | Supports Ridge over these tested MLP configurations only |

Saved numerical/model checks are in results/resnet_mlp/run_20261008_regularization_check/verification.json; initial checks are retained. English-document/provenance checks are saved separately rather than replacing historical logs. Six tests now pass: the four original protocol tests plus editable-document and corrupted-snapshot tests; no experiment models were retrained for this revision. Current source text may evolve; exact historical snapshots must still match the recorded hashes.

Yijie's independent review of the 18 duplicate pairs remains outstanding. AI use is authorized by the user's confirmation and recorded in the protocol. LMS updates/full competition rules were not supplied. No competition rules were accepted and no course submission was made on the members' behalf.

Final IEEE page compliance, full-data fitting, test predictions, Kaggle/Canvas and individual assessments are separate unfinished deliverables. No evidence establishes unpublished requirements. This file is a supporting audit note, not an additional official submission requirement.
