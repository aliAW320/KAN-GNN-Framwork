# Experiment report

## Completion

Candidates: 1536; eligible: 1488; datasets: 13; seeds: [0, 1, 2, 3, 4].

| Status | Model/dataset combinations |
|---|---:|
| excluded_no_kan | 624 |
| pending | 19344 |

Pending rows are not measured results. Excluded rows were never trained.

The sweep uses validation scores. The fixed test set stays withheld until confirmation locks a validation-selected architecture.

## Results and paper context

All configurations, including pending/excluded ones: `all_models_datasets.csv`.
Paper-model joins: `paper_comparisons.csv`; reference values are published means/stds, not local runs.
The local dense atom features, graph edges, split IDs, budgets and target/unit aggregation are not established as identical to the paper. Deltas are contextual and do not prove reproduction or superiority. MUV has no comparable full-supervised result in the paper's tables 2/3.

## Completed rows

| Dataset | Model | Validation score | Test score | Seeds completed |
|---|---|---:|---:|---:|
