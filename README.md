# Neural network potentials for molecular energy prediction

I trained per-element neural networks on atomic environment vectors from the [ANI-1 dataset](https://github.com/isayev/ANI1_dataset) to predict molecular potential energies. The final model reaches about 1.2 to 1.4 kcal/mol test MAE across 5-fold cross-validation and repeated runs. The original ANI-1 paper reports 1.3 kcal/mol RMSE.

Course final project for Machine Learning for Molecular Synthesis at UC Berkeley. The full write-up is in [Final Report.pdf](Final%20Report.pdf).

## What I tried

- Baseline: one hidden layer per element, built with TorchANI and PyTorch.
- L2 regularization sweep (1e-6, 1e-7, 1e-8). 1e-7 gave the smoothest loss curve and the best MAE.
- Dropout and deeper networks. They didn't beat the regularized single-layer model and took longer to train.
- 5-fold cross-validation with shuffled batches, plus repeated runs with input normalization. Normalization lowered the MAE.

## Results

| Model | Test MAE (kcal/mol) |
| --- | --- |
| Baseline | fill in from notebook |
| L2 = 1e-7 | 1.43 |
| L2 = 1e-7 + normalization, 5-fold CV | about 1.2 |

## Run it

Open `final-proj-notebook.ipynb`. It needs `torch`, `torchani`, `numpy` and `matplotlib`, and the ANI-1 data downloaded as described in the notebook.
