# Trainable quantum kernels on Make Moons

| Implementation | View on GitHub | Run in Colab |
|---|---|---|
| 01 · NumPy amplitudes | [Notebook](01_numpy_implementation.ipynb) | [Open NumPy](https://colab.research.google.com/github/qubit-whisperer/Trainable-Quantum-Kernel-SVM/blob/main/01_numpy_implementation.ipynb) |
| 02 · Qiskit circuit and QSVC | [Notebook](02_qiskit_implementation.ipynb) | [Open Qiskit](https://colab.research.google.com/github/qubit-whisperer/Trainable-Quantum-Kernel-SVM/blob/main/02_qiskit_implementation.ipynb) |

![Two parameterized Y rotations followed by a controlled phase](circuit.png)

Both notebooks run independently on a CPU. Notebook 02 uses Qiskit Statevector for training, SciPy for parameter optimization and Qiskit Machine Learning for the final fidelity kernels and QSVC predictions. It writes [Qiskit results](qiskit_results.csv) and the circuit diagram. Each kernel is checked against NumPy at the same weights.

Does learning three circuit parameters help an SVM separate two noisy crescents? With four-fold hinge-loss tuning, the classifier made 59 fewer mistakes than the fixed circuit on 1,000 test points.

[Read the report](report.pdf) · [LaTeX source](report.tex) · [Fitted parameters](results.csv)

| Kernel | Test accuracy | Errors |
|---|---:|---:|
| Fixed fidelity | 90.1% | 99 |
| Alignment-trained fidelity | 86.9% | 131 |
| Hinge-trained fidelity | 96.0% | 40 |
| Default RBF | 95.7% | 43 |

![Four decision boundaries with incorrect test predictions circled](boundaries.png)

## Reproduce the experiment

Use Python 3.12 in a fresh virtual environment. Run from the repository root.

```sh
python -m pip install -r requirements.txt
python -m pip install jupyterlab
jupyter lab 02_qiskit_implementation.ipynb
```

Select **Run All Cells** in either notebook. The NumPy notebook regenerates results.csv and boundaries.png. Run `pdflatex report.tex` with TeX Live to rebuild the PDF. Update the written results if you change the experiment.

## How the NumPy reference works

1. `states` computes four complex amplitudes per point with NumPy. Two rotations encode the coordinates. A controlled phase encodes their product.
2. `kernel` squares the magnitude of each pairwise state overlap. Test points are compared only with training points.
3. `train` optimizes either label alignment or validation hinge loss. The latter rewards correct predictions with a sufficiently large margin.
4. `run` refits each SVM on the full training sample before scoring the independent test sample.

The three-point lead over default RBF is too small to establish a reliable improvement from this run. A useful follow-up is to tune RBF on the same folds and repeat across seeds. This is an exact classical simulation of two qubits.
