
# Quantum Optimization for Black Hole Mass Estimation via QCardEst/QCardCorr

This project investigates a hybrid quantum–classical regression approach for estimating supermassive black hole masses from reverberation mapping data.The method follows the QCardCorr framework, where a Variational Quantum Circuit (VQC) learns a correction to a classical regression model.

The work combines:
* classical regression efficiency
* quantum circuit nonlinearity
to model complex astrophysical relationships.

Dataset

* Source: AGN Black Hole Mass Database (Newly provided) 
* Cleaned and processed into:

data/QC_BHdata_AGN_clean.csv

Final features used:

* tau_cent_days
* sigma_line_kms

Target:

* log_MBH

Final dataset size: 65 objects

### Repository Structure

```pgsql
QC_Final_Project/
│
├── data/
│   ├── QC_BHdata_AGN.csv
│   └── QC_BHdata_AGN_clean.csv
│
├── src/
│   ├── clean_dataset.py
│   ├── data.py
│   ├── baseline.py
│   ├── correction.py
│   ├── vqc_model.py
│   ├── run_baseline.py
│   ├── run_qcardcorr.py
│   ├── run_qcardcorr_ablation.py
│   ├── run_qcardcorr_architectures.py
│   ├── plot_baseline.py
│   └── plot_qcardcorr.py
│
├── results/
│   ├── baseline_metrics.json
│   ├── qcardcorr_metrics.json
│   ├── qcardcorr_arch_grid.json
│   └── plots
│
├── requirements.txt
└── README.md

```

### Installation


1️⃣ Clone the repository
```bash
git clone https://github.com/abiyayele/QC_Final_Project.git
cd QC_Final_Project
```
2️⃣ Create virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```
3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```
### Running Experiments

```bash
*Clean dataset*
python src/clean_dataset.py

*Classical baseline*
python src/run_baseline.py
python src/plot_baseline.py

*Main QCardCorr model*
python src/run_qcardcorr.py
python src/plot_qcardcorr.py

*Architecture comparison*
python src/run_qcardcorr_architectures.py

*Circuit depth analysis*
python src/run_qcardcorr_ablation.py
```


### Tools and Environment

Programming Language

* Python 3.10+

Quantum Framework

* Qiskit
* Qiskit Machine Learning
* Qiskit Algorithms (COBYLA optimizer)

All quantum experiments were executed using local simulators.

Classical ML & Data

* NumPy
* Pandas
* scikit-learn
* Matplotlib

Development Environment

* VS Code
* macOS Tahoe 26.2
* MacBook Pro (2023)
    * Apple M2 Max
    * 12-core CPU
    * 30-core GPU
    * 32 GB unified memory

### Key Results (Summary)

* Classical baseline achieves strong performance (R² ≈ 0.89).
* Quantum correction slightly improves validation performance.
* Additive correction architectures outperform multiplicative ones.
* Deeper circuits improve validation accuracy but show diminishing returns on test data.
* Results are consistent with expectations for small-N quantum ML experiments.

### References

* Bentz, M. C., & Katz, S. (2015)The AGN Black Hole Mass DatabasePASP, 127, 67  https://ui.adsabs.harvard.edu/abs/2015PASP..127...67B
* Winker, T., Groppe, J., & Groppe, S. (2025)QCardEst/QCardCorr: Quantum Cardinality Estimation and CorrectionarXiv:2509.08817
* Schuld, M., & Killoran, N. (2019)Quantum Machine Learning in Feature Hilbert SpacesPhys. Rev. Lett. 122, 040504
* Havlíček, V. et al. (2019)Supervised Learning with Quantum-Enhanced Feature SpacesNature 567, 209–212
* https://github.com/TobiasWinker/QCardEst
