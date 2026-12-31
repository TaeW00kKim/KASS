# KASS: k-Anonymity-Aware Sequential Sampling for Synthetic Tabular Data

<p align="center">
  <img src="./_Figures/fig1_toyexample.png" alt="Toy example of KASS" width="850">
</p>

This repository contains the official implementation of **KASS**, a k-anonymity-aware sequential sampling method for synthetic tabular data. KASS sequentially samples variables from empirical conditional distributions while excluding rare positive-count configurations through a restricted-set rule.

In addition to <b><u>reproducing the experimental results reported in the paper</u></b>, this repository provides a modular framework for evaluating synthetic tabular data generators. <b><u>Datasets, generative models, and evaluation metrics are organized using base-class interfaces</u></b>, making it easy to inspect the experimental details and extend the framework with new components.

Detailed instructions for adding new datasets, models, and metrics are provided in the sections below.

## Requirements

The two Conda files record the package versions used in the experiments. The `kass` environment includes packages with conflicting dependency requirements, so a fresh installation may require manual resolution.

For KASS and Python-based baselines:

```bash
conda env create -f environment_kass.yml
conda activate kass
```

For the R-based `synthpop` baseline:

```bash
conda env create -f environment_synthpop.yml
```

## Data Availability

The six UCI datasets listed below are provided under `Datasets/<name>/`. Each directory contains the preprocessed data in `<name>.csv` and the variable type definitions in `types.json`. The CSV files contain the real records before the training and test split. The preprocessing code is in each dataset's `<name>DS.py` file and the shared dataset classes.

| Directory | Source in the UCI Machine Learning Repository | Attribution |
| --- | --- | --- |
| `Adult` | [Adult](https://doi.org/10.24432/C5XW20) | B. Becker and R. Kohavi (1996) |
| `Default` | [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H) | I.-C. Yeh (2009) |
| `Shoppers` | [Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q) | C. Sakar and Y. Kastro (2018) |
| `Student` | [Predict Students' Dropout and Academic Success](https://doi.org/10.24432/C5MC89) | V. Realinho, M. Vieira Martins, J. Machado, and L. Baptista (2021) |
| `Taiwan` | [Taiwanese Bankruptcy Prediction](https://doi.org/10.24432/C5004D) | UCI Machine Learning Repository (2020) |
| `Insurance` | [Insurance Company Benchmark (COIL 2000)](https://doi.org/10.24432/C5630S) | P. van der Putten (2000), © Sentient Machine Research 2000 |

The repository’s MIT license applies to the code. UCI lists these datasets under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). For Insurance, the [provider's terms](https://liacs.leidenuniv.nl/~puttenpwhvander/tic.html) and `TicDataDescr.txt` in the UCI download also specify non-commercial research and education only. The local input `Datasets/Insurance/raw/Insurance.csv` combines the training records with the evaluation records and their corresponding targets.

**Food** is excluded from the public release. To run the Food experiments, obtain the [2023 Census on Establishments microdata from MDIS](https://doi.org/10.23333/PN.10009501.V3.2) and prepare `Datasets/Food/raw/2023_MDIS_raw.csv` as described in [FoodDS.py](./Datasets/Food/FoodDS.py) and the paper's Dataset Details appendix. To run the main experiments without Food, move the bundled `Results/` directory aside, remove `'Food'` from `SELECTED_DATASET_LIST`, and skip the `add_tabddpm_params()` cell in `main.ipynb`.

**Synthetic datasets** are excluded from the public release. Use the corresponding input data and experiment notebooks to generate them.

## Training and Evaluation

Use [main.ipynb](./main.ipynb) to train the models, generate synthetic data, and evaluate the results for the main experiments. For the additional experiments on Taiwan and Insurance, use [main_discrete_recon.ipynb](./Additional_Experiments/Appendix_B4/main_discrete_recon.ipynb) and [main_scale.ipynb](./Additional_Experiments/Appendix_B5/main_scale.ipynb), respectively.

Run each notebook from the repository root in a fresh `kass` kernel. The main notebook runs the R-based `synthpop` baseline in the `r_synthpop` environment automatically once both environments are installed.

## Results

The file [Results/total_summary.csv](./Results/total_summary.csv) summarizes the mean and standard deviation of the reported metrics across datasets and models. New runs write their summaries to `SAVE_DIR`.

The additional experiments and figure-generation scripts are in [Additional_Experiments](./Additional_Experiments/).

### Main Results

<p align="center">
  <img src="./Additional_Experiments/Metrics_Visualize/Metrics Visualization.png" alt="Main performance results" width="850">
</p>

### Effect of k and η

<p align="center">
  <img src="./Additional_Experiments/Appendix_B2/parameter_experiments.png" alt="Parameter experiments" width="850">
</p>

### Additional Quality Analysis

<p align="center">
  <img src="./Additional_Experiments/Appendix_B1/Univariate_comparison.png" alt="Univariate comparison" width="850">
</p>

<p align="center">
  <img src="./Additional_Experiments/Appendix_B1/Correlation_comparison.png" alt="Correlation comparison" width="850">
</p>

### Automatically Selected NMI Thresholds

<p align="center">
  <img src="./Additional_Experiments/Appendix_A2/nmi_plot.png" alt="NMI thresholds" width="850">
</p>

## Computing Time

The following table reports preparation or training time plus the average generation time over ten synthetic datasets, in seconds. For Synthpop, the reported value is the average synthesis time per dataset.

<div align="center">

<table>
  <thead>
    <tr>
      <th>Method</th>
      <th>Adult</th>
      <th>Default</th>
      <th>Food</th>
      <th>Shoppers</th>
      <th>Student</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>KASS (k=2, &eta;=1)</td>
      <td align="right">47.243</td>
      <td align="right">25.740</td>
      <td align="right">3.925</td>
      <td align="right">6.147</td>
      <td align="right">4.732</td>
    </tr>
    <tr>
      <td>KASS (k=5, &eta;=1)</td>
      <td align="right">48.631</td>
      <td align="right">26.008</td>
      <td align="right">4.544</td>
      <td align="right">6.350</td>
      <td align="right">4.946</td>
    </tr>
    <tr>
      <td>TabSyn</td>
      <td align="right">1976.513</td>
      <td align="right">1678.365</td>
      <td align="right">885.550</td>
      <td align="right">1075.731</td>
      <td align="right">939.757</td>
    </tr>
    <tr>
      <td>TabDDPM</td>
      <td align="right">2323.789</td>
      <td align="right">2258.167</td>
      <td align="right">1875.584</td>
      <td align="right">2191.321</td>
      <td align="right">2819.497</td>
    </tr>
    <tr>
      <td>CTGAN</td>
      <td align="right">343.663</td>
      <td align="right">289.424</td>
      <td align="right">138.432</td>
      <td align="right">101.909</td>
      <td align="right">51.362</td>
    </tr>
    <tr>
      <td>TVAE</td>
      <td align="right">137.741</td>
      <td align="right">139.190</td>
      <td align="right">65.770</td>
      <td align="right">50.035</td>
      <td align="right">25.815</td>
    </tr>
    <tr>
      <td>GReaT</td>
      <td align="right">17045.431</td>
      <td align="right">15807.051</td>
      <td align="right">4569.186</td>
      <td align="right">5416.576</td>
      <td align="right">5292.778</td>
    </tr>
    <tr>
      <td>SMOTE</td>
      <td align="right">1.405</td>
      <td align="right">0.690</td>
      <td align="right">0.177</td>
      <td align="right">0.198</td>
      <td align="right">0.138</td>
    </tr>
    <tr>
      <td>Synthpop</td>
      <td align="right">17.386</td>
      <td align="right">27.303</td>
      <td align="right">1.165</td>
      <td align="right">3.730</td>
      <td align="center">-</td>
    </tr>
  </tbody>
</table>

</div>

A dash indicates that generation did not complete.

## Extending the Framework

The codebase is structured around reusable base classes for datasets, generative models, and evaluation metrics. This design allows users to add new components while following the same experimental pipeline used in the paper.

### 1. Adding a New Dataset

Datasets are implemented by defining a dataset class that inherits from the abstract base class `BaseDataset`. Each dataset class should define the raw data construction and preprocessing steps, together with a function for checking dataset-specific constraints. The dataset-specific implementations used in the paper can be found in `./Datasets/<dataset>/`.

To add a new dataset, create a new directory under `./Datasets` with the following structure:

```text
./Datasets/
└── <dataset_folder>/
    ├── <dataset_class_file>.py
    └── <auxiliary_folder>/        # optional
        └── ...
```

The folder and file names can be chosen freely. However, each dataset folder should contain exactly one Python file. This Python file should define the dataset class, inherit from `BaseDataset`, and implement the required methods specified by `BaseDataset`, following the same interface used by the existing datasets. If the dataset requires raw files or auxiliary resources, place them inside a separate auxiliary folder within the dataset folder.

For a concrete example of this structure, see the Food dataset implementation under `./Datasets/Food/`.

For UCI datasets, common loading and preprocessing utilities are provided in `UCIDataset.py`, so dataset-specific classes only need to implement the dataset-dependent preprocessing and constraint-checking rules.

Once the new dataset class is added under `./Datasets`, `main.ipynb` automatically recognizes it and includes it in the experimental pipeline.

During execution, available datasets are processed and cached in their dataset directories. The processed CSV file and the variable type definitions in `types.json` are automatically generated when the corresponding dataset source is available.

### 2. Adding a New Model

Models are implemented by defining a model class that inherits from the abstract base class `BaseModel`. Each model class should implement the required fitting and generation methods, following the same interface used by the existing models.

To add a new model, create a new directory under `./Models` with the following structure:

```text
./Models/
└── <model_folder>/
    ├── <model_class_file>.py
    └── <auxiliary_folder>/        # optional
        └── ...
```

The folder and file names can be chosen freely. However, each model folder should contain exactly one Python file. This Python file should define the model class, inherit from `BaseModel`, and implement the required methods specified by `BaseModel`. If the model requires auxiliary files or resources, place them inside a separate auxiliary folder within the model folder.

For a concrete implementation example, see the KASS model implementation under `./Models/KASS/`.

Once the new model class is added under `./Models`, `main.ipynb` automatically recognizes it and includes it in the training, generation, and evaluation pipeline.

### 3. Adding a New Metric

Metrics are implemented by defining a metric class that inherits from the abstract base class `BaseMetric`. Each metric class should implement the required calculation method, following the same interface used by the existing metrics.

Detailed implementations of the metrics used in the paper can be found under `./Metrics`.

To add a new metric:

1. Implement a new metric class under `./Metrics` by inheriting from
`BaseMetric`.

2. Implement the required method specified by `BaseMetric`, following the same input and output format used by the existing metrics.

3. Add the corresponding metric call in `main.ipynb` at the section marked with `# Note`, where the other metrics are called.

Once the new metric call is added in `main.ipynb`, it is included in the evaluation pipeline and reflected in the experimental results.

For a concrete implementation example, see `./Metrics/Plausibility.py`.
