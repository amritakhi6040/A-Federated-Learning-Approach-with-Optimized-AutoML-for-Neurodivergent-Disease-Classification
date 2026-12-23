# A Federated Learning Approach with Optimized AutoML for Neurodivergent Disease Classification

<p align="center">
  <strong>Privacy-conscious AI · Automated Model Optimization · Distributed Learning</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Federated%20Learning-Flower-orange" />
  <img src="https://img.shields.io/badge/AutoML-Model%20Selection-blueviolet" />
  <img src="https://img.shields.io/badge/Optimization-Optuna-6B46C1" />
  <img src="https://img.shields.io/badge/Research-Healthcare%20AI-2E8B57" />
</p>

## 1. Overview

Can multiple healthcare datasets contribute to a shared machine learning model without directly exchanging their sensitive data?

This project explores that question by integrating **Automated Machine Learning (AutoML), Optuna-based hyperparameter optimization, and Federated Learning (FL)** into a unified classification framework.

The proposed approach uses three independent datasets representing Alzheimer's disease, Parkinson's disease, and Amyotrophic Lateral Sclerosis (ALS). Each dataset acts as a federated client, contributing to collaborative model training through a centralized server while keeping its raw data local.

The goal is to investigate how automated model development and distributed learning can work together to support privacy-conscious healthcare AI.

## 2. Research Motivation

Traditional machine learning often relies on centralizing datasets for model development. However, healthcare data can be sensitive, making direct data sharing difficult.

Additionally, selecting appropriate algorithms, engineering features, and tuning hyperparameters can require considerable manual effort.

This project addresses these challenges through three integrated approaches:

- **Federated Learning:** Enables collaborative training across distributed datasets without directly exchanging raw data.
- **Automated Machine Learning:** Automates preprocessing, feature selection, model selection, and evaluation.
- **Optuna Optimization:** Fine-tunes model hyperparameters using the Tree-structured Parzen Estimator (TPE).

## 3. System Architecture

The framework follows a server–client architecture with three participating clients.

```mermaid
flowchart TD
    A["Three Independent Datasets"] --> B["Local Data Preparation"]
    B --> C["AutoML Model Selection"]
    C --> D["Optuna Hyperparameter Optimization"]
    D --> E["Three Federated Clients"]
    E --> F["Flower FL Server"]
    F --> G["FedAvg Aggregation"]
    G --> H["Updated Global Model"]
    H --> I["Model Evaluation"]
```


**Workflow:**

1. Prepare and preprocess each dataset independently.
2. Use AutoML to evaluate candidate classification algorithms.
3. Optimize selected model hyperparameters using Optuna.
4. Train models locally at the three federated clients.
5. Send model updates to the Flower server.
6. Apply Federated Averaging (FedAvg) to aggregate the updates.
7. Evaluate the resulting global model.

## 4. Datasets

The research considers three neurological disease classification tasks.

| Dataset | Features | Classification task |
|---|---|---|
| Alzheimer's | Demographic, clinical and cognitive features | Alzheimer's / Non-Alzheimer's |
| Parkinson's | Voice and speech characteristics | Parkinson's / Healthy |
| ALS | Voice-quality characteristics | ALS / Healthy |

**Dataset sources:**

- [Alzheimer's Disease Dataset – Kaggle](https://www.kaggle.com/dsv/8668279)
- [Parkinson's Dataset – UCI Repository](https://archive.ics.uci.edu/dataset/174/parkinsons)
- ALS voice dataset: smartphone-recorded vowel samples, as described in the research paper. The original dataset source needs to be added.

## 5. Methodology

### A. Automated Machine Learning (AutoML)

AutoML automates important stages of model development, including preprocessing, feature selection, algorithm selection, training and evaluation.

The following classification algorithms were explored:

- Logistic Regression (LR)
- Random Forest (RF)
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Naive Bayes (NB)
- Extreme Gradient Boosting (XGBoost)

### B. Optuna Hyperparameter Optimization

After model selection, Optuna was used to perform further hyperparameter optimization.

The framework uses the **Tree-structured Parzen Estimator (TPE)** approach to explore candidate hyperparameter configurations and identify suitable model settings.

Optimization was evaluated using local validation performance.

### C. Federated Learning

The federated architecture was implemented using **Flower (FLwr)**.

Three clients were configured:

- Client 1: Alzheimer's dataset
- Client 2: Parkinson's dataset
- Client 3: ALS dataset

Each client trains using its local dataset and shares model parameters with the central server rather than transferring raw records.

### D. Federated Averaging (FedAvg)

The server aggregates local model updates using Federated Averaging.

The global model update follows:

\[
w_{t+1}=\sum_{k=1}^{K}\frac{n_k}{n}w_k^t
\]

Where:

- \(w_k^t\): Local model parameters of client \(k\).
- \(n_k\): Number of training samples at client \(k\).
- \(n\): Total training samples.
- \(K\): Number of participating clients.

The updated global model is then made available to participating clients.

## 6. Technology Stack

| Category | Tools / Technologies |
|---|---|
| Programming | Python |
| Federated Learning | Flower (FLwr) |
| AutoML | Automated Machine Learning |
| Hyperparameter Optimization | Optuna, TPE |
| Classification | XGBoost, SVM, RF, KNN, LR, NB |
| Optimization Strategy | Bayesian sampling |
| Federated Aggregation | FedAvg |

## 7. Experimental Results

### AutoML: Balanced Accuracy

| Dataset | Traditional ML | Proposed AutoML |
|---|---:|---:|
| ALS | 91.67% | 91.67% |
| Parkinson's | 88.28% | 89.83% |
| Alzheimer's | 96.59% | 94.28% |

**Selected models:**

- ALS: XGBoost
- Parkinson's: KNN
- Alzheimer's: Random Forest

AutoML achieved improved balanced accuracy on Parkinson's, matched the traditional baseline on ALS, and remained below the traditional baseline on Alzheimer's.

### Federated Learning: Client-wise Accuracy

| Federated Client | Local Accuracy |
|---|---:|
| Parkinson's | 94.87% |
| Alzheimer's | 92.73% |
| ALS | 98.75% |
| Global Model (FedAvg) | 95.45% |

**Experimental configuration:**

| Parameter | Configuration |
|---|---|
| Framework | Flower (FLwr) |
| Architecture | Server–Client |
| Number of clients | 3 |
| Communication rounds | 1 |
| Aggregation | FedAvg |
| Client participation | 100% |
| Data exchange | Model parameters |

*Results are reported from the associated research paper. Client and global results represent the reported experimental configuration, not independently validated clinical performance.*

## 8. Limitations & Future Scope

The current implementation provides a foundation for exploring automated and federated machine learning. Several areas offer opportunities for further research:

- Evaluate performance across multiple communication rounds.
- Investigate heterogeneous and non-IID client data.
- Explore differential privacy and secure aggregation.
- Integrate Explainable AI techniques such as SHAP and LIME.
- Experiment with larger and more diverse datasets.
- Investigate improved model compatibility and generalization across clients.

## 9. Research Publication

**Research Title:** A Federated Learning Approach with Optimized AutoML for Neurodivergent Disease Classification

**First Author:** Amritakhi Mohapatra

This repository documents the research methodology, implementation and experimental exploration associated with the work.

## 10. Disclaimer

This project is intended for research and educational purposes. It is not a clinically validated diagnostic system and should not be used as a substitute for professional medical assessment.

---

<p align="center">
  <strong>Exploring the possibilities of intelligent, optimized and privacy-conscious machine learning.</strong>
</p>
