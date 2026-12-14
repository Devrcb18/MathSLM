# MathSLM — Mathematical Reasoning Fine-Tuning

Fine-tuning **Qwen2.5-0.5B-Instruct** on GSM8K using LoRA and QLoRA, with experiment tracking, benchmark evaluation and an interactive inference interface.

## Overview

MathSLM explores how parameter-efficient fine-tuning affects the mathematical reasoning performance of a small language model.

The project compares three fine-tuning configurations against the original base model and evaluates their accuracy, inference latency and GPU memory consumption.

## Experiments

| Configuration | LoRA Rank | Quantization |
|---|---:|---|
| Base Model | — | None |
| LoRA | 16 | None |
| QLoRA | 16 | 4-bit |
| LoRA | 32 | None |

## Tech Stack

- **Model:** Qwen2.5-0.5B-Instruct
- **Dataset:** GSM8K
- **Fine-tuning:** Hugging Face TRL, SFTTrainer
- **PEFT:** LoRA, QLoRA, PEFT
- **Experiment Tracking:** MLflow, DagsHub
- **Evaluation:** Exact Match Accuracy, Inference Latency, GPU Memory
- **Interface:** Streamlit

## Project Structure

```text
MathSLM/
├── config/
│   └── config.json
├── evaluation_results/
├── main.py
├── evaluation.py
├── app.py
├── requirements.txt
├── .env.example
└── .gitignore
```
## Demo

### Interactive Mathematical Reasoning

![MathSLM Inference Demo](assets/inference_demo.png)

### MLflow Experiment Dashboard

![Model Evaluation Dashboard](assets/mlflow_dashboard.png)

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Devrcb18/MathSLM.git
cd MathSLM
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

Create a `.env` file using `.env.example` and configure your Hugging Face and DagsHub authentication as required.

### 4. Fine-tune the model

```bash
python main.py
```

This trains the three configurations and saves the resulting PEFT adapters under `models/`.

### 5. Evaluate models

```bash
python evaluation.py
```

Evaluation results are saved as JSON files and logged to MLflow through DagsHub.

### 7. Run the inference interface

```bash
streamlit run app.py
```

Select a model, enter a mathematical problem and generate a solution.

## Experiment Tracking

Training and evaluation experiments are tracked using MLflow and DagsHub, allowing comparison of model configurations, evaluation metrics and inference performance.
### 8. Links -
- **Comparison between the experiments:** [LINK to charts](https://dagshub.com/Devrcb18/MathSLM/experiments#/compare?experiments=[%22m_19a929874517436eb5e0411100cbdcac%22,%22m_c52937f5cc944ae3b03d95b0116b8b19%22,%22m_f49d23e199b64e1fa9fec66a0206621c%22,%22m_126e08327bdd41d5aa326cca3ae785b3%22])
- **Dagshub Repository:** [Devrcb18/MathSLM](https://dagshub.com/Devrcb18/MathSLM/experiments)
