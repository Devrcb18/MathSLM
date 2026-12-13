#---------------------------------Evaluation---------------------------------
import os
import logging
import mlflow
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_DIR = "./models"

log_dir = 'logs'
os.makedirs(log_dir, exist_ok=True)
logger = logging.getLogger('Evaluation_experiment')
logger.setLevel('DEBUG')
console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')
log_file_path = os.path.join(log_dir, 'Finetunning_SLM.log')
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG')
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)
logger.addHandler(console_handler)
logger.addHandler(file_handler)

device = "cuda" if torch.cuda.is_available() else "cpu"


def extract_answer(text):
    """Return the answer part of a GSM8k-style string (after '####')."""
    if not text:
        return ""
    if "####" in text:
        return text.split("####")[-1].strip()
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def normalize_answer(text):
    """Normalize an answer for comparison."""
    answer = extract_answer(text)
    if len(answer) >= 2 and answer[0] in "\"'" and answer[-1] == answer[0]:
        answer = answer[1:-1]
    return answer.strip()


def build_prompt(question):
    return (
        "Solve the following mathematical problem. "
        "Show your reasoning and give the final answer "
        "after ####.\n\n"
        f"Question: {question}\nAnswer:"
    )


with mlflow.start_run(run_name="Evaluation of Different variation") as run:
    mlflow.log_params({"device": device})
    test = load_dataset("openai/gsm8k", "main", split="test")
    for model_name in sorted(os.listdir(MODEL_DIR)):
        model_path = os.path.join(MODEL_DIR, model_name)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_path, device_map="auto" if device == "cuda" else None
            )
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            logger.info(f"{model_name} evaluation")
            correct = 0
            total = 0
            for sample in test:
                question = sample["question"]
                expected = extract_answer(sample["answer"])
                prompt = build_prompt(question)

                inputs = tokenizer(prompt, return_tensors="pt").to(device)
                with torch.inference_mode():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=256,
                        do_sample=False,
                    )

                prediction = tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True,
                )
                predicted = extract_answer(prediction)

                total += 1
                if normalize_answer(predicted) == normalize_answer(expected):
                    correct += 1

            accuracy = (correct / total) * 100 if total else 0.0
            mlflow.log_metric(f"accuracy/{model_name}", accuracy)
            mlflow.log_param(f"model_{model_name}", model_path)
            logger.info(f"{model_name} accuracy: {accuracy:.2f}% ({correct}/{total})")
        except Exception as e:
            logger.error(f"Error loading model {model_path} for evaluation: {e}")
