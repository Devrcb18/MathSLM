#---------------------------------Evaluation---------------------------------
import gc
import json
import os
import logging
import mlflow
import torch
import dagshub
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_DIR = "./models"

log_dir = 'logs'
os.makedirs(log_dir, exist_ok=True)
logger = logging.getLogger('Evaluation_experiment')
logger.setLevel('DEBUG')
console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')
log_file_path = os.path.join(log_dir, 'evaluation.log')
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
    return answer.replace(",", "").replace("$", "").strip()


def build_prompt(question):
    return (
        "Solve the following mathematical problem. "
        "Show your reasoning and give the final answer "
        "after ####.\n\n"
        f"Question: {question}\nAnswer:"
    )


def load_model_for_eval(model_path, base_model_name):
    """Load a saved dir: LoRA adapter (adapter_config.json) on the base
    model, or a full model if no adapter config is present."""
    device_map = "auto" if device == "cuda" else None
    dtype = torch.float16 if device == "cuda" else torch.float32
    if os.path.exists(os.path.join(model_path, "adapter_config.json")):
        base = AutoModelForCausalLM.from_pretrained(
            base_model_name, dtype=dtype, device_map=device_map
        )
        return PeftModel.from_pretrained(base, model_path)
    return AutoModelForCausalLM.from_pretrained(
        model_path, dtype=dtype, device_map=device_map
    )


try:
    dagshub.init(repo_owner="Devrcb18", repo_name="MathSLM", mlflow=True)
    mlflow.set_experiment("Finetunning SLM with different variations")
except Exception as e:
    logger.warning(f"dagshub initialization failed: {e}")

with open("./config/config.json", "r") as f:
    base_model_name = json.load(f)["model_name"]

with mlflow.start_run(run_name="Evaluation of Different variation") as run:
    mlflow.log_params({"device": device})
    test = load_dataset("openai/gsm8k", "main", split="test")
    for model_name in sorted(os.listdir(MODEL_DIR)):
        model_path = os.path.join(MODEL_DIR, model_name)
        if not os.path.isdir(model_path):
            continue
        model = None
        try:
            model = load_model_for_eval(model_path, base_model_name)
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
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
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
