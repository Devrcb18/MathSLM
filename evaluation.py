import os
import time
import logging
from pathlib import Path
import re
import gc
import json
import torch
import mlflow
import dagshub
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from huggingface_hub import login, whoami
# ----------------config---------------------\
with open("./config/config.json", "r") as f:
    params = json.load(f)
BASE_MODEL_NAME = params["model_name"]
MODEL_DIR = Path("./models")
RESULT_DIR = Path("./evaluation_results")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_NEW_TOKENS = 256
BATCH_SIZE = 128 if DEVICE == "cuda" else 4
RESULT_DIR.mkdir(parents=True, exist_ok=True)
log_dir = 'logs'
os.makedirs(log_dir, exist_ok=True)
logger = logging.getLogger("MathSLM_Evaluation")
logger.setLevel('DEBUG')
console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')
log_file_path = os.path.join(log_dir, 'MAthSLM_SLM.log')
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG')
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)
logger.addHandler(console_handler)
logger.addHandler(file_handler)

hf_token = os.getenv("hf_token")
if hf_token:
    login(token=hf_token)
    logger.info("Hugging Face login successful")
logger.info("Running on device: %s", DEVICE)

# ----------------extraction from the response ----------------
def extract_answer(text):
    if "####" in text:
        text = text.split("####")[-1]
    matches = re.findall(r"-?\d[\d,]*(?:\.\d+)?",text)
    return matches[-1] if matches else None

def normalize_answer(answer):
    if answer is None:
        return None
    answer = str(answer).strip()
    answer = answer.replace(",", "")
    answer = answer.replace("$", "")
    answer = answer.rstrip(".")
    try:
        number = float(answer)
        if number.is_integer():
            return str(int(number))
        return str(number)
    except ValueError:
        return answer.lower()
# ---------------- test data----------------
test_dataset = load_dataset("openai/gsm8k","main",split="test")
logger.info("GSM8K test samples: %d",len(test_dataset))
# ---------------- Dagshub and MLflow experiments ----------------
dagshub.init(repo_owner="Devrcb18",repo_name="MathSLM",mlflow=True)
mlflow.set_experiment("MathSLM_Evaluation")
logger.info( "MLflow Tracking URI: %s", mlflow.get_tracking_uri())
# ---------------- Mode evaluation--------------------.-/
adapter_dirs = sorted([p for p in MODEL_DIR.iterdir()
    if p.is_dir() and (p / "adapter_config.json").exists()
])
if not adapter_dirs:
    raise RuntimeError("No PEFT adapter directories found in models/")
model_variations = [("base_model", None)] + [(p.name, p) for p in adapter_dirs]
for variation, model_dir in model_variations:
    logger.info("Starting evaluation: %s",variation)
    model = None
    base_model = None
    tokenizer = None
    try: 
        if model_dir is None:
            model_path = BASE_MODEL_NAME
            tokenizer_path = BASE_MODEL_NAME
        else:
            model_path = str(model_dir)
            if (model_dir / "tokenizer_config.json").exists():
                tokenizer_path = model_path
            else:
                tokenizer_path = BASE_MODEL_NAME
        with mlflow.start_run(run_name=f"Eval_{variation}"):
            mlflow.log_params({
                "variation": variation,
                "base_model": BASE_MODEL_NAME,
                "model_type": "adapter" if model_dir is not None else "base",
                "tokenizer_source": tokenizer_path,
                "dataset": "openai/gsm8k",
                "split": "test",
                "max_new_tokens": MAX_NEW_TOKENS,
                "batch_size": BATCH_SIZE,
                "device": DEVICE,
                "number_of_variations": len(model_variations)
            })
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=(tokenizer_path != BASE_MODEL_NAME))
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = "left"
            base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_NAME,
                dtype=(
                    torch.float16
                    if DEVICE == "cuda"
                    else torch.float32
                ),
                attn_implementation="sdpa",
                device_map="auto" if DEVICE == "cuda" else None
            )
            if model_dir is None:
                model = base_model
                logger.info("base model loaded: %s", variation)
            else:
                model = PeftModel.from_pretrained(base_model,model_path)
                logger.info("adapter loaded: %s", variation)
            model.eval()
            logger.info("Model ready for inference: %s", variation)
            model.config.use_cache = True
            input_device = (model.get_input_embeddings().weight.device)
            correct = 0
            total = 0
            total_time = 0.0
            if DEVICE == "cuda":
                torch.cuda.reset_peak_memory_stats()
            eos_token_ids = {tokenizer.eos_token_id}
            generation_eos = getattr(base_model.generation_config, "eos_token_id", None)
            if isinstance(generation_eos, (list, tuple, set)):
                eos_token_ids.update(generation_eos)
            elif generation_eos is not None:
                eos_token_ids.add(generation_eos)
            eos_token_ids.discard(None)
            for batch_start in range(0, len(test_dataset), BATCH_SIZE):
                batch = test_dataset[batch_start:batch_start + BATCH_SIZE]
                prompts = [
                    "Solve the following mathematical problem. "
                    "Show your reasoning and give the final answer "
                    "after ####.\n\n"
                    f"Question: {question}\n"
                    "Answer:"
                    for question in batch["question"]
                ]
                inputs = tokenizer(prompts,return_tensors="pt",padding=True).to(input_device)
                if DEVICE == "cuda":
                    torch.cuda.synchronize()
                start_time = time.perf_counter()
                with torch.inference_mode():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=sorted(eos_token_ids),
                        use_cache=True
                    )
                if DEVICE == "cuda":
                    torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start_time)
                total_time += elapsed
                generated_texts = tokenizer.batch_decode(
                    outputs[:,inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )
                for expected_raw, generated in zip(batch["answer"], generated_texts):
                    expected = extract_answer(expected_raw)
                    predicted = extract_answer(generated)
                    is_correct = (normalize_answer(predicted) == normalize_answer(expected))
                    correct += int(is_correct)
                    total += 1
                logger.info("%s: %d/%d evaluated (batch %.2fs)",variation,total,len(test_dataset),elapsed)
            accuracy = (correct/total)*100 if total else 0
            avg_time = (total_time/total) if total else 0
            metrics = {
                "gsm8k_exact_match_accuracy": accuracy,
                "correct_predictions": float(correct),
                "total_predictions": float(total),
                "average_inference_time_seconds": avg_time,
                "total_inference_time_seconds": total_time
            }
            if DEVICE == "cuda":
                peak_memory = (torch.cuda.max_memory_allocated()/(1024** 3))
                metrics["peak_gpu_memory_gb"] = peak_memory
            mlflow.log_metrics(metrics)
            result = {
                "model": variation,
                "base_model": BASE_MODEL_NAME,
                "dataset": "GSM8K",
                "accuracy": accuracy,
                "correct": correct,
                "total": total,
                "average_inference_time": avg_time,
                "total_inference_time": total_time
            }
            if DEVICE == "cuda":
                result["peak_gpu_memory_gb"] = peak_memory
            result_path = (
                RESULT_DIR / f"{variation}_results.json"
            )
            with open(result_path, "w") as f:
                json.dump(result, f, indent=4)
            mlflow.log_artifact(str(result_path))
            logger.info( "%s | Accuracy: %.2f%% | Latency: %.4fs",variation,accuracy,avg_time)
    except Exception:
        logger.exception("Evaluation failed for %s",variation)
    finally:
        del model
        del base_model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
logger.info(" all model evaluations completed.")
