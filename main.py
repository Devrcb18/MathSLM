import os
import gc
import json
import logging
import torch
import mlflow
from trl import SFTConfig, SFTTrainer
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import mlflow.transformers
import dagshub
from datasets import load_dataset
import huggingface_hub as hf
from huggingface_hub import login
from dotenv import load_dotenv
load_dotenv()

#-----------------------------Params and logging---------------------------------
with open("./config/config.json", "r") as f:
    params = json.load(f)
model_name = params["model_name"]
device = "cuda" if torch.cuda.is_available() else "cpu"

log_dir = 'logs'
os.makedirs(log_dir, exist_ok=True)
logger = logging.getLogger('Finetunning_SLM')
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

hf_token = os.getenv("hf_token")
if hf_token:
    login(hf_token)
    print(f" {hf.whoami().get('name')} logged in ")
logger.debug("running on device: %s", device)

#-------------------Dataset -----------------------------
def format_gsm8k(example):
    return {
        "text": (
            "Solve the following mathematical problem. "
            "Show your reasoning and give the final answer "
            "after ####.\n\n"
            f"Question: {example['question']}\n"
            f"Answer: {example['answer']}"
        )
    }

#----------------------------tokenizer---------------------------------
tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def load_fresh_model(config):
    kwargs = {
        "trust_remote_code": True,
        "device_map": "auto" if device == "cuda" else None,
    }
    if config.get("load_in_4bit"):
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["dtype"] = torch.float16 if device == "cuda" else torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.config.use_cache = False
    if config.get("load_in_4bit"):
        model = prepare_model_for_kbit_training(model)
    logger.info(f"Loaded model: {model_name} (4bit={bool(config.get('load_in_4bit'))})")
    return model

#---------------------------- dataset---------------------------------
train_dataset = load_dataset("openai/gsm8k", "main", split='train')
splits = train_dataset.train_test_split(test_size=0.05, seed=42)
train = splits["train"].map(format_gsm8k, remove_columns=splits["train"].column_names)
val = splits["test"].map(format_gsm8k, remove_columns=splits["test"].column_names)
logger.info(f"Training samples: {len(train)}")
logger.info(f"Validation samples: {len(val)}")

#----------------------------Training Args---------------------------------
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
TRAINING_CONFIGS = {
    "16 rank LoRA": {
        "r": 16,
        "alpha": 32,
        "target_modules": TARGET_MODULES,
        "lora_dropout": 0.05,
        "learning_rate": 2e-4,
        "num_epochs": 3,
        "load_in_4bit": False
    },
    "16 rank QLoRA": {
        "r": 16,
        "alpha": 32,
        "target_modules": TARGET_MODULES,
        "lora_dropout": 0.05,
        "learning_rate": 2e-4,
        "num_epochs": 3,
        "load_in_4bit": True
    },
    "32 rank LoRA": {
        "r": 32,
        "alpha": 64,
        "target_modules": TARGET_MODULES,
        "lora_dropout": 0.05,
        "learning_rate": 1e-4,
        "num_epochs": 3,
        "load_in_4bit": False
    },
}

#-----------------------------Dagshub and MLFlow Experiments---------------------------------
MODEL_DIR = "./models"
try:
    dagshub.init(repo_owner="Devrcb18", repo_name="MathSLM", mlflow=True)
    logger.info("dagshub initialized successfully")
    print("MLflow Tracking URI:", mlflow.get_tracking_uri())
    mlflow.set_experiment("Finetunning SLM with different variations")
except Exception as E:
    logger.warning(f"dagshub initialization failed: {E}")

with mlflow.start_run(run_name="Finetunning SLM with different variations") as run:
    mlflow.log_params({"model_name": model_name, "device": device})
    for config_name, config in TRAINING_CONFIGS.items():
        logger.info(f" starts training with config: {config_name}")
        model = None
        trainer = None
        try:
            model = load_fresh_model(config)
            output_dir = f"./output/{config_name.replace(' ', '_')}"
            sft_kwargs = dict(
                output_dir=output_dir,
                learning_rate=config["learning_rate"],
                num_train_epochs=config["num_epochs"],
                logging_steps=10,
                eval_strategy="steps",
                eval_steps=100,
                save_steps=1000,
            )
            peft_config = LoraConfig(
                r=config["r"],
                lora_alpha=config["alpha"],
                target_modules=config["target_modules"],
                lora_dropout=config["lora_dropout"],
            )
            trainer = SFTTrainer(
                model=model,
                args=SFTConfig(**sft_kwargs),
                train_dataset=train,
                eval_dataset=val,
                processing_class=tokenizer,
                peft_config=peft_config,
            )
            trainer.train()
            save_dir = f"{MODEL_DIR}/{config_name.replace(' ', '_')}"
            trainer.save_model(save_dir)
            tokenizer.save_pretrained(save_dir)
            mlflow.log_param(f"trained_model_{config_name.replace(' ', '_')}", save_dir)
            logger.info(f"Training completed for config: {config_name}")
        except Exception as e:
            logger.error(f"Error during training with config {config_name}: {e}")
        finally:
            del model, trainer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
