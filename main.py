import os
import json
import logging
import torch
import mlflow
import mlflow.transformers
import dagshub
load_dotenv()
from datasets import load_dataset
import huggingface_hub as hf
from huggingface_hub import login
from dotenv import load_dotenv
from trl import SFTConfig, SFTTrainer
from peft import LoraConfig
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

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

#----------------------------tokenizer and model---------------------------------
tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
try:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    logger.info(f"Loaded model: {model_name}")
except Exception as e:
    logger.error(f"Error loading model: {e}")

#---------------------------- dataset---------------------------------
train = load_dataset("openai/gsm8k", "main", split='train')
test = load_dataset("openai/gsm8k", "main", split='test')
train = train.map(format_gsm8k)
test = test.map(format_gsm8k)
logger.info(f"Training samples: {len(train)}")
logger.info(f"Testing samples: {len(test)}")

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
        try:
            output_dir = f"./output/{config_name.replace(' ', '_')}"
            sft_kwargs = dict(
                output_dir=output_dir,
                learning_rate=config["learning_rate"],
                num_train_epochs=config["num_epochs"],
                logging_steps=10,
                save_steps=1000,
            )
            peft_config = None
            quantization_config = None
            if config.get("load_in_4bit"):
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
            else:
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
                eval_dataset=test,
                processing_class=tokenizer,
                peft_config=peft_config,
                quantization_config=quantization_config,
            )
            trainer.train()
            save_dir = f"{MODEL_DIR}/{config_name.replace(' ', '_')}"
            trainer.save_model(save_dir)
            tokenizer.save_pretrained(save_dir)
            mlflow.log_param(f"trained_model_{config_name.replace(' ', '_')}", save_dir)
            logger.info(f"Training completed for config: {config_name}")
        except Exception as e:
            logger.error(f"Error during training with config {config_name}: {e}")
