import os
import logging
import sys
from dataclasses import dataclass, field
from typing import Optional

import datasets
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    HfArgumentParser,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)
import evaluate

logger = logging.getLogger(__name__)

@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        default="facebook/nllb-200-600m",
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"}
    )
    src_lang: str = field(default="azj_Latn", metadata={"help": "Source language code (NLLB format)"})
    tgt_lang: str = field(default="eng_Latn", metadata={"help": "Target language code (NLLB format)"})

@dataclass
class DataArguments:
    dataset_name: str = field(
        default="LocalDoc/azerbaijani-english-parallel-corpus",
        metadata={"help": "The name of the dataset to use (via the datasets library)."}
    )
    max_source_length: Optional[int] = field(
        default=128,
        metadata={"help": "The maximum total input sequence length after tokenization."}
    )
    max_target_length: Optional[int] = field(
        default=128,
        metadata={"help": "The maximum total sequence length for target text after tokenization."}
    )
    source_column: str = field(
        default="az",
        metadata={"help": "The name of the column in the datasets containing the source text."}
    )
    target_column: str = field(
        default="en",
        metadata={"help": "The name of the column in the datasets containing the target text."}
    )

@dataclass
class CustomTrainingArguments(Seq2SeqTrainingArguments):
    new_repo_name: str = field(
        default="nllb-200-600m-az-en",
        metadata={"help": "Name of the new Hugging Face repository."}
    )
    push_to_hub_private: bool = field(
        default=True,
        metadata={"help": "Whether to make the new repository private."}
    )

def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, CustomTrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    
    if training_args.should_log:
        transformers_logger = logging.getLogger("transformers")
        transformers_logger.setLevel(logging.INFO)

    set_seed(training_args.seed)

    # Load Dataset
    logger.info(f"Loading dataset: {data_args.dataset_name}")
    try:
        raw_datasets = load_dataset(data_args.dataset_name)
    except Exception as e:
        logger.error(f"Failed to load dataset. Error: {e}")
        raise

    # Inspect dataset column names if not matching defaults
    if "train" in raw_datasets:
        column_names = raw_datasets["train"].column_names
    else:
        column_names = raw_datasets[list(raw_datasets.keys())[0]].column_names
    
    logger.info(f"Dataset columns: {column_names}")

    # Load Tokenizer and Model
    logger.info(f"Loading model: {model_args.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path, 
        src_lang=model_args.src_lang, 
        tgt_lang=model_args.tgt_lang
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(model_args.model_name_or_path)

    # Preprocessing
    def preprocess_function(examples):
        if "translation" in examples:
            inputs = [ex["az"] for ex in examples["translation"]]
            targets = [ex["en"] for ex in examples["translation"]]
        else:
            inputs = [ex for ex in examples[data_args.source_column]]
            targets = [ex for ex in examples[data_args.target_column]]
        
        model_inputs = tokenizer(
            inputs, 
            max_length=data_args.max_source_length, 
            truncation=True
        )

        # Tokenize targets
        labels = tokenizer(
            text_target=targets, 
            max_length=data_args.max_target_length, 
            truncation=True
        )

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    # Check if columns exist
    if "translation" not in column_names and (data_args.source_column not in column_names or data_args.target_column not in column_names):
        raise ValueError(f"Columns {data_args.source_column} and {data_args.target_column} not found in dataset, and no 'translation' column found.")
    
    logger.info("Preprocessing dataset...")
    tokenized_datasets = raw_datasets.map(
        preprocess_function,
        batched=True,
        remove_columns=column_names,
    )

    # Metric
    metric = evaluate.load("sacrebleu")

    def postprocess_text(preds, labels):
        preds = [pred.strip() for pred in preds]
        labels = [[label.strip()] for label in labels]
        return preds, labels

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        
        # Replace -100 in the labels as we can't decode them.
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        decoded_preds, decoded_labels = postprocess_text(decoded_preds, decoded_labels)

        result = metric.compute(predictions=decoded_preds, references=decoded_labels)
        result = {"bleu": result["score"]}

        prediction_lens = [np.count_nonzero(pred != tokenizer.pad_token_id) for pred in preds]
        result["gen_len"] = np.mean(prediction_lens)
        result = {k: round(v, 4) for k, v in result.items()}
        return result

    # Trainer
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8 if training_args.fp16 or training_args.bf16 else None,
    )

    # Override hub settings
    training_args.hub_model_id = training_args.new_repo_name
    training_args.hub_private_repo = training_args.push_to_hub_private

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"] if "validation" in tokenized_datasets else (tokenized_datasets["test"] if "test" in tokenized_datasets else None),
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    logger.info("Starting training...")
    train_result = trainer.train()
    trainer.save_model()
    
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    logger.info("Pushing to Hub...")
    trainer.push_to_hub()
    logger.info(f"Successfully pushed to {training_args.new_repo_name}")

if __name__ == "__main__":
    main()
