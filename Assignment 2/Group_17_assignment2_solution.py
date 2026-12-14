#!/usr/bin/env python
# coding: utf-8

# ## Assignment 2: PEFT via Prefix Tuning and LoRA
# 
# #### General Setup & Dependencies
# Run the following cell to install required dependencies and import required modules.

# In[1]:


# Install required libraries
get_ipython().system('pip install -q torch transformers peft datasets evaluate rouge_score accelerate')

import gc
import torch
import evaluate
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    set_seed,
)
from peft import PrefixTuningConfig, LoraConfig, TaskType, get_peft_model

# Global Constants
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# Initialize Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load ROUGE evaluation metric
rouge = evaluate.load('rouge')

def format_prompt(dialogue, summary=None):
    """
    Formats the input dialogue into a structured prompt format.
    """
    prompt = f"Summarize the following conversation.\n\nDialogue:\n{dialogue}\n\nSummary:"
    if summary is not None:
        return prompt + f" {summary}"
    return prompt

# Keep the complete instruction and "Summary:" cue even for long dialogues.
# All three evaluation methods call this SAME helper on the SAME test samples.
def tokenize_evaluation_prompt(dialogue, max_length=256):
    prompt_inputs = tokenizer(format_prompt(dialogue), return_tensors="pt")
    if prompt_inputs["input_ids"].shape[1] <= max_length:
        return prompt_inputs

    # Truncate the dialogue only, rather than truncating the instruction and
    # the trailing summary cue. Re-tokenize the full formatted prompt because
    # token boundaries may differ when dialogue text is shortened.
    dialogue_ids = tokenizer(dialogue, add_special_tokens=False)["input_ids"]
    fixed_length = len(tokenizer(
        format_prompt(""), add_special_tokens=False
    )["input_ids"])
    keep_tokens = max_length - fixed_length - 4
    if keep_tokens <= 0:
        raise ValueError("Maximum prompt length is too short for the template.")

    while keep_tokens >= 0:
        clipped_dialogue = tokenizer.decode(
            dialogue_ids[:keep_tokens],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        prompt_inputs = tokenizer(
            format_prompt(clipped_dialogue), return_tensors="pt"
        )
        if prompt_inputs["input_ids"].shape[1] <= max_length:
            return prompt_inputs
        keep_tokens -= 1
    raise RuntimeError("Failed to fit the evaluation prompt within the token limit.")


if not torch.cuda.is_available():
    print("WARNING: No CUDA GPU detected. Select a GPU runtime in Google Colab "
          "before running model training/evaluation.")


# ### Question 1: Dataset Preparation and Zero-Shot Baseline Evaluation [3 Marks]
# 
# #### Instructions:
# 1. Load the `knkarthick/samsum` dataset.
# 2. Select the first 3000 instances from the training split and first 50 instances from the test split.
# 3. Load `Qwen/Qwen2.5-0.5B-Instruct` in `torch.float16` precision.
# 4. Evaluate zero-shot performance on the 50 test samples and calculate ROUGE-1 and ROUGE-L scores.

# In[2]:


# Load dataset and extract subsets

dataset = load_dataset("knkarthick/samsum")
train_subset = dataset["train"].select(range(3000))
test_subset = dataset["test"].select(range(50))

print(f"Training subset size: {len(train_subset)}")
print(f"Test subset size: {len(test_subset)}")

# Load base model in float16 precision

set_seed(42)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto"
)

# The required format_prompt(dialogue, summary=None) function is defined
# in the provided setup cell immediately above Question 1.

# Perform Zero-Shot Generation on test_subset and compute ROUGE scores
predictions = []
references = []

model.eval()
with torch.no_grad():
    for example in test_subset:
        # 1. Format input prompt using format_prompt()
        # 2. Tokenize prompt and move inputs to model device
        inputs = tokenize_evaluation_prompt(
            example["dialogue"], max_length=256
        ).to(model.device)

        # 3. Generate tokens with max_new_tokens=40 and temperature=0.1
        # do_sample=False makes decoding deterministic (greedy search).
        # Temperature is inactive when sampling is disabled.
        output_ids = model.generate(
            **inputs,
            max_new_tokens=40,
            temperature=0.1,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
        )

        # 4. Decode generated tokens (excluding prompt tokens)
        new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
        predicted_summary = tokenizer.decode(
            new_tokens, skip_special_tokens=True
        ).strip()

        # 5. Append prediction to predictions list and ground-truth to references list
        predictions.append(predicted_summary)
        references.append(example["summary"])

# Compute zero-shot ROUGE scores

baseline_results = rouge.compute(predictions=predictions, references=references)
print("=== ZERO-SHOT BASELINE ROUGE SCORES ===")
print(f"ROUGE-1: {baseline_results['rouge1']:.4f}")
print(f"ROUGE-L: {baseline_results['rougeL']:.4f}")


# ### Question 2: Prefix Tuning Architecture and Parameter Verification [5 Marks]
# 
# #### Instructions:
# 1. Tokenize `train_subset` using `format_prompt` with max_length=256, padding='max_length', and truncation=True.
# 2. Configure `PrefixTuningConfig` with `num_virtual_tokens=20`, `prefix_projection=True`, and `task_type=TaskType.CAUSAL_LM`.
# 3. Wrap base model with `get_peft_model` and print trainable parameters.
# 4. Train model using Hugging Face `Trainer` with specified hyperparameters (LR=3e-3, Epochs=1, Batch Size=4, Gradient Accumulation=4).

# In[3]:


# Define tokenization function and tokenize train_subset
MAX_LENGTH = 256

def tokenize_function(examples):
    # Prepare inputs in the required prompt format, reserving room for the
    # reference summary so that long dialogues do not truncate all target text.
    full_texts = []
    prompt_lengths = []
    empty_prompt = format_prompt("")
    fixed_prompt_tokens = len(tokenizer(empty_prompt, add_special_tokens=False)["input_ids"])

    for dialogue, summary in zip(examples["dialogue"], examples["summary"]):
        answer = f" {summary}{tokenizer.eos_token}"
        answer_tokens = tokenizer(answer, add_special_tokens=False)["input_ids"]
        dialogue_tokens = tokenizer(dialogue, add_special_tokens=False)["input_ids"]

        # Leave a few spare tokens for tokenization changes at text boundaries.
        available = max(0, MAX_LENGTH - fixed_prompt_tokens - len(answer_tokens) - 4)
        shortened_dialogue = tokenizer.decode(
            dialogue_tokens[:available],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        prompt = format_prompt(shortened_dialogue)
        full_texts.append(format_prompt(shortened_dialogue, summary) + tokenizer.eos_token)
        prompt_lengths.append(len(tokenizer(prompt, add_special_tokens=False)["input_ids"]))

    encoded = tokenizer(
        full_texts,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        add_special_tokens=False,
    )

    # Causal LM training should predict the summary, not reproduce the prompt.
    # Ignore both the prompt and padding positions in the loss.
    encoded["labels"] = [
        [token_id if pos >= prompt_len and mask == 1 else -100
         for pos, (token_id, mask) in enumerate(zip(ids, attention))]
        for ids, attention, prompt_len in zip(
            encoded["input_ids"], encoded["attention_mask"], prompt_lengths
        )
    ]
    return encoded

tokenized_train = train_subset.map(
    tokenize_function,
    batched=True,
    remove_columns=train_subset.column_names,
)
print(f"Tokenized training samples: {len(tokenized_train)}")
# Sanity-check the loss mask: real summary tokens must contribute to the loss,
# and padded positions must not.
assert all(any(label != -100 for label in sample["labels"])
           for sample in tokenized_train), "A sample has no supervision tokens."
assert all(label == -100 or mask == 1
           for sample in tokenized_train
           for label, mask in zip(sample["labels"], sample["attention_mask"])), \
    "Padding positions cannot contribute to the loss."

# Configure Prefix Tuning and wrap the base model
set_seed(42)
prefix_config = PrefixTuningConfig(
    task_type=TaskType.CAUSAL_LM,
    num_virtual_tokens=20,
    prefix_projection=True,
)
prefix_model = get_peft_model(model, prefix_config)

# Verify parameter counts, percentage, and frozen original model weights.
def verify_parameters(peft_model):
    total = sum(param.numel() for param in peft_model.parameters())
    trainable = sum(
        param.numel() for param in peft_model.parameters() if param.requires_grad
    )
    percentage = 100 * trainable / total
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Trainable percentage: {percentage:.6f}%")

    base_frozen = all(
        not param.requires_grad for param in peft_model.base_model.parameters()
    )
    print(f"All original base model parameters frozen: {base_frozen}")
    assert base_frozen, "The original base model has unfrozen weights."

verify_parameters(prefix_model)
prefix_q2_trainable_params = sum(
    p.numel() for p in prefix_model.parameters() if p.requires_grad
)
prefix_model.print_trainable_parameters()

# Configure TrainingArguments, initialize Trainer, and train model
from transformers import default_data_collator

training_args = TrainingArguments(
    output_dir="./prefix_tuning_q2",
    learning_rate=3e-3,
    num_train_epochs=1,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    optim="adamw_torch",
    fp16=True,
    logging_steps=25,
    save_strategy="no",
    report_to="none",
    remove_unused_columns=False,
)

trainer = Trainer(
    model=prefix_model,
    args=training_args,
    train_dataset=tokenized_train,
    data_collator=default_data_collator,
)
train_result = trainer.train()
print(f"Final training loss (average): {train_result.training_loss:.4f}")


# ### Question 3: Post-Tuning Evaluation and Quantitative Metric Analysis [4 Marks]
# 
# #### Instructions:
# 1. Generate summaries for `test_subset` using the trained `prefix_model`.
# 2. Compute post-tuning ROUGE-1 and ROUGE-L scores.
# 3. Compare results with zero-shot metrics.

# In[4]:


# Question 3: Evaluate the trained prefix on the SAME 50 test examples as Q1.
prefix_predictions = []

prefix_model.eval()
with torch.no_grad():
    for example in test_subset:
        # Use the same prompt and tokenization settings as the zero-shot baseline.
        inputs = tokenize_evaluation_prompt(
            example["dialogue"], max_length=256
        ).to(prefix_model.device)

        # Greedy decoding matches Q1; temperature has no effect with do_sample=False.
        output_ids = prefix_model.generate(
            **inputs,
            max_new_tokens=40,
            temperature=0.1,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

        # Remove the input prompt; ROUGE must compare summaries only.
        generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        summary = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        prefix_predictions.append(summary)

# Reuse exactly the same ground-truth summaries employed in Q1.
assert len(prefix_predictions) == len(references) == len(test_subset)
prefix_results = rouge.compute(predictions=prefix_predictions, references=references)

print("=== PREFIX-TUNED ROUGE SCORES ===")
print(f"ROUGE-1: {prefix_results['rouge1']:.4f}")
print(f"ROUGE-L: {prefix_results['rougeL']:.4f}")

# Compare the zero-shot and prefix-tuned models on identical test examples.
import pandas as pd
from IPython.display import display

comparison = pd.DataFrame({
    "Metric": ["ROUGE-1", "ROUGE-L"],
    "Zero-Shot Baseline": [baseline_results["rouge1"], baseline_results["rougeL"]],
    "Prefix-Tuned": [prefix_results["rouge1"], prefix_results["rougeL"]],
})
comparison["Delta (Tuned - Baseline)"] = (
    comparison["Prefix-Tuned"] - comparison["Zero-Shot Baseline"]
)

print("\n=== ZERO-SHOT VS PREFIX-TUNED COMPARISON ===")
display(comparison.style.format({
    "Zero-Shot Baseline": "{:.4f}",
    "Prefix-Tuned": "{:.4f}",
    "Delta (Tuned - Baseline)": "{:+.4f}",
}))

# Brief analysis of the actual measured differences (no assumed improvement).
delta_r1 = prefix_results["rouge1"] - baseline_results["rouge1"]
delta_rl = prefix_results["rougeL"] - baseline_results["rougeL"]
print("\n=== PERFORMANCE ANALYSIS ===")
print(f"ROUGE-1 delta: {delta_r1:+.4f}; ROUGE-L delta: {delta_rl:+.4f} (absolute score changes).")
if delta_r1 > 0 and delta_rl > 0:
    print("Both scores improved: prefix tuning increased unigram overlap (ROUGE-1) "
          "and sequence overlap (ROUGE-L) with the reference summaries.")
elif delta_r1 < 0 and delta_rl < 0:
    print("Both scores decreased: this prefix tuning run did not improve reference "
          "overlap relative to the zero-shot baseline.")
elif delta_r1 == 0 and delta_rl == 0:
    print("Neither reported ROUGE score changed on this evaluation subset.")
else:
    print("The effect was mixed: changes in unigram overlap and sequence overlap "
          "did not show uniform improvement across the two metrics.")
print("Because the test set (50 examples), prompts, and decoding settings are "
      "identical, this is a matched comparison; the small test subset and one "
      "training epoch limit conclusions about generalization.")


# ### Question 4: Hyperparameter Exploration: Virtual Token Length Sweep [4 Marks]
# 
# #### Instructions:
# 1. Iterate over token lengths [5, 20, 100].
# 2. For each length, reload fresh model, apply prefix config, train for 1 epoch, and record loss.
# 3. Plot Virtual Token Length vs Final Training Loss.

# In[5]:


# Question 4: Prefix-length sweep on the same 3,000 examples used in Q2.
from time import perf_counter
from transformers import set_seed
from IPython.display import display
import pandas as pd

lengths_to_test = [5, 20, 100]
sweep_results = {}             # Prefix length -> final logged training loss at epoch end
sweep_trainable_params = {}    # Prefix length -> trainable parameter count
sweep_training_times = {}      # Prefix length -> 1-epoch training time (seconds)

# Q3 has already finished evaluation. Release its model/Trainer so that
# all three independent Q4 runs fit on a Colab GPU.
for name in ("trainer", "prefix_model", "model"):
    if name in globals():
        del globals()[name]
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

for num_tokens in lengths_to_test:
    print(f"\n--- Training a FRESH model with {num_tokens} virtual tokens ---")

    # Remove any previous sweep instance. Never continue training from the
    # preceding length: the comparison must start from the same base weights.
    for name in ("sweep_trainer", "p_model", "temp_model"):
        if name in globals():
            del globals()[name]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Fix seeds and re-download/reload original pretrained weights (as cached).
    set_seed(42)
    temp_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    sweep_config = PrefixTuningConfig(
        task_type=TaskType.CAUSAL_LM,
        num_virtual_tokens=num_tokens,
        prefix_projection=True,
    )
    p_model = get_peft_model(temp_model, sweep_config)

    # Confirm that only the added prefix parameters are updated.
    assert all(not p.requires_grad for p in p_model.base_model.parameters())
    trainable_params = sum(p.numel() for p in p_model.parameters() if p.requires_grad)
    sweep_trainable_params[num_tokens] = trainable_params
    print(f"Trainable prefix parameters: {trainable_params:,}")

    # Match Q2/Table 1: AdamW, LR=3e-3, 1 epoch, batch=4,
    # gradient accumulation=4, FP16, maximum input length=256.
    sweep_args = TrainingArguments(
        output_dir=f"./prefix_tuning_q4_len_{num_tokens}",
        learning_rate=3e-3,
        num_train_epochs=1,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        optim="adamw_torch",
        fp16=True,
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=42,
        data_seed=42,
    )
    sweep_trainer = Trainer(
        model=p_model,
        args=sweep_args,
        train_dataset=tokenized_train,   # Reuse EXACTLY the Q2 training split and labels.
        data_collator=default_data_collator,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = perf_counter()
    sweep_run = sweep_trainer.train()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Record the final training loss logged at the end of the epoch, as requested.
    # With logging_strategy="epoch" and one epoch, this is the final epoch log.
    loss_logs = [
        entry["loss"]
        for entry in sweep_trainer.state.log_history
        if "loss" in entry
    ]
    if not loss_logs:
        raise RuntimeError("No training loss was logged for this sweep run.")
    final_training_loss = float(loss_logs[-1])

    elapsed_seconds = perf_counter() - start
    sweep_results[num_tokens] = final_training_loss
    sweep_training_times[num_tokens] = elapsed_seconds
    print(f"Final training loss (epoch-end logged): {final_training_loss:.4f}")
    print(f"Time for one epoch: {elapsed_seconds:.1f} seconds")

    # Free GPU memory before loading the next independent pretrained model.
    del sweep_trainer, p_model, temp_model, sweep_run
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# Display the requested quantitative results as a notebook output table.
sweep_table = pd.DataFrame({
    "Virtual Tokens": lengths_to_test,
    "Final Training Loss": [sweep_results[l] for l in lengths_to_test],
    "Trainable Parameters": [sweep_trainable_params[l] for l in lengths_to_test],
    "Training Time (s)": [sweep_training_times[l] for l in lengths_to_test],
})
print("\n=== PREFIX-LENGTH SWEEP RESULTS ===")
display(sweep_table.style.format({
    "Final Training Loss": "{:.4f}",
    "Trainable Parameters": "{:,}",
    "Training Time (s)": "{:.1f}",
}))

# Plot virtual-token length against the final logged training loss.
plt.figure(figsize=(7, 4.5))
plt.plot(lengths_to_test, [sweep_results[l] for l in lengths_to_test],
         marker="o", linewidth=2)
plt.xticks(lengths_to_test)
plt.xlabel("Prefix Virtual Token Length")
plt.ylabel("Final Training Loss")
plt.title("Prefix Length vs. Training Loss")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Empirical discussion: calculate findings from results, not imagined numbers.
best_length = min(sweep_results, key=sweep_results.get)
fastest_length = min(sweep_training_times, key=sweep_training_times.get)
print("\n=== TRADE-OFF ANALYSIS ===")
print(f"Lowest final training loss: length {best_length} "
      f"({sweep_results[best_length]:.4f}).")
print(f"Shortest measured training time: length {fastest_length} "
      f"({sweep_training_times[fastest_length]:.1f} s).")
print(f"Trainable parameter increase (5 -> 100 tokens): "
      f"{sweep_trainable_params[100] - sweep_trainable_params[5]:,}.")
print("Longer prefixes provide more learnable virtual-token embeddings, but "
      "require longer attention/KV sequences. With prefix_projection=True, "
      "the projection MLP also contributes trainable parameters.")
print("Increasing the prefix length adds more virtual prefix states for the "
      "attention layers, which increases memory and attention computation. "
      "Longer prefixes can also reduce effective context availability depending "
      "on how the model and PEFT implementation account for prefix positions; "
      "therefore, a larger prefix introduces a capacity-versus-context trade-off.")
print("These measurements compare training fit and wall-clock cost after one "
      "epoch. They do not establish true convergence speed or generalization; "
      "that would require training curves over multiple epochs and test metrics.")


# ### Question 5: Comparative PEFT Analysis: Prefix Tuning vs. LoRA [4 Marks]
# 
# #### Instructions:
# 1. Reload fresh base model and configure LoRA (`r=8`, `lora_alpha=16`, `target_modules=["q_proj", "v_proj"]`).
# 2. Fine-tune LoRA model with LR=2e-4.
# 3. Compute test ROUGE scores for LoRA.
# 4. Display comparative summary table across all settings.

# In[6]:


# Question 5: LoRA fine-tuning and comparison with the earlier experiments.
from transformers import set_seed, default_data_collator
import pandas as pd
from IPython.display import display

# Release the prefix models/trainers from earlier questions before loading
# a completely fresh base model; keep their measured metrics in memory.
for name in ("model", "prefix_model", "trainer", "temp_model", "p_model", "sweep_trainer"):
    if name in globals():
        del globals()[name]
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Start LoRA from the original pretrained weights, not the prefix-tuned model.
set_seed(42)
base_model_lora = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",
)
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
)
lora_model = get_peft_model(base_model_lora, lora_config)

# Verify that only the LoRA adapter matrices are trainable.
lora_total_params = sum(p.numel() for p in lora_model.parameters())
lora_trainable_params = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
trainable_names = [name for name, p in lora_model.named_parameters() if p.requires_grad]
assert trainable_names and all(
    "lora_A" in name or "lora_B" in name for name in trainable_names
), "Expected only LoRA A/B matrices to be trainable."

print("=== LoRA MODEL PARAMETER VERIFICATION ===")
lora_model.print_trainable_parameters()
print(f"Total parameters: {lora_total_params:,}")
print(f"Trainable parameters: {lora_trainable_params:,}")
print(f"Trainable percentage: {100 * lora_trainable_params / lora_total_params:.6f}%")

# Train on exactly the same 3,000 tokenized samples as Q2 and Q4.
# Table 1: AdamW, LR=2e-4, 1 epoch, batch size=4, gradient accumulation=4,
# FP16, and maximum input length 256 (already applied to tokenized_train).
lora_args = TrainingArguments(
    output_dir="./lora_tuning_q5",
    learning_rate=2e-4,
    num_train_epochs=1,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    optim="adamw_torch",
    fp16=True,
    logging_steps=25,
    save_strategy="no",
    report_to="none",
    remove_unused_columns=False,
    seed=42,
    data_seed=42,
)
lora_trainer = Trainer(
    model=lora_model,
    args=lora_args,
    train_dataset=tokenized_train,
    data_collator=default_data_collator,
)
lora_train_result = lora_trainer.train()
print(f"\nLoRA final training loss (1-epoch mean): {lora_train_result.training_loss:.4f}")

# Evaluate on the EXACT 50 unseen test dialogues used for the zero-shot and
# prefix-tuned measurements, with the SAME prompt, truncation, and decoding.
lora_predictions = []
lora_model.eval()
with torch.no_grad():
    for example in test_subset:
        inputs = tokenize_evaluation_prompt(
            example["dialogue"], max_length=256
        ).to(lora_model.device)
        output_ids = lora_model.generate(
            **inputs,
            max_new_tokens=40,
            temperature=0.1,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        lora_predictions.append(
            tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        )

assert len(lora_predictions) == len(references) == len(test_subset) == 50
lora_results = rouge.compute(predictions=lora_predictions, references=references)
print("\n=== LoRA TEST ROUGE SCORES ===")
print(f"ROUGE-1: {lora_results['rouge1']:.4f}")
print(f"ROUGE-L: {lora_results['rougeL']:.4f}")

# Use the actual Q2 parameter count and ROUGE-1/ROUGE-L values. Q4 only
# compares training losses, not test ROUGE for different prefix lengths.
prefix_trainable_params = prefix_q2_trainable_params
assert prefix_trainable_params == sweep_trainable_params[20], \
    "Identical 20-token prefix configurations should have equal trainable counts."
q5_comparison = pd.DataFrame([
    {
        "Method": "Zero-shot baseline",
        "Trainable parameters": 0,
        "ROUGE-1": baseline_results["rouge1"],
        "ROUGE-L": baseline_results["rougeL"],
    },
    {
        "Method": "Prefix tuning (20 tokens)",
        "Trainable parameters": prefix_trainable_params,
        "ROUGE-1": prefix_results["rouge1"],
        "ROUGE-L": prefix_results["rougeL"],
    },
    {
        "Method": "LoRA (r=8, alpha=16)",
        "Trainable parameters": lora_trainable_params,
        "ROUGE-1": lora_results["rouge1"],
        "ROUGE-L": lora_results["rougeL"],
    },
])
q5_comparison["Delta ROUGE-1 vs baseline"] = (
    q5_comparison["ROUGE-1"] - baseline_results["rouge1"]
)
q5_comparison["Delta ROUGE-L vs baseline"] = (
    q5_comparison["ROUGE-L"] - baseline_results["rougeL"]
)

print("\n=== COMPARISON: ZERO-SHOT vs PREFIX TUNING vs LoRA ===")
display(q5_comparison.style.format({
    "Trainable parameters": "{:,}",
    "ROUGE-1": "{:.4f}",
    "ROUGE-L": "{:.4f}",
    "Delta ROUGE-1 vs baseline": "{:+.4f}",
    "Delta ROUGE-L vs baseline": "{:+.4f}",
}))

# Interpret the actual results, without assuming either PEFT method wins.
print("\n=== QUANTITATIVE ANALYSIS ===")
for metric in ("rouge1", "rougeL"):
    label = "ROUGE-1" if metric == "rouge1" else "ROUGE-L"
    lora_vs_prefix = lora_results[metric] - prefix_results[metric]
    lora_vs_zero = lora_results[metric] - baseline_results[metric]
    print(f"{label}: LoRA - Prefix = {lora_vs_prefix:+.4f}; "
          f"LoRA - Zero-shot = {lora_vs_zero:+.4f} (absolute differences).")

if lora_trainable_params < prefix_trainable_params:
    print("LoRA trains fewer parameters than the 20-token prefix configuration.")
elif lora_trainable_params > prefix_trainable_params:
    print("LoRA trains more parameters than the 20-token prefix configuration.")
else:
    print("LoRA and the 20-token prefix have equal trainable parameter counts.")

print("Both adapters update a small subset of model parameters, but they work "
      "differently: prefix tuning learns virtual attention key/value states, "
      "whereas LoRA learns low-rank updates to the query and value projections.")
print("These are measured on the same 50 held-out examples with identical "
      "decoding. One epoch and a small test subset limit conclusions; training "
      "loss alone does not determine which model generalizes better.")

