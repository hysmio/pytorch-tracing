from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.utils.attention_visualizer import AttentionMaskVisualizer
from torch.nn.modules.module import register_module_forward_hook
import sys
import nvtx

import traced_module
import timer

load_dotenv()

# quantization_config = BitsAndBytesConfig(
#     load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
# )
tokenizer = AutoTokenizer.from_pretrained("google/gemma-2b-it")
model = AutoModelForCausalLM.from_pretrained(
    "google/gemma-2b-it",
    # quantization_config=quantization_config,
    device_map="auto",
    attn_implementation="sdpa",
)

modules = []
modulePaths = []

input_text = sys.argv[1]

with timer.Timer() as t:
    input_ids = tokenizer(input_text, return_tensors="pt").to(model.device)
    tokenizer_time = t.lap("Tokenizer")

    traced = traced_module.TracedModule(model, store_full_activations=True)
    traced.export_metadata()
    traced.start_tracing("forward_pass")
    outputs = model.generate(
        **input_ids, max_new_tokens=1, cache_implementation="static"
    )
    traced.stop_tracing()
    generation_time = t.lap("Generation")
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))

with nvtx.annotate("Generation"):
    outputs = model.generate(
        **input_ids, max_new_tokens=1, cache_implementation="static"
    )

print("Generation time:", generation_time)
print("Tokenizer time:", tokenizer_time)
# print(model)
