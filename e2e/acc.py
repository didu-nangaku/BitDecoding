import warnings
warnings.filterwarnings("ignore")
import torch
import random
import argparse

from bit_decode import DynamicCache, StaticCache, Cache
import transformers.cache_utils
transformers.cache_utils.DynamicCache = DynamicCache
transformers.cache_utils.StaticCache = StaticCache
transformers.cache_utils.Cache = Cache

from llama import LlamaForCausalLM
from qwen3 import Qwen3ForCausalLM
from transformers import LlamaConfig, Qwen3Config, AutoTokenizer

from modelscope.msdatasets import MsDataset

def main():
    parser = argparse.ArgumentParser(description='Run LLaMA model with KIVI')
    parser.add_argument('--model_path', type=str, required=True, help='Path to the pretrained model')
    parser.add_argument('--max_length', type=int, default=131072, help='Maximum length of the input sequence')
    parser.add_argument('--num_bits', type=int, default=4, help='Number of bits for quantization')
    parser.add_argument('--quant_mode', type=str, default='k-channel', help='Quantization mode')
    parser.add_argument('--group_size', type=int, default=128, help='Group size for quantization')
    parser.add_argument('--attn_backend', type=str, default='flash_attention_2', help='Attention implementation')
    # bit_decoding
    args = parser.parse_args()

    # For reproducibility 
    random.seed(0)
    torch.manual_seed(0)

    if "Llama" in args.model_path:
        config = LlamaConfig.from_pretrained(args.model_path)
    elif "Qwen" in args.model_path:
        config = Qwen3Config.from_pretrained(args.model_path)

    config._attn_implementation = "flash_attention_2"
    config.attn_backend = args.attn_backend
    config.num_bits = args.num_bits
    config.quant_mode = args.quant_mode
    config.group_size = args.group_size
    config.residual_block_size = 128 if args.num_bits == 4 else 256

    if "Llama" in args.model_path:
        model = LlamaForCausalLM.from_pretrained(
            pretrained_model_name_or_path=args.model_path,
            config=config,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
            device_map="auto"
        )
    elif "Qwen" in args.model_path:
        model = Qwen3ForCausalLM.from_pretrained(
            pretrained_model_name_or_path=args.model_path,
            config=config,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
            device_map="auto"
        )

    enc = AutoTokenizer.from_pretrained(
        args.model_path,
        use_fast=False,
        trust_remote_code=True,
        padding_side='left',  # Add this line
        # pad_token='</s>'      # Add this line
    )

    datasets = ["narrativeqa", "qasper", "multifieldqa_en", "multifieldqa_zh", "hotpotqa", "2wikimqa", "musique", \
            "dureader", "gov_report", "qmsum", "multi_news", "vcsum", "trec", "triviaqa", "samsum", "lsht", \
            "passage_count", "passage_retrieval_en", "passage_retrieval_zh", "lcc", "repobench-p"]

    data = MsDataset.load('/home/zhangyan/models/LongBench', subset_name="hotpotqa", split='test')

    sample = data[0]

    context = sample['context']
    question = sample['input']
    answers = sample['answers']

    prompt_template = (
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "The following are given passages.\n"
        "{context}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "Question: {question}\n"
        "Answer:"
    )

    prompt = prompt_template.format(context=context, question=question)

    print(f"Prompt length:{len(prompt)}")

    inputs = enc(
        prompt,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=args.max_length,
        return_attention_mask=True
    ).to('cuda')

    if enc.eos_token_id is None:
        enc.eos_token_id = 151643

    output = model.generate(
        inputs.input_ids,
        attention_mask=inputs.attention_mask,
        pad_token_id=enc.pad_token_id,

        eos_token_id=enc.eos_token_id,
        repetition_penalty=1.1,

        max_new_tokens=50,
        do_sample=False
    )

    output_text = enc.decode(output[0].tolist()[inputs.input_ids.shape[1]:], skip_special_tokens=True)

    final_answer = output_text.split('\n')[0].strip()
    
    print("\n" + "=" * 20 + " RESULT " + "=" * 20)
    print(f"Question: {question}")
    print(f"Gold Answers: {answers}")
    print(f"Model Output: {final_answer}")
    print("=" * 48)



if __name__ == "__main__":
    main()



