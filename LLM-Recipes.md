## Gen test
```python
    @dump_elapsed_time()
    def raw_gen_text(model, tokenizer, prompt="What is AI? ", max_length = 50, device="hpu", msg="", wrap_to_hpu=False):
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        input_ids = inputs["input_ids"]
        if wrap_to_hpu:
            from habana_frameworks.torch.hpu import wrap_in_hpu_graph
            model = wrap_in_hpu_graph(model)
        for i in range(max_length):
            outputs = model(input_ids)
            new_tokens = outputs.logits.argmax(dim=-1)[-1][-1:].unsqueeze(dim=0)
            input_ids = torch.cat([input_ids, new_tokens], dim=-1)
            text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
            print(f"====== Generated text ({msg}): {text}")
    # gen_text(model, tokenizer, msg="bf16")
    # gen_text(model_fp8, tokenizer, msg="fp8")
```

# Mem size
- `hidden_states`: [batch_size, seq_len, hidden_dim]
     - llama-2-7b, `hiddim_dim` is 4096, 128 * 1024 * 4096 = 2^(7 + 10 + 12) = 2^29 * 2 bytes = 2 ^ 30 bytes = 1GB


# Prompt
- CoT Chain of Thought Prompting https://learnprompting.org/docs/intermediate/chain_of_thought
> showing the LLM some few shot exemplars where the reasoning process is explained in the exemplars...

![image](https://github.com/user-attachments/assets/39d79f95-2ee4-4761-9821-96ad5d15de9f)
