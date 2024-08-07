# Mem size
- `hidden_states`: [batch_size, seq_len, hidden_dim]
     - llama-2-7b, `hiddim_dim` is 4096, 128 * 1024 * 4096 = 2^(7 + 10 + 12) = 2^29 * 2 bytes = 2 ^ 30 bytes = 1GB


# Prompt
- CoT Chain of Thought Prompting https://learnprompting.org/docs/intermediate/chain_of_thought
> showing the LLM some few shot exemplars where the reasoning process is explained in the exemplars...

![image](https://github.com/user-attachments/assets/39d79f95-2ee4-4761-9821-96ad5d15de9f)
