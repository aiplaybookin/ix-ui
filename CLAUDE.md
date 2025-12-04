# TASK 
To Convert the current Smollm2 architecture into DeepSeek Architecture, which includes using MLHA and MoE with Loss-less load balancing. 

# Use below parameters :
vocab_size = same as before
hidden_size = 768
num_hidden_layers = 30
num_heads = 9
intermediate_size = 1536
max_seq_length = 2048
compression ratio = 8 (for MLHA)
num_experts = 8
num_shared_experts = 1
top_k_experts = 2


# Training
Trained for 10000 steps and after each 2500 steps save a checkpoint.