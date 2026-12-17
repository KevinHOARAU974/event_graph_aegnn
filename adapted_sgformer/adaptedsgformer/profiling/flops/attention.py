def count_linear_attn(module, inputs, _kwargs, output):

    N = inputs[0].x.shape[0]

    H = module.num_heads
    D = module.head_dim
    Cout = module.out_channels

    flops = 0
    
    #Normalization
    flops += 6*N*H*D

    #Tensor product S=K^T@V
    flops += H*D**2*(2*N-1)

    #Tensor product Q@S
    flops += H*N*D*(2*D-1)

    #Numerator
    flops += 2*N*H*D

    #Sk
    flops += H*D*(N-1)

    #Q^T@(K@1)
    flops += H*N*(2*D-1)

    #Denominator
    flops += H*N

    #Division
    flops += H*N*D

    # final output
    flops += 3*N*Cout+1
    
    return flops


def count_bias_softmax_attention(module, inputs, kwargs, output):

    N = inputs[0].x.shape[0]

    H = module.num_heads
    D = module.head_dim

    E = inputs[0].edge_index.shape[1]

    flops = 0

    # QK^T

    flops += H*N**2*(2*D-1)

    # attn_bias

    flops += 3*H*N**2

    # Softmax

    flops += H*N*(4*N-1)

    # Out_v

    flops += H*N*D*(2*N-1)

    # Edges

    flops += 3*E*H*D

    # attn sum

    flops += H*N*(N-1)

    #out_edge

    flops += 2*H*N*D

    #out

    flops += H*N*D

    return flops