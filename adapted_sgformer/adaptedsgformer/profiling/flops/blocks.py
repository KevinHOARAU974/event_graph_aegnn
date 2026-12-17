from adaptedsgformer.profiling.flops.utils import count_embedding

def count_block_gt(module, inputs, kwargs, output):

    N = output.shape[0]
    Cout = output.shape[1]

    return 2*N*Cout


def count_block_detect(module, inputs, kwargs, output):

    N = inputs[0].x.shape[0]

    pe_dim = module.pe_dim

    flops = 0
    # Factors multiplication

    flops += 3*N

    #embeding

    flops += 3*count_embedding(N, pe_dim//3)

    return flops

def count_backbone_gt(module, inputs, kwargs, output):

    N = inputs[0].x.shape[0]

    pe_dim = module.pe_dim

    flops = 0
    
    # Factors multiplication

    flops += 3*N

    #embeding

    flops += 3*count_embedding(N, pe_dim//3)

    return flops