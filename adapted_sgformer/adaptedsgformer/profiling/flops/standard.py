def count_linear(module, inputs, _kwargs, output):

    batch = inputs[0]

    N = batch.shape[0]

    Cout, Cin = module.weight.shape

    bias = int(module.bias is not None)

    return N*Cout*(2*Cin-1+bias)


def count_layer_norm(module, inputs, _kwargs, output):

    batch = inputs[0]
    
    N = batch.shape[0]

    C = module.in_channels

    return N*(8*C+2)


def count_gelu(module, inputs, kwargs, output):

    assert module.approximate == "none"

    return 5 * output.numel()