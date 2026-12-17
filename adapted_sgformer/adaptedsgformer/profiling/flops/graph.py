def count_spline(module, inputs, _kwargs, output):

    data = inputs[0]

    N = data.x.shape[0]

    if hasattr(data, "adj_t"):
        E = data.adj_t.nnz()
    else:
        E = data.edge_index.shape[1]

    K, Cin, Cout = module.weight.shape

    d = module.dim
    m = module.degree

    P = (m+1)**d #Number of ctrl points

    assert m == 1, "Spline basis FLOPs only supported for degree 1"

    flops = 0
    
    # Spline basis
    flops += E*(3*d + 2**d*(d-1))

    # Spline Interpolation
    flops += E*Cin*Cout*(2*P-1)

    # Spline transfo
    flops += E*Cout*(2*Cin-1)

    # Add root
    if module.root_weight:
        flops += N * Cout

    # Add bias
    if module.bias is not None:
        flops += N * Cout

    return flops


def count_sum_aggregation (module, inputs, kwargs, output):

    x = inputs[0]

    E = x.shape[0]
    Cout = x.shape[-1]

    ptr = kwargs.get("ptr")
    index = kwargs.get("index")

    if ptr is not None:
        N_plus = (ptr[1:] > ptr[:-1]).sum().item()
    elif index is not None:
        N_plus = index.unique().numel()
    else:
        raise ValueError("Missing aggregation indices")

    return Cout * (E - N_plus) 


def count_pooling(module, inputs, kwargs, output):

    N = inputs[0].x.shape[0]
    C = inputs[0].x.shape[1]

    E_out = output.edge_index.shape[1]

    d = output.pos.shape[1]

    if N == 0:
        return 0

    flops = 2*N*(d+2) + N*d

    if module.aggr == "mean":

        flops += N*C

    if module.transform is not None:

        flops += 3*E_out*d

    return flops


def count_spline_to_dense(module, inputs, kwargs, output):

    flops = count_spline(module, inputs, kwargs, output)

    data = inputs[0]
    N = data.x.shape[0]

    # Sparse to dense
    flops += 2 * N

    return int(flops)

def count_conv_block (module, inputs, kwargs, output):

    x = output.x

    activation = module.activation.__name__

    if activation == 'elu':
        N_neg = (x < 0).sum().item()
        flops = 2 * N_neg

    elif activation == 'relu':

        flops = 0

    else:
        raise NotImplementedError(activation)

    return int(flops)