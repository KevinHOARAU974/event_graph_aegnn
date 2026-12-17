def count_embedding(N, dim, precomputed = False):

    half = dim //2

    flops = 3*N*half

    if not precomputed:

        flops += 3*half+2

    return int(flops)