import torch.nn as nn

from torch_geometric.nn import Linear as PyGLinear
from torch_geometric.nn.aggr import SumAggregation

from adaptedsgformer.models.detection_models import DetectionGT
from adaptedsgformer.layers.trans import TransLayerMultiHead, BiasSoftmaxTrans
from adaptedsgformer.layers.conv import SplineConvToDense
from adaptedsgformer.layers.block import BlockGT, BlockDectectGT
from adaptedsgformer.layers.backbone import BackboneGT
from adaptedsgformer.layers.pooling import Pooling2

from dagr.model.layers.spline_conv import MySplineConv
from dagr.model.layers.conv import ConvBlock

from .standard import *
from .graph import *
from .attention import *
from .blocks import * 


FLOPS_MAPPING = {

    # Standard

    nn.Linear: count_linear,
    PyGLinear: count_linear,
    nn.LayerNorm: count_layer_norm,
    nn.GELU:  count_gelu,

    # Graph

    MySplineConv : count_spline,
    SumAggregation: count_sum_aggregation,
    SplineConvToDense: count_spline_to_dense,
    Pooling2: count_pooling,
    ConvBlock: count_conv_block,

    # Attention

    TransLayerMultiHead: count_linear_attn,
    BiasSoftmaxTrans: count_bias_softmax_attention,

    # Composite blocks
    BackboneGT: count_backbone_gt,
    BlockDectectGT: count_backbone_gt,
    BlockGT: count_block_gt,
}

