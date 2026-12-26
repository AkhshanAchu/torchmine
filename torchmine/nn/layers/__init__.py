"""Research layers as plain nn.Module building blocks (all re-exported from torchmine.nn)."""

from torchmine.nn.layers.attention import (
    AxialAttention2d,
    CrissCrossAttention,
    CrossCovarianceAttention,
    ExternalAttention,
    FocalModulation,
    MultiHeadLatentAttention,
    NeighborhoodAttention2d,
)
from torchmine.nn.layers.channel_attention import (
    ECA,
    CoordAttention,
    GlobalContextBlock,
    PolarizedSelfAttention,
    SEBlock,
    SimAM,
    TripletAttention,
)
from torchmine.nn.layers.conv import (
    DepthwiseSeparableConv2d,
    GhostConv2d,
    LargeKernelConv2d,
    MixConv2d,
    OctaveConv2d,
    PartialConv2d,
    WSConv2d,
)
from torchmine.nn.layers.deform_conv import DeformConv2d, deform_conv2d
from torchmine.nn.layers.difference_conv import CDConv2d, PixelDifferenceConv2d
from torchmine.nn.layers.dynamic_conv import CondConv2d, DynamicConv2d, Involution2d, ODConv2d
from torchmine.nn.layers.fourier import (
    AFNO2d,
    FFC2d,
    FNOBlock2d,
    FourierUnit,
    GlobalFilter2d,
    SpectralConv1d,
    SpectralConv2d,
)
from torchmine.nn.layers.graph import EdgeConv, GATConv, GCNConv
from torchmine.nn.layers.kan import (
    KAN,
    ChebyKANLinear,
    KANLinear,
    LegendreKANLinear,
    WavKANLinear,
)
from torchmine.nn.layers.mixing import GMLPBlock, MixerBlock, SpatialGatingUnit
from torchmine.nn.layers.moe import MixtureOfExperts
from torchmine.nn.layers.recurrent import (
    ConvGRU,
    ConvGRUCell,
    ConvLSTM,
    ConvLSTMCell,
    RecurrentConv2d,
    RecurrentResidualBlock,
)
from torchmine.nn.layers.reparam import RepVGGBlock
from torchmine.nn.layers.snake_conv import DynamicSnakeBlock, DynamicSnakeConv2d

__all__ = [
    "AFNO2d",
    "AxialAttention2d",
    "CDConv2d",
    "ChebyKANLinear",
    "CondConv2d",
    "ConvGRU",
    "ConvGRUCell",
    "ConvLSTM",
    "ConvLSTMCell",
    "CoordAttention",
    "CrissCrossAttention",
    "CrossCovarianceAttention",
    "DeformConv2d",
    "DepthwiseSeparableConv2d",
    "DynamicConv2d",
    "DynamicSnakeBlock",
    "DynamicSnakeConv2d",
    "ECA",
    "EdgeConv",
    "ExternalAttention",
    "FFC2d",
    "FNOBlock2d",
    "FocalModulation",
    "FourierUnit",
    "GATConv",
    "GCNConv",
    "GMLPBlock",
    "GhostConv2d",
    "GlobalContextBlock",
    "GlobalFilter2d",
    "Involution2d",
    "KAN",
    "KANLinear",
    "LargeKernelConv2d",
    "LegendreKANLinear",
    "MixConv2d",
    "MixerBlock",
    "MixtureOfExperts",
    "MultiHeadLatentAttention",
    "NeighborhoodAttention2d",
    "ODConv2d",
    "OctaveConv2d",
    "PartialConv2d",
    "PixelDifferenceConv2d",
    "PolarizedSelfAttention",
    "RecurrentConv2d",
    "RecurrentResidualBlock",
    "RepVGGBlock",
    "SEBlock",
    "SimAM",
    "SpatialGatingUnit",
    "SpectralConv1d",
    "SpectralConv2d",
    "TripletAttention",
    "WSConv2d",
    "WavKANLinear",
    "deform_conv2d",
]
