"""Neural architecture modules for AETHER-3D."""

from aether3d.models.aether_model import AETHER3DModel
from aether3d.models.hilbert_ssm import BidirectionalHilbertSSMBlock, HilbertSSMBackbone
from aether3d.models.pbr_field import DifferentiableGGXShader, IntrinsicPBRField
from aether3d.models.rectified_flow import RectifiedFlow3DScheduler
from aether3d.models.vision_encoder import MultiViewPluckerVisionEncoder, compute_plucker_rays

__all__ = [
    "AETHER3DModel",
    "BidirectionalHilbertSSMBlock",
    "HilbertSSMBackbone",
    "DifferentiableGGXShader",
    "IntrinsicPBRField",
    "RectifiedFlow3DScheduler",
    "MultiViewPluckerVisionEncoder",
    "compute_plucker_rays",
]
