# GENETARED BY NNDCT, DO NOT EDIT!

import torch
from torch import tensor
import pytorch_nndct as py_nndct

class TFFusionGlue(py_nndct.nn.NndctQuantModel):
    def __init__(self):
        super(TFFusionGlue, self).__init__()
        self.module_0 = py_nndct.nn.Input() #TFFusionGlue::input_0(TFFusionGlue::nndct_input_0)
        self.module_1 = py_nndct.nn.AdaptiveAvgPool2d(output_size=[8, 8]) #TFFusionGlue::TFFusionGlue/AdaptiveAvgPool2d[pool]/161(TFFusionGlue::nndct_adaptive_avg_pool2d_1)
        self.module_2 = py_nndct.nn.Module('nndct_shape') #TFFusionGlue::TFFusionGlue/170(TFFusionGlue::nndct_shape_2)
        self.module_3 = py_nndct.nn.Module('nndct_shape') #TFFusionGlue::TFFusionGlue/190(TFFusionGlue::nndct_shape_3)
        self.module_4 = py_nndct.nn.Interpolate() #TFFusionGlue::TFFusionGlue/ret.3(TFFusionGlue::nndct_resize_4)
        self.module_5 = py_nndct.nn.Add() #TFFusionGlue::TFFusionGlue/ret(TFFusionGlue::nndct_elemwise_add_5)

    @py_nndct.nn.forward_processor
    def forward(self, *args):
        output_module_0 = self.module_0(input=args[0])
        output_module_1 = self.module_1(output_module_0)
        output_module_2 = self.module_2(input=output_module_0, dim=2)
        output_module_3 = self.module_3(input=output_module_0, dim=3)
        output_module_1 = self.module_4(input=output_module_1, size=[output_module_2,output_module_3], scale_factor=None, mode='bilinear', align_corners=False)
        output_module_5 = self.module_5(input=output_module_0, other=output_module_1, alpha=1)
        return output_module_5
