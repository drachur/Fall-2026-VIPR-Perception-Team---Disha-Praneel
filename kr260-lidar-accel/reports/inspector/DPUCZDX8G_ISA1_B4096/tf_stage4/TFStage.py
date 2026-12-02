# GENETARED BY NNDCT, DO NOT EDIT!

import torch
from torch import tensor
import pytorch_nndct as py_nndct

class TFStage(py_nndct.nn.NndctQuantModel):
    def __init__(self):
        super(TFStage, self).__init__()
        self.module_0 = py_nndct.nn.Input() #TFStage::input_0(TFStage::nndct_input_0)
        self.module_1 = py_nndct.nn.Conv2d(in_channels=576, out_channels=1512, kernel_size=[1, 1], stride=[1, 1], padding=[0, 0], dilation=[1, 1], groups=1, bias=True) #TFStage::TFStage/RegStage[body]/Bottleneck[b1]/ConvNormAct[conv1]/Conv2d[conv]/ret.3(TFStage::nndct_conv2d_1)
        self.module_2 = py_nndct.nn.ReLU(inplace=True) #TFStage::TFStage/RegStage[body]/Bottleneck[b1]/ConvNormAct[conv1]/BatchNormAct2d[bn]/ReLU[act]/1353(TFStage::nndct_relu_2)
        self.module_3 = py_nndct.nn.Conv2d(in_channels=1512, out_channels=1512, kernel_size=[3, 3], stride=[2, 2], padding=[1, 1], dilation=[1, 1], groups=63, bias=True) #TFStage::TFStage/RegStage[body]/Bottleneck[b1]/ConvNormAct[conv2]/Conv2d[conv]/ret.7(TFStage::nndct_conv2d_3)
        self.module_4 = py_nndct.nn.ReLU(inplace=True) #TFStage::TFStage/RegStage[body]/Bottleneck[b1]/ConvNormAct[conv2]/BatchNormAct2d[bn]/ReLU[act]/1382(TFStage::nndct_relu_4)
        self.module_5 = py_nndct.nn.Module('aten::mean') #TFStage::TFStage/RegStage[body]/Bottleneck[b1]/SEModule[se]/1421(TFStage::aten_mean_5)
        self.module_6 = py_nndct.nn.Conv2d(in_channels=1512, out_channels=144, kernel_size=[1, 1], stride=[1, 1], padding=[0, 0], dilation=[1, 1], groups=1, bias=True) #TFStage::TFStage/RegStage[body]/Bottleneck[b1]/SEModule[se]/Conv2d[fc1]/ret.11(TFStage::nndct_conv2d_6)
        self.module_7 = py_nndct.nn.ReLU(inplace=True) #TFStage::TFStage/RegStage[body]/Bottleneck[b1]/SEModule[se]/ReLU[act]/1444(TFStage::nndct_relu_7)
        self.module_8 = py_nndct.nn.Conv2d(in_channels=144, out_channels=1512, kernel_size=[1, 1], stride=[1, 1], padding=[0, 0], dilation=[1, 1], groups=1, bias=True) #TFStage::TFStage/RegStage[body]/Bottleneck[b1]/SEModule[se]/Conv2d[fc2]/ret.13(TFStage::nndct_conv2d_8)
        self.module_9 = py_nndct.nn.Sigmoid() #TFStage::TFStage/RegStage[body]/Bottleneck[b1]/SEModule[se]/Sigmoid[gate]/ret.15(TFStage::nndct_sigmoid_9)
        self.module_10 = py_nndct.nn.Module('nndct_elemwise_mul') #TFStage::TFStage/RegStage[body]/Bottleneck[b1]/SEModule[se]/ret.17(TFStage::nndct_elemwise_mul_10)
        self.module_11 = py_nndct.nn.Conv2d(in_channels=1512, out_channels=1512, kernel_size=[1, 1], stride=[1, 1], padding=[0, 0], dilation=[1, 1], groups=1, bias=True) #TFStage::TFStage/RegStage[body]/Bottleneck[b1]/ConvNormAct[conv3]/Conv2d[conv]/ret.19(TFStage::nndct_conv2d_11)
        self.module_12 = py_nndct.nn.Conv2d(in_channels=576, out_channels=1512, kernel_size=[1, 1], stride=[2, 2], padding=[0, 0], dilation=[1, 1], groups=1, bias=True) #TFStage::TFStage/RegStage[body]/Bottleneck[b1]/ConvNormAct[downsample]/Conv2d[conv]/ret.23(TFStage::nndct_conv2d_12)
        self.module_13 = py_nndct.nn.Add() #TFStage::TFStage/RegStage[body]/Bottleneck[b1]/ret.27(TFStage::nndct_elemwise_add_13)
        self.module_14 = py_nndct.nn.ReLU(inplace=False) #TFStage::TFStage/RegStage[body]/Bottleneck[b1]/ReLU[act3]/ret(TFStage::nndct_relu_14)

    @py_nndct.nn.forward_processor
    def forward(self, *args):
        output_module_0 = self.module_0(input=args[0])
        output_module_1 = self.module_1(output_module_0)
        output_module_1 = self.module_2(output_module_1)
        output_module_1 = self.module_3(output_module_1)
        output_module_1 = self.module_4(output_module_1)
        output_module_5 = self.module_5({'self': output_module_1,'dim': [2,3],'keepdim': True,'dtype': None})
        output_module_5 = self.module_6(output_module_5)
        output_module_5 = self.module_7(output_module_5)
        output_module_5 = self.module_8(output_module_5)
        output_module_5 = self.module_9(output_module_5)
        output_module_10 = self.module_10(input=output_module_1, other=output_module_5)
        output_module_10 = self.module_11(output_module_10)
        output_module_12 = self.module_12(output_module_0)
        output_module_10 = self.module_13(input=output_module_10, other=output_module_12, alpha=1)
        output_module_10 = self.module_14(output_module_10)
        return output_module_10
