import torch
import torch.nn.functional as F

def conv_relu(x,kernel,bias):
    #NHWC->NCHW
    x=x.permute(0,3,1,2)

    #HWIO->OIHW
    kernel=kernel.permute(3,2,0,1)

    
    pad_h=kernel.shape[2]//2
    pad_w=kernel.shape[3]//2

    #convolution+bias+kernel
    x=F.conv2d(
        x,
        kernel,
        bias,
        padding=(pad_h,pad_w)
    )
    #NCHW->NHWC
    x=x.permute(0,2,3,1)

    return F.relu(x)
    
def max_pool(x):
    #NHWC->NCHW
    x=x.permute(0,3,1,2)
    x=F.max_pool2d(x, kernel_size=2, stride=2)
    return x.permute(0,2,3,1)

def project_relu(x,weights,bias):
    return F.relu(x@weights+bias)

def upsample_nearest(x):
    x=x.permute(0,3,1,2)
    x=F.interpolate(x,scale_factor=2,mode="nearest")
    return x.permute(0,2,3,1)
    
    
    
def unet_forward(x: torch.Tensor, weights: dict) -> torch.Tensor:
    """
    Returns raw per-pixel segmentation logits in NHWC layout with shape (B, H, W, K) and the dtype of x.
    """
    #1.Encoder
    skip=conv_relu(x, weights["enc_kernel1"], weights["enc_bias1"])
    skip=conv_relu(skip, weights["enc_kernel2"], weights["enc_bias2"])

    #2.pooling
    pooled=max_pool(skip)

    #3.Bottleneck
    middle=conv_relu(pooled,weights["bridge_kernel1"],weights["bridge_bias1"])
    middle=conv_relu(middle,weights["bridge_kernel2"],weights["bridge_bias2"])

    #4.upsampling and channel projection
    up=upsample_nearest(middle)
    up=project_relu(up,weights["W_up"],weights["b_up"])

    #5.skip concatination
    combined=torch.cat((skip,up), dim=-1)

    
    #6.decoder
    decoder=conv_relu(combined,weights["dec_kernel1"],weights["dec_bias1"])
    decoder=conv_relu(decoder,weights["dec_kernel2"],weights["dec_bias2"])

    #7.Final Output Projection
    output=decoder@weights["W_out"]+weights["b_out"]

    return output
    
    
