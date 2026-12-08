#include <cuda_runtime.h>

__global__ void conv3d_kernel(const float* input, const float* kernel, float* output, int D, int H, int W, int kD, int kH, int kW) {
    //output dimention calculation
    int outD=D-kD+1;
    int outH=H-kH+1;
    int outW=W-kW+1;

    //Thread allocation
    int d=blockIdx.z*blockDim.z+threadIdx.z;
    int i=blockIdx.y*blockDim.y+threadIdx.y;
    int j=blockIdx.x*blockDim.x+threadIdx.x;

    //prevent invalid coordinates, no exicution for thread beyond output dimention
    if(d>=outD||i>=outH||j>=outW){
        return;
    }
    
    //convolution calculation
    float sum=0.0f;

    for(int a=0;a<kD;a++){
        for(int b=0;b<kH;b++){
            for(int c=0;c<kW;c++){
                int inputIdx=(d+a)*H*W + (i+b)*W + (j+c);
                int kernelIdx=a*kH*kW+b*kW+c;
                sum+=input[inputIdx]*kernel[kernelIdx];
            }
        }
    }

    //store output
    int outputIdx=d*outH*outW+i*outW+j;
    output[outputIdx]=sum;
}

extern "C" void solve(const float* input, const float* kernel, float* output, int D, int H, int W, int kD, int kH, int kW) {
    int outD = D - kD + 1;
    int outH = H - kH + 1;
    int outW = W - kW + 1;
    //memory coalescing
    dim3 threads(32,4,1);
    dim3 blocks((outW + 31) / 32, (outH + 3) / 4, outD);
    conv3d_kernel<<<blocks, threads>>>(input, kernel, output, D, H, W, kD, kH, kW);
    cudaDeviceSynchronize();
}
