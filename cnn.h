#pragma once

#include "tensor.h"

class Conv1D {

};

class Conv2D {
    public:
        Conv2D(size_t input_channel, size_t output_channel, size_t kernel_size, size_t stride, size_t padding)
        : input_channel_(input_channel),
          output_channel_(output_channel),
          kernel_size_(kernel_size),
          stride_(stride),
          padding_(padding),
          kernel_({output_channel, input_channel, kernel_size, kernel_size}),
          biases_({output_channel, 1, 1}),
          kernel_grad_({output_channel, input_channel, kernel_size, kernel_size}),
          biases_grad_({output_channel, 1, 1}) {
            kernel_.Random(-0.5, 0.5); 
            biases_grad_.Random(-0.5, 0.5);
        }

        Tensor3D Forward(Tensor3D x) {
            // 计算输出尺寸
            size_t output_channel = output_channel_; 
            size_t output_height = (x.GetShape(1) + 2 * padding_ - kernel_size_) / stride_ + 1;
            size_t output_width = (x.GetShape(2)+ 2 * padding_ - kernel_size_) / stride_ + 1;

            Tensor3D output({output_channel, output_height, output_width}); 

            for (int c = 0; c < output_channel; ++c) {
                for (int h = 0; h < output_height; ++h) {
                    for (int w = 0; w < output_width; ++w) {
                        double sum = 0.0;
                        
                        // 根据output_channel与input_channel遍历卷积核
                        for (int i = 0; i < input_channel_; ++i) {
                            for (int kh = 0; kh < kernel_size_; ++kh) {
                                for (int kw = 0; kw < kernel_size_; ++kw) {
                                    // 输入数据位置映射 
                                    int x_h = h * stride_ - padding_ + kh;
                                    int x_w = w * stride_ - padding_ + kw;
                                    
                                    // 输入数据与对应的卷积核相乘
                                    if (x_h >=0 && x_h < x.GetShape(1) && x_w >= 0 && x_w < x.GetShape(2))
                                        sum += kernel_(c, i, kh, kw) * x(i, x_h, x_w);
                                }
                            }
                        } 

                        output(c, h, w) = sum;
                    }
                } 
            }

            return output;
        }

        void BackWard() {

        }

        void Update() {

        }
    
    private:
        // 卷积参数
        size_t input_channel_; 
        size_t output_channel_; 
        size_t kernel_size_;
        size_t stride_;
        size_t padding_;

        // 卷积核
        Tensor4D kernel_;
        Tensor3D biases_;

        // 梯度
        Tensor4D kernel_grad_;
        Tensor3D biases_grad_;
};

class AvgPooling2D {

};

class MaxPooling2D {

};

class Dense {

}; 


