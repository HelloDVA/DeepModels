
#include <random>
#include <vector>

struct Tensor {
    std::vector<std::vector<std::vector<double>>> data_;
    int channel_, height_, width_;
    
    Tensor(int channel, int width, int height) 
        : channel_(channel), 
          height_(height),
          width_(width) {
        data_.resize(channel_, std::vector<std::vector<double>>(height_, std::vector<double>(width_, 0.0)));
    }
};

class Conv2D {
    public:
        Conv2D(int input_channel, int output_channel, int kernel_size, int stride = 1, int padding = 1)
            : input_channel_(input_channel),
              output_channel_(output_channel),
              kernel_size_(kernel_size),
              stride_(stride),
              padding_(padding) {

            // Initivate parameters
            kernel_.resize(output_channel_, std::vector<std::vector<std::vector<double>>>(input_channel_, std::vector<std::vector<double>>(kernel_size_, std::vector<double>(kernel_size_)))); 
            biases_.resize(output_channel_, std::vector<std::vector<double>>(1, std::vector<double>(1)));
            
            double min = -0.5, max = 0.5;
            std::random_device rd;
            std::mt19937 gen(rd());
            std::uniform_real_distribution<double> dis(min, max);

            for (auto& matrix_num : kernel_)    
                for (auto& matrix : matrix_num)
                    for (auto& row : matrix)
                        for (auto& val : row)
                            val = dis(gen);

            for (auto& matrix : biases_)
                for (auto& row : matrix)
                    for (auto& val : row)
                        val = dis(gen);
        }

        ~Conv2D() {}

        Tensor Forward(const Tensor& x) {
            input_height_ = x.height_;
            input_width_ = x.width_;
            
            int output_deepth = output_channel_;
            int output_height = (x.height_ + 2 * padding_ - kernel_size_) / stride_ + 1;
            int output_width = (x.width_ + 2 * padding_ - kernel_size_) / stride_ + 1;

            Tensor output(output_deepth, output_height, output_width);  
            
            for (int d = 0; d < output_deepth; ++d) {
                for (int h = 0; h < output_height; ++h) {
                    for (int w = 0; w < output_width; ++w) {
                        double sum = biases_[d][0][0]; 
                        
                        // Kernel move and compute
                        for (int i = 0; i < input_channel_; ++i) {
                            for (int kh = 0; kh < kernel_size_; ++kh) {
                                for (int kw = 0; kw < kernel_size_; ++kw) {
                                    // Get the compute positon in x
                                    int x_h = h * stride_ - padding_ + kh;
                                    int x_w = w * stride_ - padding_ + kw;
                                    if (x_h >= 0 && x_h < x.height_ && x_w >= 0 && x_w < x.width_)
                                        sum += kernel_[d][i][kh][kw] * x.data_[i][x_h][x_w];
                                }
                            }
                        }
                        output.data_[d][h][w] = sum;
                    }
                }                 
            }

            return output;
        }

        /**
         * 反向传播计算输入梯度并更新参数梯度
         * grad 形状上一层的输入 
         *
         * 返回输入的梯度
         */
        Tensor BackWard(const Tensor& grad) {
            Tensor input_grad(input_channel_, input_height_, input_width_);
            
            ZeroGard();


            return input_grad;
        }

        void Update() {

        }

    private:
        int input_channel_;
        int input_height_;
        int input_width_;

        int output_channel_;
        int kernel_size_;
        int stride_;
        int padding_;

        // Parameters
        std::vector<std::vector<std::vector<std::vector<double>>>> kernel_;
        std::vector<std::vector<std::vector<double>>>  biases_;

        // Grad
        std::vector<std::vector<std::vector<std::vector<double>>>> kernel_grad_;
        std::vector<std::vector<std::vector<double>>>  biases_grad_;

        void ZeroGard() {
            for (auto& matrix_num : kernel_grad_) {
                for (auto& matrix : matrix_num) {
                    for (auto& row : matrix) {
                        for (auto& val : row) {
                            val = 0.0;
                        }
                    }
                }
            }

            for (auto& matrix : biases_grad_) {
                for (auto& row : matrix) {
                    for (auto& val : row) {
                        val = 0.0;
                    }
                }
            }
        }
};

class RelU {
    public:
        Tensor Forward(const Tensor& x) {
            Tensor output(x.channel_, x.height_, x.width_);

            for (int c = 0; c < x.channel_; ++c) {
                for (int h = 0; h < x.height_; ++h) {
                    for (int w = 0; w < x.width_; ++w) {
                        output.data_[c][h][w] = std::max(0.0, x.data_[c][h][w]);
                    }
                }
            }
            return output;          
        }
};

class MaxPool2D {
    public:
        MaxPool2D(int kernel_size, int stride) : kernel_size_(kernel_size), stride_(stride) {}

        Tensor Forward(const Tensor& x) {
            int output_height = (x.height_ - kernel_size_) / stride_ + 1;
            int output_width = (x.width_ - kernel_size_) / stride_ + 1;
            Tensor output(x.channel_, output_height, output_width);
            
            for (int c = 0; c < x.channel_; ++c) {
                for (int h = 0; h < output_height; ++h) {
                    for (int w = 0; w < output_width; ++w) {
                        double max_val = -1e9;
                        
                        for (int kh = 0; kh < kernel_size_; ++kh) {
                            for (int kw = 0; kw < kernel_size_; ++kw) {
                                int x_h = h * stride_ + kh;
                                int x_w = w * stride_ + kw;
                                max_val = std::max(max_val, x.data_[c][x_h][x_w]);
                            }
                        }
                        
                        output.data_[c][h][w] = max_val;
                    }
                }
            }
            return output;
        }

    private:
        int kernel_size_;
        int stride_;
};

class AvgPool2D {
    public:
        AvgPool2D(int kernel_size, int stride) : kernel_size_(kernel_size), stride_(stride) {}

        Tensor Forward(const Tensor& x) {
            int output_height = (x.height_ - kernel_size_) / stride_ + 1;
            int output_width = (x.width_ - kernel_size_) / stride_ + 1;
            Tensor output(x.channel_, output_height, output_width);
            
            for (int c = 0; c < x.channel_; ++c) {
                for (int h = 0; h < output_height; ++h) {
                    for (int w = 0; w < output_width; ++w) {
                        double sum = 0;
                        double count = 0;         
                        for (int kh = 0; kh < kernel_size_; ++kh) {
                            for (int kw = 0; kw < kernel_size_; ++kw) {
                                int x_h = h * stride_ + kh;
                                int x_w = w * stride_ + kw;
                                sum += x.data_[c][x_h][x_w];
                                count ++;
                            }
                        }
                        
                        output.data_[c][h][w] = sum / count;
                    }
                }
            }
            return output;
        }

    private:
        int kernel_size_;
        int stride_;
};

class Linear {
    public:
        Linear(int input_size, int output_size) 
            : input_size_(input_size), 
              output_size_(output_size) {
            weights_.resize(output_size_, std::vector<double> (input_size_));
            biases_.resize(output_size_);

            double limit = std::sqrt(6.0 / (input_size + output_size));
            std::random_device rd;
            std::mt19937 gen(rd());
            std::uniform_real_distribution<double> dis(-limit, limit);
            
            for (auto& row : weights_) {
                for (auto& val : row) {
                    val = dis(gen);
                }
            }
            
            for (auto& bias : biases_) {
                bias = dis(gen);
            }
        }

        Tensor Forward(const Tensor& x) {
            std::vector<double> flattened;
            for (int c = 0; c < x.channel_; ++c) {
                for (int h = 0; h < x.height_; ++h) {
                    for (int w = 0; w < x.width_; ++w) {
                        flattened.push_back(x.data_[c][h][w]);
                    }
                }
            }

            Tensor y(output_size_, 1, 1);
            for (int i = 0; i < output_size_; ++i) {
                double sum = 0;
                
                for (int j = 0; j < input_size_; ++j) {
                    sum += weights_[i][j] * flattened[j];
                }

                y.data_[i][0][0] = sum;
            }

            return y;
        }
    
    private:
        int input_size_;
        int output_size_;
        std::vector<std::vector<double>> weights_;
        std::vector<double> biases_;
};

class Softmax {
public:
    Tensor Forward(const Tensor& x) {
        Tensor y(x.channel_, x.height_, x.width_);
        
        // 对于分类任务，通常输入是 (classes, 1, 1)
        if (x.height_ == 1 && x.width_ == 1) {
            std::vector<double> exp_vals(x.channel_);
            double sum = 0.0;
            
            // 减去最大值提高数值稳定性
            double max_val = -1e9;
            for (int c = 0; c < x.channel_; ++c) {
                max_val = std::max(max_val, x.data_[c][0][0]);
            }
            
            for (int c = 0; c < x.channel_; ++c) {
                exp_vals[c] = std::exp(x.data_[c][0][0] - max_val);
                sum += exp_vals[c];
            }
            
            for (int c = 0; c < x.channel_; ++c) {
                y.data_[c][0][0] = exp_vals[c] / sum;
            }
        }
        
        return y;
    }
};

class Dropout {
public:
    Dropout(double rate) : rate_(rate) {}
    
    Tensor Forward(const Tensor& x, bool training = true) {
        if (!training || rate_ == 0.0) {
            return x;
        }
        
        Tensor y = x;
        std::random_device rd;
        std::mt19937 gen(rd());
        std::bernoulli_distribution dis(1.0 - rate_);
        
        for (int c = 0; c < x.channel_; ++c) {
            for (int h = 0; h < x.height_; ++h) {
                for (int w = 0; w < x.width_; ++w) {
                    if (!dis(gen)) {
                        y.data_[c][h][w] = 0.0;
                    }
                }
            }
        }
        
        return y;
    }

private:
    double rate_;
};

class BatchNorm2D {
    public:
       BatchNorm2D(int num_features, double eps = 1e-5, double momentum = 0.1)
            : num_features_(num_features), eps_(eps), momentum_(momentum) {
            
            gamma_.resize(num_features_, 1.0);
            beta_.resize(num_features_, 0.0);
            running_mean_.resize(num_features_, 0.0);
            running_var_.resize(num_features_, 1.0);
        }       

        Tensor Forward(const Tensor& x, bool training = true) {
            Tensor y(x.channel_, x.height_, x.width_);

            if (training) {
                // 训练模式：计算batch统计量，更新running stats
                for (int c = 0; c < x.channel_; ++c) {
                    double mean = 0.0, var = 0.0;
                    int count = x.height_ * x.width_;
                    
                    // 计算均值
                    for (int h = 0; h < x.height_; ++h) {
                        for (int w = 0; w < x.width_; ++w) {
                            mean += x.data_[c][h][w];
                        }
                    }
                    mean /= count;
                    
                    // 计算方差
                    for (int h = 0; h < x.height_; ++h) {
                        for (int w = 0; w < x.width_; ++w) {
                            double diff = x.data_[c][h][w] - mean;
                            var += diff * diff;
                        }
                    }
                    var /= count;
                    
                    // 更新running stats
                    running_mean_[c] = momentum_ * mean + (1 - momentum_) * running_mean_[c];
                    running_var_[c] = momentum_ * var + (1 - momentum_) * running_var_[c];
                    
                    // 归一化
                    for (int h = 0; h < x.height_; ++h) {
                        for (int w = 0; w < x.width_; ++w) {
                            y.data_[c][h][w] = (x.data_[c][h][w] - mean) / std::sqrt(var + eps_);
                            y.data_[c][h][w] = y.data_[c][h][w] * gamma_[c] + beta_[c];
                        }
                    }
                }
            } else {
                // 推理模式：使用running stats
                for (int c = 0; c < x.channel_; ++c) {
                    for (int h = 0; h < x.height_; ++h) {
                        for (int w = 0; w < x.width_; ++w) {
                            y.data_[c][h][w] = (x.data_[c][h][w] - running_mean_[c]) / std::sqrt(running_var_[c] + eps_);
                            y.data_[c][h][w] = y.data_[c][h][w] * gamma_[c] + beta_[c];
                        }
                    }
                }
            }
            return y;
        }
    
    private:
        int num_features_;
        double eps_;
        double momentum_;
        std::vector<double> gamma_;
        std::vector<double> beta_;
        std::vector<double> running_mean_;
        std::vector<double> running_var_;
};

class CNN {
    public:
        CNN(int input_channel, int output_channel, int hidden, int kernel_size) 
            : conv1(input_channel, output_channel, kernel_size),
              pool1(2, 2),
              conv2(output_channel, hidden, kernel_size),
              pool2(2, 2),
              fc(64 * 8 * 8, 10) {
        }

        Tensor Forward(const Tensor& x) {
            Tensor y = conv1.Forward(x);
            y = relu.Forward(y);
            y = pool1.Forward(y);

            y = conv2.Forward(y);
            y = relu.Forward(y);
            y = pool2.Forward(y);

            y = fc.Forward(y);
            y = softmax.Forward(y);
            
            return y;
        }

        void BackWard(const Tensor& gard) {

        }

        void Update(float lr) {

        }

        void ZeroGard() {

        }

    private:
        Conv2D conv1, conv2;
        RelU relu;
        MaxPool2D pool1, pool2;
        Linear fc;
        Softmax softmax;
};

int main() {

    return 0;
}
