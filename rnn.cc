
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "tensor.h"

class RNN {
    public:
        RNN(int input_size, int hidden_size, int output_size, int time_len, double learning_rate)
            : time_len_(time_len),
              input_size_(input_size),
              hidden_size_(hidden_size),
              output_size_(output_size),
              learning_rate_(learning_rate) {
            InitializeMatrix();
        }

        ~RNN() {}
        
        struct ForwardResult {
            std::vector<std::vector<double>> hidden_states;
            std::vector<std::vector<double>> outputs;
            std::vector<std::vector<double>> inputs;
        };

        ForwardResult Forward(std::vector<std::vector<double>>& x) {
            int seq_len = x.size();

            ForwardResult result;
            result.inputs = x;
            result.hidden_states.resize(seq_len + 1, std::vector<double>(hidden_size_, 0.0));
            result.outputs.resize(seq_len + 1, std::vector<double>(output_size_, 0.0));

            for (int t = 0; t < seq_len; ++t) {
                // Hidden compute
                for (int i = 0; i < hidden_size_; ++i) {
                    double sum = b_h_[i];
                    
                    // Input layer
                    for (int j = 0; j < input_size_; ++j) {
                        sum += W_xh_[i][j] * x[t][j];
                    }

                    // Hidden layer
                    for (int j = 0; j < input_size_; ++j) {
                        sum += W_hh_[i][j] * result.hidden_states[t][j];
                    }

                    result.hidden_states[t + 1][i] = std::tanh(sum);
                }

                // Output compute
                for (int i = 0; i < output_size_; ++i) {
                    double sum = b_y_[i];
                
                    // Output layer
                    for (int j = 0; j < hidden_size_; ++j) {
                        sum += W_hy_[i][j] * result.hidden_states[t + 1][j];
                    }

                    result.outputs[t + 1][i] = std::tanh(sum);
                }
            }

            return result;
        }

        void Backward(ForwardResult& y, std::vector<std::vector<double>> targets) {
            InitializeGradient();
                
            // Reverse update
            for (int t = time_len_ - 1; t >= 0; --t) {
                // dy
                std::vector<double> dy(output_size_);
                for (int i = 0; i < output_size_; ++i) {
                    dy[i] = y.outputs[t][i] - targets[t][i];
                }

                // dW_hy
                for (int i = 0; i < output_size_; ++i) {
                    for (int j = 0; j < hidden_size_; ++j) {
                        dW_hy[i][j] = dy[i] * y.hidden_states[t + 1][i];
                    }

                    db_y[i] += dy[i];
                }

                // 

                // dW_hh
                for (int i = 0; i < hidden_size_; ++i) {
                    for (int j = 0;)
                }                 

                // dW_xh
            } 
        }

        double Loss(ForwardResult& y, std::vector<std::vector<double>> targets) {
           double loss = 0.0; 
           for (size_t t = 0; t < targets.size(); ++t) {
               for (size_t i = 0; i < targets[t].size(); ++i) {
                    loss += -targets[t][i] * std::log(y.outputs[t][i] + 1e-8);
               }
           }
           return loss;
        }

        void UpdateWeights() {
             // W_xh
            for (int i = 0; i < hidden_size_; ++i) {
                for (int j = 0; j < input_size_; ++j) {
                    W_xh_[i][j] -= learning_rate_ * dW_xh[i][j] / time_len_;
                }
            }
            
            // W_hh
            for (int i = 0; i < hidden_size_; ++i) {
                for (int j = 0; j < hidden_size_; ++j) {
                    W_hh_[i][j] -= learning_rate_ * dW_hh[i][j] / time_len_;
                }
            }
            
            // W_hy
            for (int i = 0; i < output_size_; ++i) {
                for (int j = 0; j < hidden_size_; ++j) {
                    W_hy_[i][j] -= learning_rate_ * dW_hy[i][j] / time_len_;
                }
            }
            
            // biaese 
            for (int i = 0; i < hidden_size_; ++i) {
                b_h_[i] -= learning_rate_ * db_h[i] / time_len_;
            }
            
            for (int i = 0; i < output_size_; ++i) {
                b_y_[i] -= learning_rate_ * db_y[i] / time_len_;
            }
        }
    
    private:
        int time_len_;

        // Three layers
        int input_size_;
        int hidden_size_;
        int output_size_;
        double learning_rate_;
        
        // Parameters needs to be trained
        std::vector<std::vector<double>> W_xh_;
        std::vector<std::vector<double>> W_hh_;
        std::vector<std::vector<double>> W_hy_;
        
        std::vector<double> b_h_;
        std::vector<double> b_y_;

        std::vector<std::vector<double>> dW_xh;
        std::vector<std::vector<double>> dW_hh;
        std::vector<std::vector<double>> dW_hy;
        std::vector<double> db_h;
        std::vector<double> db_y;

        double Tanh(double x) {
            return std::tanh(x);
        }

        double Softmax(const std::vector<double>& x, int index) {
            double max_val = *std::max_element(x.begin(), x.end());
            double sum = 0.0;
            for (double val : x) {
                sum += std::exp(val - max_val);
            }
            
            return std::exp(x[index] - max_val) / sum;

        }

        void InitializeMatrix() {
            std::random_device rd;
            std::mt19937 gen(rd());
            std::normal_distribution<double> dist(0.0, 0.1);
            
            // Make sure the colume and 
            W_xh_.resize(hidden_size_, std::vector<double>(input_size_));
            for (int i = 0; i < hidden_size_; ++i) {
                for (int j = 0; j < input_size_; ++j) {
                    W_xh_[i][j] = dist(gen);
                }
            } 

             W_hh_.resize(hidden_size_, std::vector<double>(hidden_size_));
            for (int i = 0; i < hidden_size_; ++i) {
                for (int j = 0; j < hidden_size_; ++j) {
                    W_hh_[i][j] = dist(gen);
                }
            }

            W_hy_.resize(output_size_, std::vector<double>(hidden_size_));
            for (int i = 0; i < output_size_; ++i) {
                for (int j = 0; j < hidden_size_; ++j) {
                    W_hy_[i][j] = dist(gen);
                }
            } 

            b_h_.resize(hidden_size_, 0.0);
            b_y_.resize(output_size_, 0.0);
        }

        void InitializeGradient() {
            std::vector<std::vector<double>> dW_xh(hidden_size_, std::vector<double>(input_size_, 0.0));
            std::vector<std::vector<double>> dW_hh(hidden_size_, std::vector<double>(hidden_size_, 0.0));
            std::vector<std::vector<double>> dW_hy(output_size_, std::vector<double>(hidden_size_, 0.0));
            std::vector<double> db_h(hidden_size_, 0.0);
            std::vector<double> db_y(output_size_, 0.0);
        }

};

int main() {

    return 0;
}
