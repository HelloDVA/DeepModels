
#include "tensor.h"
#include <cmath>
#include <cstddef>

class GRUCell {
    public:
        GRUCell(size_t input_size, size_t hidden_size) 
            : input_size_(input_size), hidden_size_(hidden_size),
              W_z_({hidden_size, hidden_size + input_size}),
              W_r_({hidden_size, hidden_size + input_size}),
              W_h_({hidden_size, hidden_size + input_size}),
              b_z_({hidden_size}),
              b_r_({hidden_size}),
              b_h_({hidden_size}){
            double scale = std::sqrt(1.0 / hidden_size_);
            W_z_.Random(-scale, scale);
            W_r_.Random(-scale, scale);
            W_h_.Random(-scale, scale);

            b_z_.Zeros();
            b_r_.Zeros();
            b_h_.Zeros();
        }

        void Forward(const Tensor<2>& input, const Tensor<2>& prev_hidden) {

            Tensor<2> concat({input_size_ + hidden_size_, 1});
            for (int i = 0; i < input_size_; ++i) {
                concat(i, 0) = input(i, 0);
            }
            for (int i = 0; i < hidden_size_; ++i) {
                concat(input_size_ + i, 0) = prev_hidden(i, 0);
            }

            Tensor2D z_gate;            

            Tensor2D r_gate;


        }
                
    private:
        size_t input_size_;        
        size_t hidden_size_;

        Tensor<2> W_z_, W_r_, W_h_;
        Tensor<1> b_z_, b_r_, b_h_;

        Tensor<2> dW_z_, dW_r_, dW_h_;
        Tensor<1> db_z_, db_r_, db_h_;
};

class GRU {

};


int main() {

    return 0;
}
