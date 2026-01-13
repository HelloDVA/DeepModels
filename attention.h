
#include "tensor.h"

#include <cmath>
#include <cstddef>
#include <execution>

class AdditiveAttention {
    public:
        AdditiveAttention(size_t seq_len, size_t input_size) 
            : seq_len_(seq_len),
              input_size_(input_size),
              attention_dim_(input_size) {
            W1_ = Tensor2D({input_size, attention_dim_}); 
            W2_ = Tensor2D({input_size, attention_dim_}); 
            V_ = Tensor2D({attention_dim_, 1}); 

            W1_.Random(0.0, 0.01);
            W2_.Random(0.0, 0.01);
            V_.Random(0.0, 0.01);
        }

        ~AdditiveAttention() {}

        Tensor2D Forward(Tensor2D& query, Tensor2D& key, Tensor2D& value) {
            // query: [1, input_size] 
            // keys: [seqlen, input_size]
            // values: [seqlen, input_size]

            Tensor2D attention({seq_len_, 1});
            
            for (int i = 0; i < seq_len_; ++i) {
                Tensor2D q = query * W1_; 
                Tensor2D k = key[i] * W2_; 
                Tensor2D combined = q + k;
                
                attention[i] = combined * value;
            }

            // Softmax

            Tensor2D context({1, input_size_});
            for (int i = 0; i < seq_len_; ++i) {
                context = context + attention[i] * value[i];
            }

            return context;
        }
    
    private:
        size_t seq_len_;
        size_t input_size_;
        size_t attention_dim_;
        Tensor2D W1_, W2_, V_;
};

class ScaledDotAttention {
    public:
        ScaledDotAttention(int k_dim) : k_dim_(k_dim) {}

        Tensor2D Forward(const Tensor2D Q, const Tensor2D K, const Tensor2D V, const Tensor2D mask) {
            Tensor2D scores = Q * K / std::sqrt(k_dim_);            

            // Softmax
            Tensor2D attention = Softmax(scores); 
            
            Tensor2D context = attention * V;

            return context;
        }

    private:
        int k_dim_;

};

class MultiHeadAttention {

};


