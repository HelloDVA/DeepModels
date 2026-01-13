#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iterator>
#include <stdexcept>
#include <vector>
#include <random>
#include <iostream>

template <size_t N>
class Tensor {
    public:
        Tensor() : shape_(N, 0) {}

        Tensor(const std::vector<size_t>& shape) : shape_(shape) {
            if (shape_.size() != N) {
                throw std::invalid_argument("Tensor: shape not vaild");
            } 

            size_t total_size = 1;
            for (size_t dim : shape_) {
                total_size *= dim;
            }

            data_.resize(total_size, 0.0);
        }

        void Zeros() {
            std::fill(data_.begin(), data_.end(), 0.0);
        }
        
        void Ones() {
            std::fill(data_.begin(), data_.end(), 1.0);
        }

        void Fill(double value) {
            std::fill(data_.begin(), data_.end(), value);
        }

        void Random(double min = 0.0, double max = 1.0) {
            std::random_device rd;
            std::mt19937 gen(rd());
            std::uniform_real_distribution<> dis(min, max);
            
            for (auto& val : data_) {
                val = dis(gen);
            }
        }

        Tensor<2> operator*(const Tensor<2>& other) {
            assert(shape_[1] == other.shape_[0]); 

            size_t row = shape_[0];
            size_t col = other.shape_[1];
            size_t n = shape_[1];

            Tensor<2> result({row, col});

            for (int i = 0; i < row; ++i) {
                for (int j = 0; j < col; ++j) {
                    double sum = 0.0;
                    for (int k = 0; k < n; ++k) {
                        sum += (*this)(i, k) * other(k, j);
                    }
                    result(i, j) = sum;
                }
            }

            return result;
        }

        Tensor<2> operator+(const Tensor<2>& other) {
            assert(shape_[0] == other.shape_[0] && shape_[1] == other.shape_[1]);
            
            size_t row = shape_[0]; 
            size_t col = shape_[1];

            Tensor<2> res({row, col});

            for (int i = 0; i < row; ++i) {
                for (int j = 0; j < col; ++j) {
                    res(i, j) = (*this)(i, j) + other(i, j);
                }
            }
            return res;
        }

        Tensor<2> operator[](size_t i) {
            Tensor<2> res({1, shape_[1]}); 
            
            size_t col = shape_[1];
            
            for (int i = 0; i < col; ++i) {
                res(0, i) = data_[LinearIndex({i, i})];
            }

            return res;
        }
        
        template<typename... Indices>
        double& operator()(Indices... indices) {
            static_assert(sizeof...(indices) == N, "Tensor operator():indices must equal with N");
            std::vector<size_t> idxs = {static_cast<size_t>(indices)...};
            return data_[LinearIndex(idxs)];
        }

        template<typename... Indices>
        const double& operator()(Indices... indices) const {
            static_assert(sizeof...(indices) == N, "Tensor operator():indices must equal with N");
            std::vector<size_t> idxs = {static_cast<size_t>(indices)...};
            return data_[LinearIndex(idxs)];
        }

        void Show() {
            if (N == 1) {
                std::cout << "[";
                for (size_t i = 0; i < data_.size(); ++i) {
                    std::cout << data_[i];
                    if (i < data_.size() - 1) std::cout << ", ";
                }
                std::cout << "]" << std::endl;         
            } else if (N == 2) {
                std::cout << "[";
                for (size_t i = 0; i < shape_[0]; ++i) {
                    std::cout << " [";
                    for (size_t j = 0; j < shape_[1]; ++j) {
                        std::cout << (*this)(i, j); 
                        if (j < shape_[1] - 1) std::cout << ", "; 
                    } 
                    std::cout << "]" << std::endl;         
                }
                std::cout << "]" << std::endl;         
            } else if (N == 3) {
                std::cout << "[";

                for (size_t i = 0; i < shape_[0]; ++i) {
                    std::cout << " [";

                    for (size_t j = 0; j < shape_[1]; ++j) {
                        std::cout << " [";
                        
                        for (size_t l = 0; l < shape_[2]; ++l) {
                            std::cout << (*this)(i, j, l); 
                            if (l < shape_[2] - 1) std::cout << ", "; 
                        }

                        std::cout << "]" << std::endl;         
                    } 

                    std::cout << "]" << std::endl;         
                }

                std::cout << "]" << std::endl;         
            }    
        }

        size_t GetShape(size_t i) {
            if (i < 0 || i > shape_.size()) {
                return -1;
            }
                
            return shape_[i];
        }

        // Activation
         
    private:
        std::vector<double> data_;
        std::vector<size_t> shape_;

        size_t LinearIndex(const std::vector<size_t>& indices) const {
            if (indices.size() != N) {
                throw std::invalid_argument("LinearIndex: vaild indices");
            }
            
            size_t index = 0;
            size_t stride = 1;

            for (int i = N - 1; i >= 0; --i) {
                if (indices[i] >= shape_[i]) {
                    throw std::out_of_range("索引超出范围");
                }
                index += indices[i] * stride;
                stride *= shape_[i];
            }
            
            return index;
        }
    
};

using Tensor1D = Tensor<1>;
using Tensor2D = Tensor<2>;
using Tensor3D = Tensor<3>;
using Tensor4D = Tensor<4>;



